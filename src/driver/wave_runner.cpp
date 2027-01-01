#include "driver/wave_runner.hpp"
#include "core/compiler_api.hpp"
#include "core/dev_utils.cuh"
#include "daemon/daemon_state.hpp"
#include "driver/linker.hpp"
#include "driver/output_writer.hpp"
#include "frontend/preprocess/preprocess.hpp"
#include "host/diag/diag_printer.hpp"
#include "host/verify/ir_elf_verify.hpp"
#include "host/vfs/vfs_builder.hpp"
#include "host/vfs/persistent_cache.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;

struct VfsSetupResult {
    GpuVfs vfs{};
    MultiPchPlan pch_plan;
    std::vector<int32_t> all_tu_fids;
    std::vector<uint64_t> tu_tail_weights;
    bool vfs_tier1_hit = false;
    bool have_tracking = false;
    uint64_t vfs_stat_hash = 0;
    uint64_t cur_pch_sig_lo = 0;
    uint64_t cur_pch_sig_hi = 0;
    double host_vfs_ms = 0.0;
};

uint64_t compute_vfs_stat_hash(
    const std::vector<VfsTrackedFile>& files,
    const std::vector<VfsTrackedDir>& dirs)
{
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix((uint64_t)files.size());
    for (const auto& f : files) {
        mix((uint64_t)f.st_dev);
        mix((uint64_t)f.st_ino);
        mix((uint64_t)f.st_size);
        mix((uint64_t)f.mtime_sec);
        mix((uint64_t)f.mtime_nsec);
    }
    mix((uint64_t)dirs.size());
    for (const auto& d : dirs) {
        mix(d.exists ? 1ULL : 0ULL);
        mix((uint64_t)d.st_dev);
        mix((uint64_t)d.st_ino);
        mix((uint64_t)d.mtime_sec);
        mix((uint64_t)d.mtime_nsec);
    }
    return h ? h : 1ULL;
}

uint32_t compute_max_pchs(const CliOpts& opt, DaemonState* daemon, bool enable_pch) {
    if (!enable_pch) return 0u;
    bool high_vram = daemon ? (gpu_dev_info().vram_bytes >= (20ULL << 30)) : true;
    size_t n_in = opt.inputs.size();
    uint32_t max_pchs = 4u;
    if (n_in >= 1000)     max_pchs = high_vram ? 44u : 16u;
    else if (n_in >= 400) max_pchs = high_vram ? 28u : 12u;
    else if (n_in >= 128) max_pchs = 8u;
    if (const char* env_pchs = getenv("GPUCC_MAX_PCHS")) {
        int v = atoi(env_pchs);
        if (v >= 0 && v <= 64) max_pchs = (uint32_t)v;
    }
    return max_pchs;
}

void build_daemon_keys(
    const CliOpts& opt, bool enable_pch, uint32_t max_pchs,
    std::string& env_key, std::string& req_key)
{
    char cwdbuf[4096];
    std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
    env_key.reserve(1024);
    env_key.append(cwd); env_key.push_back('\0');
    env_key.append(std::to_string(opt.compile_flags)); env_key.push_back('\0');
    env_key.push_back(opt.is_c11 ? '1' : '0');
    env_key.push_back(opt.nostdinc ? '1' : '0');
    env_key.push_back('\0');
    env_key.append(opt.builtin_inc); env_key.push_back('\0');
    for (const auto& s : opt.inc_dirs) { env_key.append("I:"); env_key.append(s); env_key.push_back('\0'); }
    for (const auto& s : opt.defines) { env_key.append("D:"); env_key.append(s); env_key.push_back('\0'); }
    for (const auto& s : opt.force_includes) { env_key.append("F:"); env_key.append(s); env_key.push_back('\0'); }

    req_key.reserve(env_key.size() + opt.inputs.size() * 64 + 64);
    req_key.append(env_key);
    req_key.push_back(enable_pch ? 'P' : 'N');
    req_key.push_back(getenv("GPUCC_NO_COMP_PCH") ? 'S' : 'C');
    req_key.append(std::to_string(max_pchs)); req_key.push_back('\0');
    for (const auto& s : opt.inputs) { req_key.append(s); req_key.push_back('\0'); }
}

bool setup_vfs_and_snapshot(
    const CliOpts& opt,
    DaemonState* daemon,
    bool enable_pch,
    uint32_t max_pchs,
    std::thread& cuda_init_thr,
    Clock::time_point& wall_t0,
    VfsSetupResult& res)
{
    auto t0 = Clock::now();
    std::string env_key, req_key;
    build_daemon_keys(opt, enable_pch, max_pchs, env_key, req_key);
    const uint64_t req_key_hash = fnv1a_hash(req_key.data(), (uint32_t)req_key.size());
    if (daemon) {
        daemon->release_big_gpu_pools_if_low_vram(opt.inputs.size(), req_key_hash);
    }

    // Tier-1: Daemon 4-Slot LRU VRAM VFS+Pass0 Snapshot (1-us inotify + parallel fstatat fallback)
    DaemonVfsSnapshot* target_slot = nullptr;
    if (daemon) {
        DaemonVfsSnapshot* hit_slot = daemon->find_vfs_slot(req_key_hash, req_key);
        if (hit_slot) {
            if (hit_slot->validate_disk_unchanged()) {
                hit_slot->last_used = ++daemon->lru_clock;
                if (daemon->active_pp_vfs_data != hit_slot->cached_vfs.d_data) {
                    daemon->clear_active_pp();
                }
                res.vfs_tier1_hit   = true;
                res.have_tracking   = true;
                res.vfs_stat_hash   = hit_slot->vfs_stat_hash;
                res.vfs             = hit_slot->cached_vfs;
                res.all_tu_fids     = hit_slot->cached_tu_fids;
                res.tu_tail_weights = hit_slot->cached_tu_weights;
                res.pch_plan        = hit_slot->cached_pch_plan;
                res.cur_pch_sig_lo  = hit_slot->pch_sig_lo;
                res.cur_pch_sig_hi  = hit_slot->pch_sig_hi;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-VFS] Daemon Tier-1 VRAM VFS+Pass0 cache HIT (%zu files, %zu dirs validated)\n",
                            hit_slot->tracked_files.size(), hit_slot->tracked_dirs.size());
                    fflush(stderr);
                }
                auto t1 = Clock::now();
                res.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                return true;
            }
            // Disk changed: reuse this slot's slab after invalidating
            hit_slot->invalidate(false);
            target_slot = hit_slot;
        }
    }

    // Tier-2: Persistent Content-Addressed VFS Snapshot Cache (/dev/shm L1 + /var/tmp L2)
    gpucc::cache::PersistentVfsHandle pvf_handle;
    bool pvf_hit = gpucc::cache::try_open_and_validate_persistent_vfs(req_key, pvf_handle);
    if (pvf_hit) {
        if (cuda_init_thr.joinable()) {
            cuda_init_thr.join();
            wall_t0 = Clock::now();
            t0 = wall_t0;
        }
        if (daemon) {
            if (!target_slot) target_slot = daemon->pick_vfs_victim();
            if (daemon->active_pp_vfs_data == target_slot->cached_vfs.d_data) {
                gpu_frontend_invalidate_pp_cache();
                daemon->clear_active_pp();
            }
            target_slot->invalidate(false);
        }
        if (gpucc::cache::upload_persistent_vfs(pvf_handle, res.vfs, target_slot ? &target_slot->slab : nullptr)) {
            res.all_tu_fids     = std::move(pvf_handle.all_tu_fids);
            res.tu_tail_weights = std::move(pvf_handle.tu_tail_weights);
            res.pch_plan        = std::move(pvf_handle.pch_plan);
            res.cur_pch_sig_lo  = pvf_handle.pch_sig_lo;
            res.cur_pch_sig_hi  = pvf_handle.pch_sig_hi;
            res.have_tracking   = true;
            res.vfs_stat_hash   = compute_vfs_stat_hash(pvf_handle.tracked_files, pvf_handle.tracked_dirs);
            if (daemon && target_slot) {
                target_slot->req_key_hash      = req_key_hash;
                target_slot->vfs_stat_hash     = res.vfs_stat_hash;
                target_slot->req_key           = req_key;
                target_slot->tracked_files     = std::move(pvf_handle.tracked_files);
                target_slot->tracked_dirs      = std::move(pvf_handle.tracked_dirs);
                target_slot->dir_file_order    = std::move(pvf_handle.dir_file_order);
                target_slot->val_units         = std::move(pvf_handle.val_units);
                target_slot->arm_inotify();
                target_slot->cached_vfs        = res.vfs;
                target_slot->cached_tu_fids    = res.all_tu_fids;
                target_slot->cached_tu_weights = res.tu_tail_weights;
                target_slot->cached_pch_plan   = res.pch_plan;
                target_slot->pch_sig_lo        = res.cur_pch_sig_lo;
                target_slot->pch_sig_hi        = res.cur_pch_sig_hi;
                target_slot->last_used         = ++daemon->lru_clock;
                target_slot->valid             = true;
                gpu_frontend_invalidate_pp_cache();
                daemon->clear_active_pp();
            }
            if (getenv("GPUCC_TRACE")) {
                fprintf(stderr, "[TRACE-VFS] Persistent /dev/shm VFS cache HIT (%u files, %.2fMB WC-DMA)\n",
                        res.vfs.num_files, pvf_handle.upload_total_bytes / 1048576.0);
                fflush(stderr);
            }
            auto t1 = Clock::now();
            res.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return true;
        }
    }

    // Cold Miss: full HostVfsBuilder scan + assembly + H2D upload
    HostVfsBuilder vfs_b;
    res.all_tu_fids = vfs_b.build_host(
        opt.inputs, opt.inc_dirs, opt.builtin_inc, opt.defines,
        opt.force_includes, opt.nostdinc, opt.compile_flags, opt.is_c11,
        enable_pch ? &res.pch_plan : nullptr, max_pchs,
        daemon ? &daemon->vfs_cache : nullptr);
    if (res.all_tu_fids.empty() && !opt.inputs.empty()) {
        return false;
    }
    if (res.all_tu_fids.size() > opt.batch_size) {
        vfs_b.compute_tu_tail_weights(res.all_tu_fids, res.tu_tail_weights);
    }

    // Collect file/dir tracking + content-addressed PCH signature (in BOTH daemon and standalone modes!)
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;
    res.have_tracking = vfs_b.collect_tracking_and_pch_sig(
        env_key, res.pch_plan, tracked_files, tracked_dirs, res.cur_pch_sig_lo, res.cur_pch_sig_hi);
    if (res.have_tracking) {
        res.vfs_stat_hash = compute_vfs_stat_hash(tracked_files, tracked_dirs);
    }

    // Join background CUDA init thread right before H2D upload
    if (cuda_init_thr.joinable()) {
        cuda_init_thr.join();
        wall_t0 = Clock::now();
        t0 = wall_t0;
    }

    if (daemon) {
        if (!target_slot) target_slot = daemon->pick_vfs_victim();
        target_slot->invalidate(false);
        gpu_frontend_invalidate_pp_cache();
        daemon->clear_active_pp();
    }
    vfs_b.upload_to_gpu(res.vfs, target_slot ? &target_slot->slab : nullptr);

    if (res.have_tracking) {
        // Persist VFS snapshot to /dev/shm (+ /var/tmp) for future cold processes / fresh daemons
        gpucc::cache::save_persistent_vfs(
            req_key, vfs_b, tracked_files, tracked_dirs,
            res.all_tu_fids, res.tu_tail_weights, res.pch_plan,
            res.cur_pch_sig_lo, res.cur_pch_sig_hi);
    }

    if (daemon && target_slot && res.have_tracking) {
        target_slot->req_key_hash      = req_key_hash;
        target_slot->vfs_stat_hash     = res.vfs_stat_hash;
        target_slot->req_key           = req_key;
        target_slot->tracked_files     = std::move(tracked_files);
        target_slot->tracked_dirs      = std::move(tracked_dirs);
        target_slot->build_validation_plan();
        target_slot->cached_vfs        = res.vfs;
        target_slot->cached_tu_fids    = res.all_tu_fids;
        target_slot->cached_tu_weights = res.tu_tail_weights;
        target_slot->cached_pch_plan   = res.pch_plan;
        target_slot->pch_sig_lo        = res.cur_pch_sig_lo;
        target_slot->pch_sig_hi        = res.cur_pch_sig_hi;
        target_slot->last_used         = ++daemon->lru_clock;
        target_slot->valid             = true;
    }

    auto t1 = Clock::now();
    res.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

const GpuPchContext* setup_multi_pch(
    const CliOpts& opt,
    DaemonState* daemon,
    bool enable_pch,
    const VfsSetupResult& vfs_res,
    GpuPchContext& local_pch_ctx,
    double& pch_build_ms)
{
    pch_build_ms = 0.0;
    if (!enable_pch || vfs_res.pch_plan.synth_fids.empty()) return nullptr;
    const uint32_t K = (uint32_t)vfs_res.pch_plan.synth_fids.size();

    // Tier-1 / Tier-2: Daemon 4-Slot LRU VRAM Multi-PCH Cache
    if (daemon && (vfs_res.vfs_tier1_hit || vfs_res.have_tracking)) {
        DaemonPchSlot* hit = daemon->find_pch_slot(K, opt.compile_flags, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
        if (hit) {
            hit->last_used = ++daemon->lru_clock;
            if (vfs_res.vfs_tier1_hit &&
                daemon->active_pp_pch_matches(vfs_res.vfs.d_data, K, opt.compile_flags,
                                              vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi)) {
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-1 VRAM PCH cache HIT (%u PCHs, 0.00ms!)\n",
                            hit->ctx.num_pchs);
                    fflush(stderr);
                }
                return &hit->ctx;
            }
            if (!pp_try_load_persistent_pass0_and_pchs(
                    vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                    vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi, pch_build_ms)) {
                gpu_pp_refresh_pch_states(vfs_res.vfs, vfs_res.pch_plan.synth_fids, pch_build_ms);
                pp_save_persistent_pass0_and_pchs(
                    vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                    vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
            }
            daemon->set_active_pp_pch(vfs_res.vfs.d_data, K, opt.compile_flags,
                                      vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
            if (getenv("GPUCC_TRACE")) {
                fprintf(stderr, "[TRACE-PCH] Daemon Tier-2 VRAM PCH cache HIT (%u PCHs, refresh=%.2fms!)\n",
                        hit->ctx.num_pchs, pch_build_ms);
                fflush(stderr);
            }
            return &hit->ctx;
        }
    }

    // Tier-3: Persistent Two-Tier (/dev/shm L1 + /var/tmp L2) Multi-PCH + Pass0 Cache with WC-DMA!
    if (vfs_res.have_tracking && (vfs_res.cur_pch_sig_lo != 0 || vfs_res.cur_pch_sig_hi != 0)) {
        auto tp0 = Clock::now();
        DaemonPchSlot* slot = daemon ? daemon->pick_pch_victim() : nullptr;
        GpuPchContext& target_ctx = slot ? slot->ctx : local_pch_ctx;
        gpucc::cache::PersistentPchLoadJob load_job;
        if (gpucc::cache::prepare_persistent_pch_load(
                opt.compile_flags, K, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi,
                target_ctx, load_job)) {
            double pp0_ms = 0.0;
            bool pp0_hit = pp_try_load_persistent_pass0_and_pchs(
                vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi, pp0_ms);
            bool dma_ok = false;
            if (pp0_hit) {
                // Both Pass0+PpPch AND Multi-PCH hit /dev/shm -> pure WC-pinned DMA (~10-15ms total!)
                dma_ok = gpucc::cache::execute_persistent_pch_dma(load_job);
            } else {
                // Overlap parallel WC-pinned H2D DMA on non-blocking streams with gpu_pp_refresh_pch_states on stream 0!
                std::thread dma_thr([&]() {
                    dma_ok = gpucc::cache::execute_persistent_pch_dma(load_job);
                });
                gpu_pp_refresh_pch_states(vfs_res.vfs, vfs_res.pch_plan.synth_fids, pp0_ms);
                dma_thr.join();
                if (dma_ok) {
                    pp_save_persistent_pass0_and_pchs(
                        vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                        vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
                }
            }

            if (dma_ok && target_ctx.num_pchs == K) {
                pch_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                if (slot) {
                    slot->compile_flags = opt.compile_flags;
                    slot->sig_lo        = vfs_res.cur_pch_sig_lo;
                    slot->sig_hi        = vfs_res.cur_pch_sig_hi;
                    slot->last_used     = ++daemon->lru_clock;
                    slot->valid         = true;
                    daemon->set_active_pp_pch(vfs_res.vfs.d_data, K, opt.compile_flags,
                                              vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
                }
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Persistent /dev/shm Multi-PCH cache HIT (%u PCHs, total=%.2fms, pp0=%s %.2fms!)\n",
                            K, pch_build_ms, pp0_hit ? "HIT" : "REFRESH", pp0_ms);
                    fflush(stderr);
                }
                return &target_ctx;
            }
            gpu_release_multi_pch(target_ctx);
        }
    }

    // Cold Miss: build Multi-PCH on GPU and persist to /dev/shm (+ /var/tmp)
    DaemonPchSlot* slot = daemon ? daemon->pick_pch_victim() : nullptr;
    GpuPchContext& target_ctx = slot ? slot->ctx : local_pch_ctx;
    gpu_build_multi_pch(vfs_res.vfs, vfs_res.pch_plan.synth_fids, opt.compile_flags,
                        target_ctx, pch_build_ms);
    if (target_ctx.num_pchs > 0) {
        if (vfs_res.have_tracking && (vfs_res.cur_pch_sig_lo != 0 || vfs_res.cur_pch_sig_hi != 0)) {
            gpucc::cache::save_persistent_pch(
                opt.compile_flags, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi, target_ctx);
            pp_save_persistent_pass0_and_pchs(
                vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
        }
        if (slot) {
            slot->compile_flags = opt.compile_flags;
            slot->sig_lo        = vfs_res.cur_pch_sig_lo;
            slot->sig_hi        = vfs_res.cur_pch_sig_hi;
            slot->last_used     = ++daemon->lru_clock;
            slot->valid         = true;
            daemon->set_active_pp_pch(vfs_res.vfs.d_data, K, opt.compile_flags,
                                      vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
        }
        return &target_ctx;
    }
    return nullptr;
}

// Tail-Wave Scheduling (multi-wave builds):
// Place lightest/purest TUs in final wave and interleave heavier/top_asm TUs across Waves 0..W-2.
std::vector<uint32_t> build_tail_wave_order(
    uint32_t total_tus, uint32_t batch_size, uint32_t num_waves,
    const std::vector<uint64_t>& tu_tail_weights)
{
    std::vector<uint32_t> wave_order(total_tus);
    for (uint32_t i = 0; i < total_tus; i++) wave_order[i] = i;
    if (num_waves <= 1 || getenv("GPUCC_NO_TAIL_SCHED") || tu_tail_weights.size() != total_tus) {
        return wave_order;
    }

    std::vector<uint32_t> sorted_idx(total_tus);
    for (uint32_t i = 0; i < total_tus; i++) sorted_idx[i] = i;
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](uint32_t a, uint32_t b) {
        if (tu_tail_weights[a] != tu_tail_weights[b]) return tu_tail_weights[a] > tu_tail_weights[b];
        return a < b;
    });
    uint32_t early_waves = num_waves - 1;
    uint32_t early_cnt   = early_waves * batch_size;
    uint32_t last_cnt    = total_tus - early_cnt;
    for (uint32_t i = 0; i < last_cnt; i++) {
        wave_order[early_cnt + i] = sorted_idx[early_cnt + i];
    }
    std::vector<uint32_t> w_fill(early_waves, 0);
    for (uint32_t r = 0; r < early_cnt; r++) {
        uint32_t w = r % early_waves;
        wave_order[w * batch_size + w_fill[w]++] = sorted_idx[r];
    }
    return wave_order;
}

void print_compile_profile(
    const CompileProfile& tot, uint32_t num_waves,
    double pch_build_ms, uint32_t npchs, bool is_daemon,
    const LinkProfile* link_prof = nullptr)
{
    double gpu_total = pch_build_ms + tot.gpu_preprocess_ms + tot.gpu_lex_dfa_ms + tot.gpu_lex_tok_ms +
                       tot.gpu_struct_idx_ms + tot.gpu_decl_pass_ms + tot.gpu_func_sort_ms +
                       tot.gpu_func_parse_ir_ms + tot.gpu_ir_opt_regalloc_ms +
                       tot.gpu_x86_lower_ms + tot.gpu_elf_build_ms;
    printf("[gpucc profile] Arch=D TUs=%u Waves=%u Funcs=%u Tokens=%u PP=%.2fMB Code=%.1fKB%s%s\n",
           tot.total_tus, num_waves, tot.total_funcs, tot.total_tokens,
           tot.total_pp_bytes / 1048576.0, tot.total_code_bytes / 1024.0,
           npchs ? " [Multi-PCH]" : "",
           is_daemon ? " [Daemon]" : "");
    if (npchs > 0) {
        printf("  HostVFS+H2D=%.2fms | PCH(%u)=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms",
               tot.host_vfs_ms, npchs, pch_build_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
               tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
               tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
               tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
    } else {
        printf("  HostVFS+H2D=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms",
               tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
               tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
               tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
               tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
    }
    if (link_prof) {
        printf(" | Link=%.2fms\n", link_prof->total_link_ms);
    } else {
        printf("\n");
    }
    printf("  GPU_Total=%.2fms | Wall_Total=%.2fms\n", gpu_total, tot.total_wall_ms);
}

std::string escape_tok_text(const char* src, uint32_t off, uint32_t len, uint32_t src_size) {
    std::string out;
    if (!src || len == 0 || off >= src_size) return out;
    uint32_t avail = src_size - off;
    uint32_t take = (len < avail) ? len : avail;
    if (take > 48u) take = 48u;
    out.reserve(take + 8);
    for (uint32_t i = 0; i < take; i++) {
        unsigned char c = (unsigned char)src[off + i];
        if (c == '\n') out.append("\\n");
        else if (c == '\r') out.append("\\r");
        else if (c == '\t') out.append("\\t");
        else if (c == '"') out.append("\\\"");
        else if (c == '\\') out.append("\\\\");
        else if (c < 0x20 || c >= 0x7f) {
            char hex[8];
            snprintf(hex, sizeof(hex), "\\x%02x", (unsigned)c);
            out.append(hex);
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

uint32_t count_unmatched_braces_tu(
    uint32_t tok_start,
    uint32_t tok_count,
    const uint8_t* h_kind,
    const uint32_t* h_match,
    uint32_t total_tokens)
{
    uint32_t unmatched = 0;
    if (tok_start >= total_tokens || tok_count == 0) return 0;
    uint32_t tok_end = (tok_count <= total_tokens - tok_start) ? (tok_start + tok_count) : total_tokens;
    for (uint32_t g = tok_start; g < tok_end; g++) {
        uint8_t k = h_kind[g];
        if (k == TK_LBRACE) {
            uint32_t m = h_match[g];
            if (m == UINT32_MAX || m < tok_start || m >= tok_end || h_kind[m] != TK_RBRACE || h_match[m] != g) {
                unmatched++;
            }
        } else if (k == TK_RBRACE) {
            uint32_t m = h_match[g];
            if (m == UINT32_MAX || m < tok_start || m >= tok_end || h_kind[m] != TK_LBRACE || h_match[m] != g) {
                unmatched++;
            }
        }
    }
    return unmatched;
}

bool read_file_bytes(int dir_fd, const std::string& rel_name, const std::string& full_path, std::vector<uint8_t>& out) {
    int fd = (dir_fd >= 0 && !rel_name.empty())
                 ? ::openat(dir_fd, rel_name.c_str(), O_RDONLY)
                 : ::open(full_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return false;
    }
    out.resize((size_t)st.st_size);
    size_t done = 0;
    while (done < out.size()) {
        ssize_t r = ::read(fd, out.data() + done, out.size() - done);
        if (r <= 0) {
            ::close(fd);
            return false;
        }
        done += (size_t)r;
    }
    ::close(fd);
    return true;
}

bool verify_ar_archive_elfs(const std::string& archive_path, std::string& err_out) {
    std::vector<uint8_t> data;
    if (!read_file_bytes(-1, "", archive_path, data)) {
        err_out = "cannot read archive '" + archive_path + "'";
        return false;
    }
    if (data.size() < 8 || memcmp(data.data(), "!<arch>\n", 8) != 0) {
        err_out = "invalid ar archive magic in '" + archive_path + "'";
        return false;
    }
    size_t pos = 8;
    while (pos + 60 <= data.size()) {
        const char* hdr = reinterpret_cast<const char*>(data.data() + pos);
        if (hdr[58] != '`' || hdr[59] != '\n') {
            err_out = "corrupt ar member header in '" + archive_path + "'";
            return false;
        }
        char sz_buf[11];
        memcpy(sz_buf, hdr + 48, 10);
        sz_buf[10] = '\0';
        size_t msz = (size_t)strtoull(sz_buf, nullptr, 10);
        pos += 60;
        if (msz > data.size() - pos) {
            err_out = "truncated ar member in '" + archive_path + "'";
            return false;
        }
        bool is_special = (hdr[0] == '/' && (hdr[1] == ' ' || hdr[1] == '/'));
        if (!is_special) {
            std::string merr;
            if (!verify_elf64_obj(data.data() + pos, msz, merr)) {
                err_out = "archive '" + archive_path + "': " + merr;
                return false;
            }
        }
        pos += msz;
        if (pos & 1u) pos++;
    }
    return true;
}

bool verify_sink_elfs(const OutputSink& sink) {
    if (!sink.archive_path.empty()) {
        std::string err;
        if (!verify_ar_archive_elfs(sink.archive_path, err)) {
            fprintf(stderr, "[GPUCC_VERIFY_FAIL] %s\n", err.c_str());
            fflush(stderr);
            return false;
        }
        return true;
    }
    std::vector<uint8_t> buf;
    for (size_t i = 0; i < sink.paths.size(); i++) {
        std::string rel = (i < sink.rel_names.size()) ? sink.rel_names[i] : std::string();
        if (!read_file_bytes(sink.dir_fd, rel, sink.paths[i], buf)) {
            fprintf(stderr, "[GPUCC_VERIFY_FAIL] cannot read emitted ELF '%s'\n", sink.paths[i].c_str());
            fflush(stderr);
            return false;
        }
        std::string err;
        if (!verify_elf64_obj(buf.data(), buf.size(), err)) {
            fprintf(stderr, "[GPUCC_VERIFY_FAIL] ELF verification failed for '%s': %s\n",
                    sink.paths[i].c_str(), err.c_str());
            fflush(stderr);
            return false;
        }
    }
    return true;
}

bool verify_vram_obj_elf(const VramObjDesc& d) {
    if (d.size == 0 || !d.d_ptr) return true;
    std::vector<uint8_t> tmp(d.size);
    CUDA_CHECK(cudaMemcpy(tmp.data(), d.d_ptr, d.size, cudaMemcpyDeviceToHost));
    std::string err;
    if (!verify_elf64_obj(tmp.data(), tmp.size(), err)) {
        fprintf(stderr, "[GPUCC_VERIFY_FAIL] ELF verification failed for '%s': %s\n",
                d.name.c_str(), err.c_str());
        fflush(stderr);
        return false;
    }
    return true;
}

bool upload_hybrid_ram_objs_to_arena(
    std::vector<CompiledObjResult::HybridRamObj>& objs,
    const std::vector<std::string>& input_names,
    bool do_verify_elf,
    VramLinkArena& arena)
{
    if (objs.empty()) return true;
    auto t0 = Clock::now();

    if (arena.skip_hybrid_h2d) {
        // Zero-copy move fast path for kernel linker: 0 heap allocations, 0 memset, 0 memcpy!
        arena.hybrid_owned_objs.reserve(arena.hybrid_owned_objs.size() + objs.size());
        for (size_t i = 0; i < objs.size(); i++) {
            uint32_t orig_idx = objs[i].orig_idx;
            if (do_verify_elf) {
                std::string err;
                const char* nm = (orig_idx < input_names.size()) ? input_names[orig_idx].c_str() : "<hybrid>";
                if (!verify_elf64_obj(objs[i].elf_bytes.data(), objs[i].elf_bytes.size(), err)) {
                    fprintf(stderr, "[GPUCC_VERIFY_FAIL] ELF verification failed for '%s': %s\n", nm, err.c_str());
                    fflush(stderr);
                    return false;
                }
            }
            if (orig_idx >= arena.compiled_tu_objs.size()) {
                arena.compiled_tu_objs.resize(orig_idx + 1);
            }
            uint32_t sz = (uint32_t)objs[i].elf_bytes.size();
            arena.hybrid_owned_objs.push_back(std::move(objs[i].elf_bytes));
            const uint8_t* hp = (sz > 0u) ? arena.hybrid_owned_objs.back().data() : nullptr;

            VramObjDesc& desc = arena.compiled_tu_objs[orig_idx];
            desc.tu_index = orig_idx;
            desc.origin   = objs[i].origin;
            desc.size     = sz;
            desc.d_ptr    = nullptr;
            desc.h_ptr    = hp;
            if (orig_idx < input_names.size()) {
                desc.name         = input_names[orig_idx];
                desc.obj_basename = fast_stem(desc.name) + ".o";
            }
        }
        arena.hybrid_tus += objs.size();
        arena.hybrid_reup_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return true;
    }

    size_t total_packed = 0;
    std::vector<size_t> offs(objs.size(), 0);
    for (size_t i = 0; i < objs.size(); i++) {
        if (do_verify_elf) {
            std::string err;
            const char* nm = (objs[i].orig_idx < input_names.size()) ? input_names[objs[i].orig_idx].c_str() : "<hybrid>";
            if (!verify_elf64_obj(objs[i].elf_bytes.data(), objs[i].elf_bytes.size(), err)) {
                fprintf(stderr, "[GPUCC_VERIFY_FAIL] ELF verification failed for '%s': %s\n", nm, err.c_str());
                fflush(stderr);
                return false;
            }
        }
        offs[i] = total_packed;
        total_packed += (objs[i].elf_bytes.size() + 15ULL) & ~15ULL;
    }

    uint8_t* d_base = nullptr;
    const uint8_t* h_base = nullptr;
    if (total_packed > 0) {
        std::vector<uint8_t> packed(total_packed, 0);
        for (size_t i = 0; i < objs.size(); i++) {
            if (!objs[i].elf_bytes.empty()) {
                memcpy(packed.data() + offs[i], objs[i].elf_bytes.data(), objs[i].elf_bytes.size());
            }
        }
        if (!arena.skip_hybrid_h2d) {
            d_base = arena.append_h2d(packed.data(), packed.size(), 16);
            arena.h2d_bytes += packed.size();
        }
        arena.host_slabs.push_back(std::move(packed));
        h_base = arena.host_slabs.back().data();
    }

    for (size_t i = 0; i < objs.size(); i++) {
        uint32_t orig_idx = objs[i].orig_idx;
        if (orig_idx >= arena.compiled_tu_objs.size()) {
            arena.compiled_tu_objs.resize(orig_idx + 1);
        }
        VramObjDesc& desc = arena.compiled_tu_objs[orig_idx];
        desc.tu_index = orig_idx;
        desc.origin   = objs[i].origin;
        desc.size     = (uint32_t)objs[i].elf_bytes.size();
        desc.d_ptr    = (desc.size > 0u && d_base) ? (d_base + offs[i]) : nullptr;
        desc.h_ptr    = (desc.size > 0u && h_base) ? (h_base + offs[i]) : nullptr;
        if (orig_idx < input_names.size()) {
            desc.name         = input_names[orig_idx];
            desc.obj_basename = fast_stem(desc.name) + ".o";
        }
    }
    arena.hybrid_tus += objs.size();
    arena.hybrid_reup_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return true;
}

struct CompileRunSummary {
    CompileProfile prof{};
    uint32_t num_waves = 0;
    double pch_build_ms = 0.0;
    uint32_t npchs = 0;
};

int run_compile_impl(
    const CliOpts& opt,
    DaemonState* daemon,
    VramLinkArena* vram_arena,
    CompileRunSummary* summary_out)
{
    // Validate all input files exist and are readable before launching GPU work
    for (const auto& inp : opt.inputs) {
        struct stat st{};
        if (::stat(inp.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || ::access(inp.c_str(), R_OK) != 0) {
            fprintf(stderr, "gpucc: error: cannot open input file '%s'\n", inp.c_str());
            fflush(stderr);
            return 1;
        }
    }

    const char* env_v = getenv("GPUCC_VERIFY");
    const bool env_verify       = (env_v && env_v[0] && strcmp(env_v, "0") != 0);
    const bool do_verify_ir     = opt.verify_ir || env_verify;
    const bool do_verify_elf    = opt.verify_elf || env_verify;
    const bool do_verify_braces = opt.verify_braces || env_verify;
    const bool syntax_only      = (opt.compile_flags & CF_SYNTAX_ONLY) != 0;
    const bool skip_elf         = syntax_only ||
                                  (opt.dump_ir && !opt.compile_only && opt.out_file.empty() &&
                                   opt.out_dir.empty() && opt.emit_archive.empty());
    const bool in_vram_mode     = (vram_arena != nullptr);
    const bool need_outputs     = !opt.dump_pp && !opt.dump_tokens && !skip_elf;
    const bool need_disk_outputs = need_outputs && !in_vram_mode;

    int out_dir_fd = -1;
    if (need_disk_outputs && !opt.out_dir.empty() && opt.emit_archive.empty()) {
        out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (out_dir_fd < 0) {
            std::error_code ec;
            std::filesystem::create_directories(opt.out_dir, ec);
            out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        }
    }

    std::unordered_map<std::string, int> stem_counts;
    stem_counts.reserve(opt.inputs.size() * 2 + 16);
    for (const auto& p : opt.inputs) stem_counts[fast_stem(p)]++;

    // Cold-start overlap: initialize CUDA context + WC-pinned DMA pool in background with HostVfsBuilder
    std::thread cuda_init_thr;
    if (!daemon) {
        cuda_init_thr = std::thread([]() {
            cudaFree(0);
            size_t stsz = 28672u;
            if (const char* s = getenv("GPUCC_STACK_SIZE"); s && s[0]) {
                unsigned long v = strtoul(s, nullptr, 10);
                if (v >= 4096ul && v <= 131072ul) stsz = (size_t)v;
            }
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, stsz));
            (void)gpu_dev_info();
            gpucc::cache::warm_wc_h2d_pool();
        });
    }

    auto wall_t0 = Clock::now();
    CompileProfile tot{};
    tot.total_tus = (uint32_t)opt.inputs.size();

    bool enable_pch = !opt.dump_pp && !opt.dump_tokens &&
                      (opt.inputs.size() >= 16 && getenv("GPUCC_NO_PCH") == nullptr);
    uint32_t max_pchs = compute_max_pchs(opt, daemon, enable_pch);

    VfsSetupResult vfs_res;
    if (!setup_vfs_and_snapshot(opt, daemon, enable_pch, max_pchs, cuda_init_thr, wall_t0, vfs_res) ||
        vfs_res.all_tu_fids.size() < opt.inputs.size()) {
        if (cuda_init_thr.joinable()) cuda_init_thr.join();
        if (out_dir_fd >= 0) ::close(out_dir_fd);
        fprintf(stderr, "gpucc: error: cannot open input file '%s'\n",
                opt.inputs.empty() ? "" : opt.inputs[0].c_str());
        fflush(stderr);
        return 1;
    }
    for (size_t i = 0; i < vfs_res.all_tu_fids.size(); i++) {
        if (vfs_res.all_tu_fids[i] < 0) {
            if (cuda_init_thr.joinable()) cuda_init_thr.join();
            if (out_dir_fd >= 0) ::close(out_dir_fd);
            fprintf(stderr, "gpucc: error: cannot open input file '%s'\n", opt.inputs[i].c_str());
            fflush(stderr);
            return 1;
        }
    }
    tot.host_vfs_ms = vfs_res.host_vfs_ms;

    uint32_t total_tus = (uint32_t)vfs_res.all_tu_fids.size();
    uint32_t num_waves = (total_tus + opt.batch_size - 1) / opt.batch_size;
    std::vector<uint32_t> wave_order;
    if (opt.dump_pp || opt.dump_tokens || opt.dump_ir) {
        wave_order.resize(total_tus);
        for (uint32_t i = 0; i < total_tus; i++) wave_order[i] = i;
    } else {
        wave_order = build_tail_wave_order(total_tus, opt.batch_size, num_waves, vfs_res.tu_tail_weights);
    }

    std::vector<std::string> all_out_paths(total_tus);
    std::vector<std::string> all_rel_names(total_tus);
    if (need_disk_outputs) {
        for (uint32_t pos = 0; pos < total_tus; pos++) {
            uint32_t orig_idx = wave_order[pos];
            bool dup = stem_counts[fast_stem(opt.inputs[orig_idx])] > 1;
            if (!opt.batch_out_files.empty() && orig_idx < opt.batch_out_files.size() &&
                !opt.batch_out_files[orig_idx].empty()) {
                all_out_paths[pos] = opt.batch_out_files[orig_idx];
                all_rel_names[pos] = fast_stem(opt.batch_out_files[orig_idx]) + ".o";
            } else if (total_tus == 1 && !opt.out_file.empty()) {
                all_out_paths[pos] = opt.out_file;
                all_rel_names[pos] = fast_stem(opt.out_file) + ".o";
            } else {
                make_obj_names(opt.inputs[orig_idx], opt.out_dir, orig_idx, dup,
                               all_out_paths[pos], all_rel_names[pos]);
            }
        }
    }

    if (in_vram_mode) {
        vram_arena->reset(total_tus);
    }

    OutdirPrecreator precreator;
    if (need_disk_outputs && !opt.out_dir.empty() && opt.emit_archive.empty() && out_dir_fd >= 0 && total_tus >= 32) {
        precreator.start(out_dir_fd, all_rel_names, opt.batch_size, num_waves);
    }

    PinnedBufferMgr pin_mgr;
    if (need_disk_outputs) {
        if (daemon) {
            pin_mgr.init_daemon(daemon->h_pinned[0], daemon->h_pinned[1], daemon->h_pinned_cap);
        } else {
            pin_mgr.init_cold(total_tus, opt.batch_size, num_waves);
        }
    }

    GpuPchContext local_pch_ctx;
    double pch_build_ms = 0.0;
    const GpuPchContext* active_pch = setup_multi_pch(
        opt, daemon, enable_pch, vfs_res, local_pch_ctx, pch_build_ms);

    int8_t* d_tu_pch_id = nullptr;
    if (active_pch && active_pch->num_pchs > 0) {
        if (daemon) d_tu_pch_id = daemon->ensure_d_pch_id(opt.batch_size);
        else CUDA_CHECK(cudaMalloc(&d_tu_pch_id, opt.batch_size));
    }

    TuDesc* d_tus = nullptr;
    if (daemon) d_tus = daemon->ensure_d_tus(opt.batch_size);
    else CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * opt.batch_size));

    GpuDiagArena diag_arena{};
    bool own_diag_arena = false;
    if (daemon) {
        diag_arena = daemon->ensure_diag_arena();
    } else {
        CUDA_CHECK(cudaMalloc(&diag_arena.d_recs, sizeof(GpuDiagRec) * GPU_MAX_DIAGS));
        CUDA_CHECK(cudaMemsetAsync(diag_arena.d_recs, 0, sizeof(GpuDiagRec) * GPU_MAX_DIAGS));
        CUDA_CHECK(cudaMalloc(&diag_arena.d_cnt, sizeof(uint32_t)));
        diag_arena.cap = GPU_MAX_DIAGS;
        own_diag_arena = true;
    }

    auto reset_diag = [&]() {
        CUDA_CHECK(cudaMemsetAsync(diag_arena.d_cnt, 0, sizeof(uint32_t)));
    };
    auto read_diag_cnt = [&]() -> uint32_t {
        uint32_t cnt = 0;
        CUDA_CHECK(cudaMemcpy(&cnt, diag_arena.d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return cnt;
    };

    TokenStreamSoA local_ts{};
    TokenStreamSoA& ts = daemon ? daemon->ts : local_ts;

    auto finish_and_return = [&](int rc) -> int {
        fflush(stdout);
        fflush(stderr);
        if (out_dir_fd >= 0) { ::close(out_dir_fd); out_dir_fd = -1; }
        if (daemon) {
            if (local_pch_ctx.num_pchs > 0) gpu_release_multi_pch(local_pch_ctx);
            return rc;
        }
        if (!in_vram_mode && !getenv("GPUCC_CLEAN_EXIT")) {
            _exit(rc);
        }
        pin_mgr.release_cold();
        if (local_ts.d_src) cudaFree(local_ts.d_src);
        if (local_ts.d_kind) {
            cudaFree(local_ts.d_kind); cudaFree(local_ts.d_off); cudaFree(local_ts.d_len); cudaFree(local_ts.d_val);
            cudaFree(local_ts.d_flags); cudaFree(local_ts.d_match); cudaFree(local_ts.d_depth); cudaFree(local_ts.d_line);
        }
        if (own_diag_arena) {
            if (diag_arena.d_recs) cudaFree(diag_arena.d_recs);
            if (diag_arena.d_cnt) cudaFree(diag_arena.d_cnt);
        }
        if (d_tu_pch_id) cudaFree(d_tu_pch_id);
        gpu_release_multi_pch(local_pch_ctx);
        cudaFree(d_tus);
        gpu_arch_d_release_pool();
        gpu_frontend_release_cache();
        HostVfsBuilder::free_gpu(vfs_res.vfs);
        return rc;
    };

    // Stage dump mode 1: -E / --dump-pp (Preprocess only, skip lexer/backend/linker)
    if (opt.dump_pp) {
        FILE* out_fp = stdout;
        bool close_out_fp = false;
        if (!opt.out_file.empty() && opt.out_file != "-") {
            out_fp = fopen(opt.out_file.c_str(), "wb");
            if (!out_fp) {
                fprintf(stderr, "gpucc: error: cannot open output file '%s'\n", opt.out_file.c_str());
                return finish_and_return(1);
            }
            close_out_fp = true;
        }
        std::vector<char> raw_buf;
        std::vector<char> clean_buf;
        bool pp_had_err = false;
        for (uint32_t w = 0; w < num_waves; w++) {
            uint32_t w_start = w * opt.batch_size;
            uint32_t w_count = (w_start + opt.batch_size <= total_tus) ? opt.batch_size : (total_tus - w_start);
            std::vector<TuDesc> h_tus(w_count);
            for (uint32_t i = 0; i < w_count; i++) {
                uint32_t orig_idx = wave_order[w_start + i];
                memset(&h_tus[i], 0, sizeof(TuDesc));
                h_tus[i].tu_id = i;
                h_tus[i].vfs_file_id = vfs_res.all_tu_fids[orig_idx];
            }
            CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
            reset_diag();
            double pp_ms = 0.0;
            run_gpu_preprocessor(vfs_res.vfs, d_tus, w_count, ts, pp_ms, false, nullptr, &diag_arena, opt.compile_flags);
            uint32_t h_pp_cnt = read_diag_cnt();
            if (h_pp_cnt > 0u) {
                std::vector<uint8_t> tu_failed(w_count, 0u);
                if (print_gpu_diagnostics(diag_arena, h_pp_cnt, vfs_res.vfs, ts, nullptr,
                                          opt.compile_flags, w_count, tu_failed)) {
                    pp_had_err = true;
                }
            }
            CUDA_CHECK(cudaMemcpy(h_tus.data(), d_tus, sizeof(TuDesc) * w_count, cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < w_count; i++) {
                uint32_t plen = h_tus[i].pp_len;
                if (plen == 0) continue;
                raw_buf.resize(plen);
                CUDA_CHECK(cudaMemcpy(raw_buf.data(), ts.d_src + h_tus[i].pp_off, plen, cudaMemcpyDeviceToHost));
                clean_buf.clear();
                clean_buf.reserve(plen);
                for (uint32_t b = 0; b < plen; b++) {
                    if (raw_buf[b] != '\0') clean_buf.push_back(raw_buf[b]);
                }
                if (!clean_buf.empty()) {
                    fwrite(clean_buf.data(), 1, clean_buf.size(), out_fp);
                }
            }
        }
        fflush(out_fp);
        if (close_out_fp) fclose(out_fp);
        return finish_and_return(pp_had_err ? 1 : 0);
    }

    // Stage dump mode 2: --dump-tokens (Frontend only: PP + Lexer + Brace Indexer)
    if (opt.dump_tokens) {
        uint32_t total_unmatched = 0;
        bool tok_had_err = false;
        for (uint32_t w = 0; w < num_waves; w++) {
            uint32_t w_start = w * opt.batch_size;
            uint32_t w_count = (w_start + opt.batch_size <= total_tus) ? opt.batch_size : (total_tus - w_start);
            std::vector<TuDesc> h_tus(w_count);
            for (uint32_t i = 0; i < w_count; i++) {
                uint32_t orig_idx = wave_order[w_start + i];
                memset(&h_tus[i], 0, sizeof(TuDesc));
                h_tus[i].tu_id = i;
                h_tus[i].vfs_file_id = vfs_res.all_tu_fids[orig_idx];
            }
            CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
            reset_diag();
            CompileProfile wp{};
            gpu_run_frontend(vfs_res.vfs, d_tus, w_count, ts, wp, nullptr, &diag_arena, opt.compile_flags);
            uint32_t h_fe_cnt = read_diag_cnt();
            if (h_fe_cnt > 0u) {
                std::vector<uint8_t> tu_failed(w_count, 0u);
                if (print_gpu_diagnostics(diag_arena, h_fe_cnt, vfs_res.vfs, ts, nullptr,
                                          opt.compile_flags, w_count, tu_failed)) {
                    tok_had_err = true;
                }
            }
            CUDA_CHECK(cudaMemcpy(h_tus.data(), d_tus, sizeof(TuDesc) * w_count, cudaMemcpyDeviceToHost));

            std::vector<char>     h_src(ts.src_size);
            std::vector<uint8_t>  h_kind(ts.total_tokens);
            std::vector<uint32_t> h_off(ts.total_tokens);
            std::vector<uint32_t> h_len(ts.total_tokens);
            std::vector<uint32_t> h_line(ts.total_tokens, 0u);
            std::vector<int32_t>  h_depth(ts.total_tokens);
            std::vector<uint32_t> h_match(ts.total_tokens);
            if (ts.src_size > 0 && ts.d_src) {
                CUDA_CHECK(cudaMemcpy(h_src.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
            }
            if (ts.total_tokens > 0) {
                CUDA_CHECK(cudaMemcpy(h_kind.data(),  ts.d_kind,  ts.total_tokens * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_off.data(),   ts.d_off,   ts.total_tokens * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_len.data(),   ts.d_len,   ts.total_tokens * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (ts.d_line) {
                    CUDA_CHECK(cudaMemcpy(h_line.data(), ts.d_line, ts.total_tokens * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                }
                CUDA_CHECK(cudaMemcpy(h_depth.data(), ts.d_depth, ts.total_tokens * sizeof(int32_t),  cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_match.data(), ts.d_match, ts.total_tokens * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }

            for (uint32_t i = 0; i < w_count; i++) {
                uint32_t orig_idx = wave_order[w_start + i];
                uint32_t tok_start = h_tus[i].tok_start;
                uint32_t tok_count = h_tus[i].tok_count;
                uint32_t unmatched = count_unmatched_braces_tu(
                    tok_start, tok_count, h_kind.data(), h_match.data(), ts.total_tokens);
                total_unmatched += unmatched;
                printf("=== TU %s tokens=%u unmatched_braces=%u ===\n",
                       opt.inputs[orig_idx].c_str(), tok_count, unmatched);
                uint32_t cur_line = 1u;
                uint32_t scan_pos = h_tus[i].pp_off;
                uint32_t tu_src_end = (h_tus[i].pp_off <= ts.src_size && h_tus[i].pp_len <= ts.src_size - h_tus[i].pp_off)
                                          ? (h_tus[i].pp_off + h_tus[i].pp_len)
                                          : ts.src_size;
                for (uint32_t loc = 0; loc < tok_count; loc++) {
                    uint32_t g = tok_start + loc;
                    if (g >= ts.total_tokens) break;
                    uint32_t line_no = h_line[g];
                    if (!ts.d_line) {
                        uint32_t target = (h_off[g] <= tu_src_end) ? h_off[g] : tu_src_end;
                        while (scan_pos < target) {
                            if (h_src[scan_pos] == '\n') cur_line++;
                            scan_pos++;
                        }
                        line_no = cur_line;
                    }
                    long long match_local = -1;
                    if (h_match[g] != UINT32_MAX && h_match[g] >= tok_start && h_match[g] < tok_start + tok_count) {
                        match_local = (long long)(h_match[g] - tok_start);
                    }
                    std::string esc = escape_tok_text(h_src.data(), h_off[g], h_len[g], ts.src_size);
                    printf("  [%u] line=%u depth=%d kind=%u match=%lld text=\"%s\"\n",
                           loc, line_no, h_depth[g], (unsigned)h_kind[g], match_local, esc.c_str());
                }
                if (do_verify_braces && unmatched > 0) {
                    fprintf(stderr, "[GPUCC_VERIFY_FAIL] frontend brace mismatch in '%s': %u unmatched brace(s)\n",
                            opt.inputs[orig_idx].c_str(), unmatched);
                }
            }
        }
        return finish_and_return((tok_had_err || (do_verify_braces && total_unmatched > 0)) ? 1 : 0);
    }

    std::thread writer_thr;
    std::vector<CompiledObjResult::HybridRamObj> pending_hybrid_objs;
    bool writer_err = false;
    bool had_error = false;
    double async_wait_ms = 0.0;
    bool do_trace = (getenv("GPUCC_TRACE") != nullptr);

    auto flush_pending_hybrid = [&]() -> bool {
        if (writer_thr.joinable()) {
            auto twj0 = Clock::now();
            writer_thr.join();
            auto twj1 = Clock::now();
            async_wait_ms += std::chrono::duration<double, std::milli>(twj1 - twj0).count();
        }
        if (writer_err) return false;
        if (in_vram_mode && !pending_hybrid_objs.empty()) {
            bool ok = upload_hybrid_ram_objs_to_arena(pending_hybrid_objs, opt.inputs, do_verify_elf, *vram_arena);
            pending_hybrid_objs.clear();
            if (!ok) return false;
        }
        return true;
    };

    for (uint32_t w = 0; w < num_waves; w++) {
        auto tw_s0 = Clock::now();
        uint32_t w_start = w * opt.batch_size;
        uint32_t w_count = (w_start + opt.batch_size <= total_tus) ? opt.batch_size : (total_tus - w_start);
        int slot = (int)(w & 1);

        std::vector<TuDesc> h_tus(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            uint32_t orig_idx = wave_order[w_start + i];
            memset(&h_tus[i], 0, sizeof(TuDesc));
            h_tus[i].tu_id = i;
            h_tus[i].vfs_file_id = vfs_res.all_tu_fids[orig_idx];
        }
        CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
        if (d_tu_pch_id) {
            std::vector<int8_t> h_pch_ids(w_count);
            for (uint32_t i = 0; i < w_count; i++) h_pch_ids[i] = vfs_res.pch_plan.tu_pch_id[wave_order[w_start + i]];
            CUDA_CHECK(cudaMemcpy(d_tu_pch_id, h_pch_ids.data(), w_count, cudaMemcpyHostToDevice));
        }
        auto tw_s1 = Clock::now();

        reset_diag();
        CompileProfile wp{};
        gpu_run_frontend(vfs_res.vfs, d_tus, w_count, ts, wp, d_tu_pch_id, &diag_arena, opt.compile_flags);
        auto tw_s2 = Clock::now();

        std::vector<uint8_t> tu_failed(w_count, 0u);
        uint32_t h_fe_cnt = read_diag_cnt();
        bool wave_has_err = false;
        if (h_fe_cnt > 0u) {
            if (print_gpu_diagnostics(diag_arena, h_fe_cnt, vfs_res.vfs, ts,
                                      (active_pch && active_pch->num_pchs) ? active_pch : nullptr,
                                      opt.compile_flags, w_count, tu_failed)) {
                had_error = true;
                wave_has_err = true;
            }
            uint32_t failed_cnt = 0;
            for (uint32_t i = 0; i < w_count; i++) if (tu_failed[i]) failed_cnt++;
            if (failed_cnt == w_count) {
                continue; // All TUs in this wave failed frontend; skip backend kernels entirely
            }
            if (failed_cnt > 0u) {
                // Neutralize failed TUs so broken tokens/braces never enter backend kernels,
                // while healthy sibling TUs in multi-TU waves still undergo full backend checks.
                std::vector<TuDesc> h_tus_fix(w_count);
                CUDA_CHECK(cudaMemcpy(h_tus_fix.data(), d_tus, sizeof(TuDesc) * w_count, cudaMemcpyDeviceToHost));
                for (uint32_t i = 0; i < w_count; i++) {
                    if (!tu_failed[i]) continue;
                    if (h_tus_fix[i].tok_count > 0u) {
                        h_tus_fix[i].tok_start = h_tus_fix[i].tok_start + h_tus_fix[i].tok_count - 1u;
                        h_tus_fix[i].tok_count = 1u;
                    }
                    h_tus_fix[i].error_code = 1;
                }
                CUDA_CHECK(cudaMemcpy(d_tus, h_tus_fix.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
            }
        }

        if (do_verify_braces && ts.total_tokens > 0) {
            std::vector<TuDesc> h_tus_v(w_count);
            std::vector<uint8_t> h_kind(ts.total_tokens);
            std::vector<uint32_t> h_match(ts.total_tokens);
            CUDA_CHECK(cudaMemcpy(h_tus_v.data(), d_tus, sizeof(TuDesc) * w_count, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_kind.data(), ts.d_kind, ts.total_tokens * sizeof(uint8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_match.data(), ts.d_match, ts.total_tokens * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            bool brace_fail = false;
            for (uint32_t i = 0; i < w_count; i++) {
                if (tu_failed[i]) continue;
                uint32_t unmatched = count_unmatched_braces_tu(
                    h_tus_v[i].tok_start, h_tus_v[i].tok_count, h_kind.data(), h_match.data(), ts.total_tokens);
                if (unmatched > 0) {
                    fprintf(stderr, "[GPUCC_VERIFY_FAIL] frontend brace mismatch in '%s': %u unmatched brace(s)\n",
                            opt.inputs[wave_order[w_start + i]].c_str(), unmatched);
                    brace_fail = true;
                }
            }
            if (brace_fail) {
                if (writer_thr.joinable()) writer_thr.join();
                precreator.join_all();
                pin_mgr.join();
                return finish_and_return(1);
            }
        }

        CompiledObjResult obj_out;
        if (need_disk_outputs && !had_error) {
            if (daemon) {
                obj_out.pinned_buf = pin_mgr.h_pinned[slot];
                obj_out.pinned_cap = pin_mgr.h_pinned_cap;
            } else {
                obj_out.start_bg_pin = [&]() { pin_mgr.launch_bg_reg(); };
                obj_out.ensure_pinned_ready = [&, slot](uint8_t*& pbuf, size_t& pcap) {
                    pin_mgr.join();
                    pbuf = pin_mgr.h_pinned[slot];
                    pcap = pin_mgr.h_pinned[slot] ? pin_mgr.h_pinned_cap : 0;
                };
            }
        }

        std::vector<uint32_t> wave_orig_idx(w_count);
        for (uint32_t i = 0; i < w_count; i++) wave_orig_idx[i] = wave_order[w_start + i];

        reset_diag();
        BackendOpts bopt{};
        bopt.dump_ir    = opt.dump_ir;
        bopt.skip_elf   = skip_elf || had_error;
        bopt.verify_ir  = do_verify_ir;
        bopt.verify_elf = do_verify_elf;
        bopt.diag       = diag_arena;
        if (in_vram_mode && !bopt.skip_elf) {
            bopt.vram_link_arena   = vram_arena;
            bopt.wave_orig_indices = wave_orig_idx.data();
            bopt.input_names       = &opt.inputs;
        }

        gpu_run_backend_arch_d(ts, d_tus, w_count, wp, obj_out, opt.compile_flags,
                               (active_pch && active_pch->num_pchs) ? active_pch : nullptr,
                               d_tu_pch_id, &bopt);
        auto tw_s3 = Clock::now();

        uint32_t h_be_cnt = read_diag_cnt();
        if (h_be_cnt > 0u) {
            if (print_gpu_diagnostics(diag_arena, h_be_cnt, vfs_res.vfs, ts,
                                      (active_pch && active_pch->num_pchs) ? active_pch : nullptr,
                                      opt.compile_flags, w_count, tu_failed)) {
                had_error = true;
                wave_has_err = true;
            }
        }
        if (bopt.has_errors) {
            had_error = true;
            wave_has_err = true;
        }

        if (bopt.verify_failed) {
            if (writer_thr.joinable()) writer_thr.join();
            precreator.join_all();
            pin_mgr.join();
            return finish_and_return(1);
        }

        if (skip_elf || wave_has_err || had_error) {
            tot.gpu_preprocess_ms      += wp.gpu_preprocess_ms;
            tot.gpu_lex_dfa_ms         += wp.gpu_lex_dfa_ms;
            tot.gpu_lex_tok_ms         += wp.gpu_lex_tok_ms;
            tot.gpu_struct_idx_ms      += wp.gpu_struct_idx_ms;
            tot.gpu_decl_pass_ms       += wp.gpu_decl_pass_ms;
            tot.gpu_func_sort_ms       += wp.gpu_func_sort_ms;
            tot.gpu_func_parse_ir_ms   += wp.gpu_func_parse_ir_ms;
            tot.gpu_ir_opt_regalloc_ms += wp.gpu_ir_opt_regalloc_ms;
            tot.gpu_x86_lower_ms       += wp.gpu_x86_lower_ms;
            tot.total_funcs            += wp.total_funcs;
            tot.total_tokens           += wp.total_tokens;
            tot.total_pp_bytes         += wp.total_pp_bytes;
            continue;
        }

        double this_join_ms = 0.0;
        if (writer_thr.joinable()) {
            auto twj0 = Clock::now();
            writer_thr.join();
            auto twj1 = Clock::now();
            this_join_ms = std::chrono::duration<double, std::milli>(twj1 - twj0).count();
            async_wait_ms += this_join_ms;
        }
        if (do_trace) {
            double h2d_ms = std::chrono::duration<double, std::milli>(tw_s1 - tw_s0).count();
            double fe_w   = std::chrono::duration<double, std::milli>(tw_s2 - tw_s1).count();
            double fe_g   = wp.gpu_preprocess_ms + wp.gpu_lex_dfa_ms + wp.gpu_lex_tok_ms + wp.gpu_struct_idx_ms;
            double be_w   = std::chrono::duration<double, std::milli>(tw_s3 - tw_s2).count();
            double be_g   = wp.gpu_decl_pass_ms + wp.gpu_func_sort_ms + wp.gpu_func_parse_ir_ms +
                            wp.gpu_ir_opt_regalloc_ms + wp.gpu_x86_lower_ms + wp.gpu_elf_build_ms + wp.d2h_ms;
            fprintf(stderr, "[TRACE-WAVE %u] tus=%u h2d=%.2fms | FE_wall=%.2f FE_gpu=%.2f (gap=%.2fms) | BE_wall=%.2f BE_gpu+d2h=%.2f (gap=%.2fms) | join=%.2fms\n",
                    w, w_count, h2d_ms, fe_w, fe_g, fe_w - fe_g, be_w, be_g, be_w - be_g, this_join_ms);
            fflush(stderr);
        }

        auto tw0 = Clock::now();
        if (in_vram_mode) {
            // Upload previous wave's finalized hybrid objects into VramLinkArena (1 packed H2D!)
            if (!pending_hybrid_objs.empty()) {
                if (!upload_hybrid_ram_objs_to_arena(pending_hybrid_objs, opt.inputs, do_verify_elf, *vram_arena)) {
                    return finish_and_return(1);
                }
                pending_hybrid_objs.clear();
            }
            if (writer_err) {
                return finish_and_return(1);
            }
            // Verify pure-GPU TUs in this wave ONLY when --verify-elf is explicitly requested
            if (do_verify_elf) {
                CUDA_CHECK(cudaStreamSynchronize(0));
                for (uint32_t i = 0; i < w_count; i++) {
                    uint32_t orig_idx = wave_orig_idx[i];
                    if (orig_idx < vram_arena->compiled_tu_objs.size() &&
                        vram_arena->compiled_tu_objs[orig_idx].origin == 0u &&
                        vram_arena->compiled_tu_objs[orig_idx].size > 0u) {
                        if (!verify_vram_obj_elf(vram_arena->compiled_tu_objs[orig_idx])) {
                            return finish_and_return(1);
                        }
                    }
                }
            }
            // If this wave has hybrid Mini-GAS or Full-GAS TUs, finalize ONLY those in RAM (0 disk writes!)
            if (obj_out.async_finalize_hybrid_to_ram) {
                auto fn = std::move(obj_out.async_finalize_hybrid_to_ram);
                if (num_waves > 1) {
                    writer_thr = std::thread([fn = std::move(fn), &pending_hybrid_objs, &writer_err]() {
                        if (!fn(pending_hybrid_objs)) writer_err = true;
                    });
                } else {
                    if (!fn(pending_hybrid_objs)) {
                        return finish_and_return(1);
                    }
                    if (!upload_hybrid_ram_objs_to_arena(pending_hybrid_objs, opt.inputs, do_verify_elf, *vram_arena)) {
                        return finish_and_return(1);
                    }
                    pending_hybrid_objs.clear();
                }
            }
        } else {
        bool wave_precreated = precreator.wait_wave(w);
        OutputSink sink;
        sink.dir_fd = (!opt.batch_out_files.empty() || (total_tus == 1 && !opt.out_file.empty())) ? -1 : out_dir_fd;
        sink.archive_path = opt.emit_archive;
        sink.paths.resize(w_count);
        sink.rel_names.resize(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            sink.paths[i] = all_out_paths[w_start + i];
            sink.rel_names[i] = all_rel_names[w_start + i];
        }
        bool append_ar = (w > 0);

        if (obj_out.async_finalize_and_write) {
            auto raw_fn = std::move(obj_out.async_finalize_and_write);
            auto fn = [raw_fn = std::move(raw_fn), do_verify_elf](const OutputSink& s, bool app_ar) -> bool {
                if (!raw_fn(s, app_ar)) return false;
                if (do_verify_elf && !verify_sink_elfs(s)) return false;
                return true;
            };
            if (num_waves > 1) {
                writer_thr = std::thread([fn = std::move(fn), sink = std::move(sink), append_ar, &writer_err]() {
                    if (!fn(sink, append_ar)) writer_err = true;
                });
            } else {
                if (!fn(sink, append_ar)) {
                    precreator.join_all();
                    pin_mgr.join();
                    return finish_and_return(1);
                }
            }
        } else {
            WriteJob job;
            bool used_pinned = (obj_out.pinned_buf && obj_out.total_bytes > 0 &&
                                obj_out.total_bytes <= obj_out.pinned_cap && obj_out.elf_buf.empty());
            if (used_pinned) {
                job.base_ptr = obj_out.pinned_buf;
            } else {
                job.fallback_buf = std::move(obj_out.elf_buf);
                job.base_ptr = job.fallback_buf.data();
            }
            job.tu_off  = std::move(obj_out.tu_off);
            job.tu_size = std::move(obj_out.tu_size);
            job.sink    = std::move(sink);
            job.append_archive = append_ar;
            job.precreated = wave_precreated;

            if (do_verify_elf) {
                bool elf_fail = false;
                for (uint32_t i = 0; i < w_count; i++) {
                    std::string err;
                    if (!verify_elf64_obj(job.base_ptr + job.tu_off[i], job.tu_size[i], err)) {
                        fprintf(stderr, "[GPUCC_VERIFY_FAIL] ELF verification failed for '%s': %s\n",
                                job.sink.paths[i].c_str(), err.c_str());
                        elf_fail = true;
                    }
                }
                if (elf_fail) {
                    precreator.join_all();
                    pin_mgr.join();
                    return finish_and_return(1);
                }
            }

            if (num_waves > 1) {
                writer_thr = std::thread([j = std::move(job), &writer_err]() {
                    write_all_parallel(j, writer_err);
                });
            } else {
                bool e1 = false;
                write_all_parallel(job, e1);
                if (e1) {
                    precreator.join_all();
                    pin_mgr.join();
                    return finish_and_return(1);
                }
            }
        }
        }
        auto tw1 = Clock::now();
        wp.host_write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        tot.gpu_preprocess_ms      += wp.gpu_preprocess_ms;
        tot.gpu_lex_dfa_ms         += wp.gpu_lex_dfa_ms;
        tot.gpu_lex_tok_ms         += wp.gpu_lex_tok_ms;
        tot.gpu_struct_idx_ms      += wp.gpu_struct_idx_ms;
        tot.gpu_decl_pass_ms       += wp.gpu_decl_pass_ms;
        tot.gpu_func_sort_ms       += wp.gpu_func_sort_ms;
        tot.gpu_func_parse_ir_ms   += wp.gpu_func_parse_ir_ms;
        tot.gpu_ir_opt_regalloc_ms += wp.gpu_ir_opt_regalloc_ms;
        tot.gpu_x86_lower_ms       += wp.gpu_x86_lower_ms;
        tot.gpu_elf_build_ms       += wp.gpu_elf_build_ms;
        tot.d2h_ms                 += wp.d2h_ms;
        tot.host_write_ms          += wp.host_write_ms;
        tot.total_funcs            += wp.total_funcs;
        tot.total_tokens           += wp.total_tokens;
        tot.total_pp_bytes         += wp.total_pp_bytes;
        tot.total_code_bytes       += wp.total_code_bytes;
    }

    if (!flush_pending_hybrid()) {
        precreator.join_all();
        pin_mgr.join();
        return finish_and_return(1);
    }
    precreator.join_all();
    tot.host_write_ms += async_wait_ms;
    if (writer_err || had_error) {
        pin_mgr.join();
        return finish_and_return(1);
    }
    if (in_vram_mode) {
        CUDA_CHECK(cudaStreamSynchronize(0));
    }
    if (!vfs_res.vfs_tier1_hit && active_pch && active_pch->num_pchs > 0 &&
        vfs_res.have_tracking && vfs_res.vfs.num_files >= 64u) {
        pp_save_persistent_hdr_caches(
            vfs_res.vfs, active_pch->num_pchs, opt.compile_flags,
            vfs_res.vfs_stat_hash, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
    }

    auto wall_t1 = Clock::now();
    tot.total_wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

    uint32_t npchs = active_pch ? active_pch->num_pchs : 0u;
    if (summary_out) {
        summary_out->prof         = tot;
        summary_out->num_waves    = num_waves;
        summary_out->pch_build_ms = pch_build_ms;
        summary_out->npchs        = npchs;
    } else if (opt.profile) {
        print_compile_profile(tot, num_waves, pch_build_ms, npchs, daemon != nullptr);
    }

    return finish_and_return(0);
}

} // namespace

int run_compile(const CliOpts& opt, DaemonState* daemon) {
    return run_compile_impl(opt, daemon, nullptr, nullptr);
}

int run_compile_and_link(const CliOpts& opt, DaemonState* daemon) {
    bool syntax_only = (opt.compile_flags & CF_SYNTAX_ONLY) != 0;
    bool skip_link_for_dump = opt.dump_pp || opt.dump_tokens || syntax_only ||
                              (opt.dump_ir && !opt.compile_only && opt.out_file.empty() &&
                               opt.out_dir.empty() && opt.emit_archive.empty());

    // Standalone Link-Only Invocation (0 .c inputs, only .o/.a/.so/-l inputs!)
    if (opt.inputs.empty()) {
        if (opt.compile_only || skip_link_for_dump) {
            fprintf(stderr, "gpucc: error: no C input files specified for compile-only/dump mode\n");
            return 1;
        }
        VramLinkArena local_arena;
        VramLinkArena& arena = daemon ? daemon->link_arena : local_arena;
        arena.reset(0);
        arena.skip_hybrid_h2d = false;

        LinkProfile link_prof{};
        LinkInvocationSpec spec;
        const bool resolve_vram = (GPUCC_HAS_GPU_LINKER != 0) && should_use_gpu_linker(opt);
        if (resolve_vram && !daemon) {
            cudaFree(0);
        }
        int rc = 1;
        if (build_link_invocation_spec(opt, arena, daemon ? &daemon->link_cache : nullptr,
                                       resolve_vram, spec, link_prof)) {
            rc = run_gpu_or_fallback_link(spec, link_prof);
        }
        if (opt.profile) {
            printf("[gpucc profile] LinkOnly Mode=%s Inputs=%zu | CacheLoad=%.2fms (hits=%llu, misses=%llu) | Link=%.2fms | Total=%.2fms\n",
                   link_prof.used_gpu_linker ? "GPU" : "HostFallback",
                   spec.resolved_inputs.size(),
                   link_prof.cache_load_ms,
                   (unsigned long long)link_prof.cache_hits,
                   (unsigned long long)link_prof.cache_misses,
                   link_prof.gpu_link_ms,
                   link_prof.total_link_ms);
        }
        fflush(stdout);
        fflush(stderr);
        if (!daemon && !getenv("GPUCC_CLEAN_EXIT")) _exit(rc);
        return rc;
    }

    bool auto_link = !skip_link_for_dump && !opt.compile_only && opt.out_dir.empty() &&
                     opt.emit_archive.empty() && (opt.is_relocatable || !has_suffix(opt.out_file, ".o"));
    if (!auto_link) {
        return run_compile(opt, daemon);
    }

    // Zero-D2H In-VRAM Compile->Link Pipeline (default when --gpu-ld is active and not -shared / -m elf_i386)
    if (should_use_gpu_linker(opt)) {
        auto wall_t0 = Clock::now();
        VramLinkArena local_arena;
        if (!daemon) {
            local_arena.default_slab_bytes = (opt.inputs.size() <= 8) ? (4ULL << 20) : (64ULL << 20);
        }
        VramLinkArena& arena = daemon ? daemon->link_arena : local_arena;
        if (daemon && opt.inputs.size() >= 650) {
            // Free any prior wide-wave device link slab before single-wave Decl/ParseIR so full 24 GB VRAM is available
            arena.release_device_slabs();
        }
        arena.skip_hybrid_h2d = (GPUCC_HAS_GPU_LINKER != 0) &&
                                (!opt.linker_script.empty() || opt.gpu_kallsyms ||
                                 opt.gpu_sorttable || !opt.emit_bzimage.empty());

        CompileRunSummary csum{};
        int rc = run_compile_impl(opt, daemon, &arena, &csum);
        LinkProfile link_prof{};
        if (rc == 0) {
            LinkInvocationSpec spec;
            const bool resolve_vram = (GPUCC_HAS_GPU_LINKER != 0);
            if (!build_link_invocation_spec(opt, arena, daemon ? &daemon->link_cache : nullptr,
                                            resolve_vram, spec, link_prof)) {
                rc = 1;
            } else {
                rc = run_gpu_or_fallback_link(spec, link_prof);
            }
        }
        if (rc == 0 && opt.profile) {
            csum.prof.total_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_t0).count();
            print_compile_profile(csum.prof, csum.num_waves, csum.pch_build_ms, csum.npchs, daemon != nullptr, &link_prof);
        }
        fflush(stdout);
        fflush(stderr);
        if (!daemon && !getenv("GPUCC_CLEAN_EXIT")) _exit(rc);
        return rc;
    }

    // Explicit --host-ld / -shared / -m elf_i386 fallback using fast /dev/shm (or /tmp) staging
    static std::atomic<uint64_t> link_seq{0};
    struct stat st{};
    std::string base_tmp = (::stat("/dev/shm", &st) == 0 && S_ISDIR(st.st_mode) && ::access("/dev/shm", W_OK | X_OK) == 0)
                               ? "/dev/shm/gpucc_link_"
                               : "/tmp/gpucc_link_";
    std::string tmp_dir = base_tmp + std::to_string(::getpid()) + "_" +
                          std::to_string(link_seq.fetch_add(1, std::memory_order_relaxed));
    CliOpts comp_opt = opt;
    comp_opt.compile_only = true;
    comp_opt.out_file.clear();
    comp_opt.out_dir = tmp_dir;

    bool had_clean_exit = (getenv("GPUCC_CLEAN_EXIT") != nullptr);
    if (!daemon && !had_clean_exit) setenv("GPUCC_CLEAN_EXIT", "1", 1);
    int rc = run_compile(comp_opt, daemon);
    if (!daemon && !had_clean_exit) unsetenv("GPUCC_CLEAN_EXIT");

    if (rc == 0) {
        std::unordered_map<std::string, int> stem_counts;
        for (const auto& p : comp_opt.inputs) stem_counts[fast_stem(p)]++;
        std::vector<std::string> objs;
        objs.reserve(comp_opt.inputs.size());
        for (uint32_t i = 0; i < (uint32_t)comp_opt.inputs.size(); i++) {
            std::string full, rel;
            make_obj_names(comp_opt.inputs[i], tmp_dir, i, stem_counts[fast_stem(comp_opt.inputs[i])] > 1, full, rel);
            objs.push_back(std::move(full));
        }

        std::string exe_out = opt.out_file.empty() ? "a.out" : opt.out_file;
        rc = run_host_linker(objs, opt.link_inputs, exe_out, opt.link_flags);
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    fflush(stdout);
    fflush(stderr);
    if (!daemon && !had_clean_exit) _exit(rc);
    return rc;
}
