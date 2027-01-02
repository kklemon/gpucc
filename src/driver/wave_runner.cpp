#include "driver/wave_runner.hpp"
#include "backend/dwarf/dwarf_builder.hpp"
#include "driver/experiments_i.hpp"
#include "driver/startup_trace.hpp"
#include "core/compiler_api.hpp"
#include "core/dbg_ir.hpp"
#include "core/dev_utils.cuh"
#include "core/experiments.hpp"
#include "daemon/compile_manifest.hpp"
#include "daemon/daemon_state.hpp"
#include "driver/linker.hpp"
#include "driver/output_writer.hpp"
#include "driver/tu_elf_cache.hpp"
#include "frontend/lexer.hpp"
#include "frontend/preprocess/preprocess.hpp"
#include "frontend/struct_index.hpp"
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
#include <poll.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

extern size_t gpu_arch_d_reusable_vram_bytes();
extern size_t gpu_arch_d_prepaid_stack_vram_bytes();

namespace {

using Clock = std::chrono::high_resolution_clock;

struct VfsSetupResult {
    GpuVfs vfs{};
    MultiPchPlan pch_plan;
    std::vector<int32_t> all_tu_fids;
    std::vector<uint64_t> tu_tail_weights;
    std::vector<PchClosureSig> pch_closure_sigs;
    std::vector<TuDepInfo> tu_deps;
    VfsValidationReport vfs_report;
    bool vfs_tier1_hit = false;
    bool have_tracking = false;
    uint64_t vfs_stat_hash = 0;
    uint64_t vfs_generation = 0;
    uint64_t cur_pch_sig_lo = 0;
    uint64_t cur_pch_sig_hi = 0;
    double host_vfs_ms = 0.0;
    const std::vector<VfsTrackedFile>* tracked_files_ptr = nullptr;
    const std::vector<VfsTrackedDir>*  tracked_dirs_ptr  = nullptr;
    std::vector<VfsTrackedFile>        owned_tracked_files;
    std::vector<VfsTrackedDir>         owned_tracked_dirs;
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
        mix(f.content_hash);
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
    bool high_vram = (daemon && daemon->cuda_ready) ? (gpu_dev_info().vram_bytes >= (20ULL << 30)) : true;
    size_t n_in = opt.inputs.size();
    uint32_t max_pchs = 4u;
    if (n_in >= 1000)     max_pchs = high_vram ? 56u : 16u;
    else if (n_in >= 400) max_pchs = high_vram ? 36u : 12u;
    else if (n_in >= 128) max_pchs = 8u;
    if (const char* env_pchs = getenv("GPUCC_MAX_PCHS")) {
        int v = atoi(env_pchs);
        if (v >= 0 && v <= 96) max_pchs = (uint32_t)v;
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
    for (const auto& s : opt.iquote_dirs) { env_key.append("Q:"); env_key.append(s); env_key.push_back('\0'); }
    for (const auto& s : opt.isystem_dirs) { env_key.append("S:"); env_key.append(s); env_key.push_back('\0'); }
    for (const auto& s : opt.idirafter_dirs) { env_key.append("A:"); env_key.append(s); env_key.push_back('\0'); }
    if (!opt.macro_ops.empty()) {
        for (const auto& op : opt.macro_ops) {
            env_key.append(op.is_undef ? "U:" : "D:");
            env_key.append(op.spec);
            env_key.push_back('\0');
        }
    } else {
        for (const auto& s : opt.defines) { env_key.append("D:"); env_key.append(s); env_key.push_back('\0'); }
    }
    for (const auto& s : opt.force_includes) { env_key.append("F:"); env_key.append(s); env_key.push_back('\0'); }

    req_key.reserve(env_key.size() + opt.inputs.size() * 64 + 64);
    req_key.append(env_key);
    req_key.push_back(enable_pch ? 'P' : 'N');
    req_key.push_back(gpucc::experiments::env_flag_enabled("GPUCC_NO_COMP_PCH") ? 'S' : 'C');
    req_key.append(std::to_string(max_pchs)); req_key.push_back('\0');
    for (const auto& s : opt.inputs) { req_key.append(s); req_key.push_back('\0'); }
}

bool setup_vfs_and_snapshot(
    const CliOpts& opt,
    DaemonState* daemon,
    bool enable_pch,
    uint32_t max_pchs,
    bool detailed_validation,
    std::thread& cuda_init_thr,
    Clock::time_point& wall_t0,
    VfsSetupResult& res,
    const VfsValidationReport* prevalidated_change_report = nullptr)
{
    auto t0 = Clock::now();
    std::string env_key, req_key;
    build_daemon_keys(opt, enable_pch, max_pchs, env_key, req_key);
    const uint64_t req_key_hash = fnv1a_hash(req_key.data(), (uint32_t)req_key.size());
    if (daemon) {
        if (daemon->cuda_ready) {
            daemon->release_big_gpu_pools_if_low_vram(opt.inputs.size(), req_key_hash);
        } else {
            daemon->last_req_key_hash = req_key_hash;
            if (opt.inputs.size() >= 256) daemon->last_big_tus = opt.inputs.size();
        }
    }

    // Tier-1: Daemon 4-Slot LRU VRAM VFS+Pass0 Snapshot (1-us inotify + parallel fstatat fallback)
    DaemonVfsSnapshot* target_slot = nullptr;
    if (daemon) {
        DaemonVfsSnapshot* hit_slot = daemon->find_vfs_slot(req_key_hash, req_key);
        if (hit_slot) {
            bool disk_ok = detailed_validation
                               ? hit_slot->validate_disk_detailed(res.vfs_report)
                               : hit_slot->validate_disk_unchanged();
            if (disk_ok) {
                hit_slot->last_used = ++daemon->lru_clock;
                if (daemon->active_pp_vfs_data != hit_slot->cached_vfs.d_data) {
                    daemon->clear_active_pp();
                }
                res.vfs_tier1_hit    = true;
                res.have_tracking    = true;
                res.vfs_stat_hash    = hit_slot->vfs_stat_hash;
                res.vfs_generation   = hit_slot->vfs_generation;
                res.vfs              = hit_slot->cached_vfs;
                res.all_tu_fids      = hit_slot->cached_tu_fids;
                res.tu_tail_weights  = hit_slot->cached_tu_weights;
                res.tu_deps          = hit_slot->cached_tu_deps;
                res.pch_plan         = hit_slot->cached_pch_plan;
                res.pch_closure_sigs = hit_slot->pch_closure_sigs;
                res.cur_pch_sig_lo   = hit_slot->pch_sig_lo;
                res.cur_pch_sig_hi   = hit_slot->pch_sig_hi;
                res.tracked_files_ptr = &hit_slot->tracked_files;
                res.tracked_dirs_ptr  = &hit_slot->tracked_dirs;
                if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-VFS] Daemon Tier-1 VRAM VFS+Pass0 cache HIT (%zu files, %zu dirs validated)\n",
                            hit_slot->tracked_files.size(), hit_slot->tracked_dirs.size());
                    fflush(stderr);
                }
                auto t1 = Clock::now();
                res.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                return true;
            }
            // Evict inotify-touched paths from host RAM file cache so sub-ms same-size edits re-read disk!
            if (detailed_validation && !res.vfs_report.inotify_touched_paths.empty()) {
                for (const auto& tp : res.vfs_report.inotify_touched_paths) {
                    daemon->vfs_cache.erase_file(tp);
                }
            }
            // Disk changed: reuse this slot's slab after invalidating
            hit_slot->invalidate(false);
            target_slot = hit_slot;
        } else if (detailed_validation && prevalidated_change_report) {
            // Preserve exact change-set captured during Level-1 replay pre-check so manifest
            // partial dirty-set detection stays intact even when replay+manifest are combined!
            res.vfs_report = *prevalidated_change_report;
        }
    }

    // Tier-2: Persistent Content-Addressed VFS Snapshot Cache (/dev/shm L1 + /var/tmp L2)
    gpucc::cache::PersistentVfsHandle pvf_handle;
    auto t_pvf0 = Clock::now();
    bool pvf_hit = gpucc::cache::try_open_and_validate_persistent_vfs(req_key, pvf_handle);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("vfs.try_open_validate",
            std::chrono::duration<double, std::milli>(Clock::now() - t_pvf0).count(),
            "hit=%d", pvf_hit ? 1 : 0);
    }
    if (pvf_hit) {
        if (cuda_init_thr.joinable()) {
            auto tj0 = Clock::now();
            cuda_init_thr.join();
            cudaSetDevice(0);
            if (gpucc::strace::enabled()) {
                gpucc::strace::log("cuda_init_thr.join_wait",
                    std::chrono::duration<double, std::milli>(Clock::now() - tj0).count());
            }
            wall_t0 = Clock::now();
            t0 = wall_t0;
        }
        if (daemon) {
            daemon->ensure_cuda_ready();
            if (!target_slot) target_slot = daemon->pick_vfs_victim();
            target_slot->invalidate(false);
            gpu_frontend_invalidate_pp_cache();
            daemon->clear_active_pp();
        }
        auto tu0 = Clock::now();
        bool up_ok = gpucc::cache::upload_persistent_vfs(pvf_handle, res.vfs, target_slot ? &target_slot->slab : nullptr);
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("vfs.upload_persistent",
                std::chrono::duration<double, std::milli>(Clock::now() - tu0).count(),
                "ok=%d mb=%.2f", up_ok ? 1 : 0, pvf_handle.upload_total_bytes / 1048576.0);
        }
        if (up_ok) {
            res.all_tu_fids      = std::move(pvf_handle.all_tu_fids);
            res.tu_tail_weights  = std::move(pvf_handle.tu_tail_weights);
            res.tu_deps          = std::move(pvf_handle.tu_deps);
            res.pch_plan         = std::move(pvf_handle.pch_plan);
            res.pch_closure_sigs = std::move(pvf_handle.pch_closure_sigs);
            res.cur_pch_sig_lo   = pvf_handle.pch_sig_lo;
            res.cur_pch_sig_hi   = pvf_handle.pch_sig_hi;
            res.have_tracking    = true;
            res.vfs_stat_hash    = compute_vfs_stat_hash(pvf_handle.tracked_files, pvf_handle.tracked_dirs);
            if (daemon && target_slot) {
                target_slot->req_key_hash      = req_key_hash;
                target_slot->vfs_stat_hash     = res.vfs_stat_hash;
                target_slot->vfs_generation    = ++daemon->vfs_gen_clock;
                res.vfs_generation             = target_slot->vfs_generation;
                target_slot->req_key           = req_key;
                target_slot->tracked_files     = std::move(pvf_handle.tracked_files);
                target_slot->tracked_dirs      = std::move(pvf_handle.tracked_dirs);
                target_slot->dir_file_order    = std::move(pvf_handle.dir_file_order);
                target_slot->val_units         = std::move(pvf_handle.val_units);
                target_slot->arm_inotify();
                target_slot->cached_vfs        = res.vfs;
                target_slot->cached_tu_fids    = res.all_tu_fids;
                target_slot->cached_tu_weights = res.tu_tail_weights;
                target_slot->cached_tu_deps    = res.tu_deps;
                target_slot->cached_pch_plan   = res.pch_plan;
                target_slot->pch_closure_sigs  = res.pch_closure_sigs;
                target_slot->pch_sig_lo        = res.cur_pch_sig_lo;
                target_slot->pch_sig_hi        = res.cur_pch_sig_hi;
                target_slot->last_used         = ++daemon->lru_clock;
                target_slot->valid             = true;
                daemon->bump_vfs_slot_gen(target_slot);
                gpu_frontend_invalidate_pp_cache();
                daemon->clear_active_pp();
                res.tracked_files_ptr = &target_slot->tracked_files;
                res.tracked_dirs_ptr  = &target_slot->tracked_dirs;
            } else {
                res.owned_tracked_files = std::move(pvf_handle.tracked_files);
                res.owned_tracked_dirs  = std::move(pvf_handle.tracked_dirs);
                res.tracked_files_ptr   = &res.owned_tracked_files;
                res.tracked_dirs_ptr    = &res.owned_tracked_dirs;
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
    auto t_cold_vfs0 = Clock::now();
    HostVfsBuilder vfs_b;
    std::vector<std::pair<bool, std::string>> vfs_macro_ops;
    if (!opt.macro_ops.empty()) {
        vfs_macro_ops.reserve(opt.macro_ops.size());
        for (const auto& op : opt.macro_ops) vfs_macro_ops.emplace_back(op.is_undef, op.spec);
    }
    res.all_tu_fids = vfs_b.build_host(
        opt.inputs, opt.inc_dirs, opt.builtin_inc, opt.defines,
        opt.force_includes, opt.nostdinc, opt.compile_flags, opt.is_c11,
        enable_pch ? &res.pch_plan : nullptr, max_pchs,
        daemon ? &daemon->vfs_cache : nullptr,
        opt.iquote_dirs, opt.isystem_dirs, opt.idirafter_dirs, vfs_macro_ops);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("vfs.cold_build_host",
            std::chrono::duration<double, std::milli>(Clock::now() - t_cold_vfs0).count(),
            "files=%zu mb=%.2f", vfs_b.files.size(), vfs_b.upload_total_bytes / 1048576.0);
    }
    if (res.all_tu_fids.empty() && !opt.inputs.empty()) {
        return false;
    }
    if (res.all_tu_fids.size() > opt.batch_size) {
        vfs_b.compute_tu_tail_weights(res.all_tu_fids, res.tu_tail_weights);
    }

    // Collect file/dir tracking + content-addressed per-PCH-closure signatures + per-TU dependency hashes
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;
    res.have_tracking = vfs_b.collect_tracking_and_pch_sig(
        env_key, res.pch_plan, tracked_files, tracked_dirs, res.cur_pch_sig_lo, res.cur_pch_sig_hi,
        &res.pch_closure_sigs, &res.all_tu_fids, &res.tu_deps);
    if (res.have_tracking) {
        res.vfs_stat_hash = compute_vfs_stat_hash(tracked_files, tracked_dirs);
    }

    // Join background CUDA init thread right before H2D upload
    if (cuda_init_thr.joinable()) {
        auto tj0 = Clock::now();
        cuda_init_thr.join();
        cudaSetDevice(0);
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("cuda_init_thr.join_wait_cold",
                std::chrono::duration<double, std::milli>(Clock::now() - tj0).count());
        }
        wall_t0 = Clock::now();
        t0 = wall_t0;
    }

    if (daemon) {
        daemon->ensure_cuda_ready();
        if (!target_slot) target_slot = daemon->pick_vfs_victim();
        target_slot->invalidate(false);
        gpu_frontend_invalidate_pp_cache();
        daemon->clear_active_pp();
    }
    auto t_up_c = Clock::now();
    vfs_b.upload_to_gpu(res.vfs, target_slot ? &target_slot->slab : nullptr);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("vfs.cold_upload_to_gpu",
            std::chrono::duration<double, std::milli>(Clock::now() - t_up_c).count());
    }

    if (res.have_tracking) {
        auto t_sv = Clock::now();
        // Persist VFS snapshot to /dev/shm (+ /var/tmp) for future cold processes / fresh daemons
        gpucc::cache::save_persistent_vfs(
            req_key, vfs_b, tracked_files, tracked_dirs,
            res.all_tu_fids, res.tu_tail_weights, res.pch_plan,
            res.cur_pch_sig_lo, res.cur_pch_sig_hi,
            &res.pch_closure_sigs, &res.tu_deps);
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("vfs.save_persistent",
                std::chrono::duration<double, std::milli>(Clock::now() - t_sv).count());
        }
    }

    if (daemon && target_slot && res.have_tracking) {
        target_slot->req_key_hash      = req_key_hash;
        target_slot->vfs_stat_hash     = res.vfs_stat_hash;
        target_slot->vfs_generation    = ++daemon->vfs_gen_clock;
        res.vfs_generation             = target_slot->vfs_generation;
        target_slot->req_key           = req_key;
        target_slot->tracked_files     = std::move(tracked_files);
        target_slot->tracked_dirs      = std::move(tracked_dirs);
        target_slot->build_validation_plan();
        target_slot->cached_vfs        = res.vfs;
        target_slot->cached_tu_fids    = res.all_tu_fids;
        target_slot->cached_tu_weights = res.tu_tail_weights;
        target_slot->cached_tu_deps    = res.tu_deps;
        target_slot->cached_pch_plan   = res.pch_plan;
        target_slot->pch_closure_sigs  = res.pch_closure_sigs;
        target_slot->pch_sig_lo        = res.cur_pch_sig_lo;
        target_slot->pch_sig_hi        = res.cur_pch_sig_hi;
        target_slot->last_used         = ++daemon->lru_clock;
        target_slot->valid             = true;
        daemon->bump_vfs_slot_gen(target_slot);
        res.tracked_files_ptr          = &target_slot->tracked_files;
        res.tracked_dirs_ptr           = &target_slot->tracked_dirs;
    } else if (res.have_tracking) {
        res.owned_tracked_files        = std::move(tracked_files);
        res.owned_tracked_dirs         = std::move(tracked_dirs);
        res.tracked_files_ptr          = &res.owned_tracked_files;
        res.tracked_dirs_ptr           = &res.owned_tracked_dirs;
    }

    auto t1 = Clock::now();
    res.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

struct AsyncPchDmaState {
    gpucc::cache::PersistentPchLoadJob job;
    std::thread                        thr;
    DaemonPchSlot*                     slot       = nullptr;
    GpuPchContext*                     target_ctx = nullptr;
    Clock::time_point                  tp0{};
    uint32_t                           K          = 0;
    bool                               active     = false;
    bool                               ok         = false;
};

const GpuPchContext* setup_multi_pch(
    const CliOpts& opt,
    DaemonState* daemon,
    bool enable_pch,
    const VfsSetupResult& vfs_res,
    GpuPchContext& local_pch_ctx,
    double& pch_build_ms,
    bool pp_already_loaded = false,
    AsyncPchDmaState* async_dma = nullptr,
    std::thread* bg_pch_save_thr = nullptr)
{
    if (!pp_already_loaded) pch_build_ms = 0.0;
    if (!enable_pch || vfs_res.pch_plan.synth_fids.empty()) return nullptr;
    const uint32_t K = (uint32_t)vfs_res.pch_plan.synth_fids.size();

    // Tier-1 / Tier-2: Daemon 4-Slot LRU VRAM Multi-PCH Cache
    if (daemon && (vfs_res.vfs_tier1_hit || vfs_res.have_tracking)) {
        DaemonPchSlot* hit = daemon->find_pch_slot(K, opt.compile_flags, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
        if (hit) {
            hit->last_used = ++daemon->lru_clock;
            if (pp_already_loaded ||
                (vfs_res.vfs_tier1_hit &&
                 daemon->active_pp_pch_matches(vfs_res.vfs.d_data, K, opt.compile_flags,
                                               vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi))) {
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-1 VRAM PCH cache HIT (%u PCHs, 0.00ms!)\n",
                            hit->ctx.num_pchs);
                    fflush(stderr);
                }
                return &hit->ctx;
            }
            double pp_ms = 0.0;
            if (!pp_try_load_persistent_pass0_and_pchs(
                    vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                    vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi, pp_ms)) {
                gpu_pp_refresh_pch_states(vfs_res.vfs, vfs_res.pch_plan.synth_fids, pp_ms);
                pp_save_persistent_pass0_and_pchs(
                    vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                    vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
            }
            pch_build_ms += pp_ms;
            daemon->set_active_pp_pch(vfs_res.vfs.d_data, K, opt.compile_flags,
                                      vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
            if (getenv("GPUCC_TRACE")) {
                fprintf(stderr, "[TRACE-PCH] Daemon Tier-2 VRAM PCH cache HIT (%u PCHs, refresh=%.2fms!)\n",
                        hit->ctx.num_pchs, pp_ms);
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
        gpucc::cache::PersistentPchLoadJob local_job;
        gpucc::cache::PersistentPchLoadJob& load_job = async_dma ? async_dma->job : local_job;
        auto t_prep0 = Clock::now();
        bool prep_ok = gpucc::cache::prepare_persistent_pch_load(
                opt.compile_flags, K, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi,
                target_ctx, load_job);
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("pch.prepare_persistent_load",
                std::chrono::duration<double, std::milli>(Clock::now() - t_prep0).count(),
                "hit=%d K=%u", prep_ok ? 1 : 0, K);
        }
        if (prep_ok) {
            double pp0_ms = 0.0;
            auto t_pp0 = Clock::now();
            bool pp0_hit = pp_already_loaded || pp_try_load_persistent_pass0_and_pchs(
                vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi, pp0_ms);
            if (gpucc::strace::enabled()) {
                gpucc::strace::log("pch.load_pp0_and_pphc",
                    std::chrono::duration<double, std::milli>(Clock::now() - t_pp0).count(),
                    "hit=%d", pp0_hit ? 1 : 0);
            }
            if (pp0_hit && async_dma != nullptr) {
                // Startup overlap: stream 1GB Multi-PCH WC-DMA on non-blocking copy streams
                // concurrently with Wave 0 PP + Lex + StructIdx on stream 0!
                async_dma->slot       = slot;
                async_dma->target_ctx = &target_ctx;
                async_dma->tp0        = tp0;
                async_dma->K          = K;
                async_dma->active     = true;
                async_dma->ok         = false;
                async_dma->thr = std::thread([async_dma]() {
                    cudaSetDevice(0);
                    auto td0 = Clock::now();
                    async_dma->ok = gpucc::cache::execute_persistent_pch_dma(async_dma->job);
                    if (gpucc::strace::enabled()) {
                        gpucc::strace::log("pch.async_dma_done",
                            std::chrono::duration<double, std::milli>(Clock::now() - td0).count(),
                            "ok=%d mb=%.2f", async_dma->ok ? 1 : 0, async_dma->job.total_file_size / 1048576.0);
                    }
                });
                return nullptr;
            }
            bool dma_ok = false;
            auto t_dma0 = Clock::now();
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
            if (gpucc::strace::enabled()) {
                gpucc::strace::log("pch.execute_persistent_dma",
                    std::chrono::duration<double, std::milli>(Clock::now() - t_dma0).count(),
                    "ok=%d mb=%.2f", dma_ok ? 1 : 0, load_job.total_file_size / 1048576.0);
            }

            if (dma_ok && target_ctx.num_pchs == K) {
                pch_build_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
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
            if (bg_pch_save_thr && !bg_pch_save_thr->joinable()) {
                // Save compact pp0 (~36MB, ~10ms) synchronously while stream 0 is idle,
                // then overlap the huge 1GB Multi-PCH D2H+write with Wave 0/1 compilation!
                pp_save_persistent_pass0_and_pchs(
                    vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                    vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
                uint32_t cf = opt.compile_flags;
                uint64_t slo = vfs_res.cur_pch_sig_lo;
                uint64_t shi = vfs_res.cur_pch_sig_hi;
                const GpuPchContext* pctx = &target_ctx;
                *bg_pch_save_thr = std::thread([cf, slo, shi, pctx]() {
                    cudaSetDevice(0);
                    auto ts0 = Clock::now();
                    gpucc::cache::save_persistent_pch(cf, slo, shi, *pctx);
                    if (gpucc::strace::enabled()) {
                        gpucc::strace::log("pch.bg_save_persistent_done",
                            std::chrono::duration<double, std::milli>(Clock::now() - ts0).count());
                    }
                });
            } else {
                gpucc::cache::save_persistent_pch(
                    opt.compile_flags, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi, target_ctx);
                pp_save_persistent_pass0_and_pchs(
                    vfs_res.vfs, K, opt.compile_flags, vfs_res.vfs_stat_hash,
                    vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
            }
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
    if (num_waves <= 1 || gpucc::experiments::env_flag_enabled("GPUCC_NO_TAIL_SCHED") || tu_tail_weights.size() != total_tus) {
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

void print_path_stats_json(
    const gpucc::experiments::CompilePathStats& st,
    uint32_t num_waves,
    bool is_daemon,
    const LinkProfile* link_prof = nullptr)
{
    using namespace gpucc::experiments;
    ExperimentConfig ecfg = current_config();
    const std::string exp_arr  = ecfg.to_json_array();
    const std::string exp_spec = ecfg.to_canonical_string();

    std::vector<std::string> all_fb = st.fallbacks;
    if (link_prof) {
        for (const auto& f : link_prof->fallbacks) all_fb.push_back(f);
    }
    std::string fb_arr = "[";
    for (size_t i = 0; i < all_fb.size(); i++) {
        if (i > 0) fb_arr.push_back(',');
        fb_arr.push_back('"');
        fb_arr.append(json_escape(all_fb[i]));
        fb_arr.push_back('"');
    }
    fb_arr.push_back(']');

    const char* link_mode = (link_prof && !link_prof->link_mode.empty())
                                ? link_prof->link_mode.c_str()
                                : "none";
    const uint64_t non_c_objs   = link_prof ? link_prof->non_c_objs : 0ULL;
    const uint64_t link_execs   = link_prof ? link_prof->link_executions : 0ULL;
    const uint64_t h2d_bytes    = link_prof ? link_prof->h2d_bytes : 0ULL;
    const uint64_t d2h_bytes    = link_prof ? (link_prof->pure_gpu_d2h_bytes + link_prof->hybrid_d2h_bytes) : 0ULL;
    const uint64_t pure_gpu_tus = link_prof ? link_prof->pure_gpu_tus : 0ULL;
    const uint64_t hybrid_tus   = link_prof ? link_prof->hybrid_tus : 0ULL;
    const uint64_t ext_hits     = link_prof ? link_prof->cache_hits : 0ULL;
    const uint64_t ext_misses   = link_prof ? link_prof->cache_misses : 0ULL;
    const double   bz_ms        = link_prof ? link_prof->bzimage_ms : 0.0;

    const bool no_tu_cache  = env_flag_enabled("GPUCC_NO_TU_CACHE");
    const bool cache_en     = gpucc::cache::is_cache_enabled();
    const bool cold_cache   = gpucc::cache::is_cold_cache();
    const bool tu_cache_eff = cache_en && !cold_cache && !no_tu_cache;
    const bool no_lean      = env_flag_enabled("GPUCC_NO_LEAN");
    const bool dual_lean    = env_flag_enabled("GPUCC_DUAL_LEAN");
    const bool no_icf       = env_flag_enabled("GPUCC_NO_ICF");
    const bool no_par_split = env_flag_enabled("GPUCC_NO_PAR_SPLIT");
    const bool no_pch       = env_flag_enabled("GPUCC_NO_PCH");
    const bool gpu_bz       = !env_flag_enabled("GPUCC_NO_GPU_BZIMAGE");
    const bool no_mg_cache  = env_flag_enabled("GPUCC_NO_MINIGAS_CACHE");
    const char* raw_cdir    = std::getenv("GPUCC_CACHE_DIR");
    const char* raw_mgdir   = std::getenv("GPUCC_MINIGAS_CACHE_DIR");
    const char* raw_lpw     = std::getenv("GPUCC_LEAN_LPW");
    const char* raw_wps     = std::getenv("GPUCC_LEAN_WPS");
    const char* raw_dtoks   = std::getenv("GPUCC_DUAL_LEAN_TOKS");

    printf("[gpucc stats] {\"requested\":%u,\"dirty\":%u,\"preprocessed\":%u,\"pp_visits\":%u,"
           "\"compiled\":%u,\"reused\":%u,\"restored_disk\":%u,\"non_c_objs\":%llu,"
           "\"link_mode\":\"%s\",\"link_executions\":%llu,\"waves\":%u,\"daemon\":%s,"
           "\"effective_experiments\":%s,\"experiments_spec\":\"%s\",\"fallbacks\":%s,"
           "\"h2d_bytes\":%llu,\"d2h_bytes\":%llu,\"pure_gpu_tus\":%llu,\"hybrid_tus\":%llu,"
           "\"ext_cache_hits\":%llu,\"ext_cache_misses\":%llu,\"bzimage_ms\":%.2f,"
           "\"effective_env\":{\"tu_cache\":%s,\"no_tu_cache\":%s,\"cache_enabled\":%s,"
           "\"cold_cache\":%s,\"no_lean\":%s,\"dual_lean\":%s,\"no_icf\":%s,"
           "\"no_par_split\":%s,\"no_pch\":%s,\"gpu_bzimage\":%s,\"no_minigas_cache\":%s,"
           "\"cache_dir\":\"%s\",\"minigas_cache_dir\":\"%s\",\"lean_lpw\":\"%s\","
           "\"lean_wps\":\"%s\",\"dual_lean_toks\":\"%s\"}}\n",
           st.requested, st.dirty, st.preprocessed, st.pp_visits,
           st.compiled, st.reused, st.restored_disk, (unsigned long long)non_c_objs,
           json_escape(link_mode).c_str(), (unsigned long long)link_execs, num_waves,
           is_daemon ? "true" : "false",
           exp_arr.c_str(), exp_spec.c_str(), fb_arr.c_str(),
           (unsigned long long)h2d_bytes, (unsigned long long)d2h_bytes,
           (unsigned long long)pure_gpu_tus, (unsigned long long)hybrid_tus,
           (unsigned long long)ext_hits, (unsigned long long)ext_misses, bz_ms,
           tu_cache_eff ? "true" : "false", no_tu_cache ? "true" : "false",
           cache_en ? "true" : "false", cold_cache ? "true" : "false",
           no_lean ? "true" : "false", dual_lean ? "true" : "false",
           no_icf ? "true" : "false", no_par_split ? "true" : "false",
           no_pch ? "true" : "false", gpu_bz ? "true" : "false",
           no_mg_cache ? "true" : "false",
           json_escape(raw_cdir ? raw_cdir : "").c_str(),
           json_escape(raw_mgdir ? raw_mgdir : "").c_str(),
           json_escape(raw_lpw ? raw_lpw : "").c_str(),
           json_escape(raw_wps ? raw_wps : "").c_str(),
           json_escape(raw_dtoks ? raw_dtoks : "").c_str());
}

void print_compile_profile(
    const CompileProfile& tot, uint32_t num_waves,
    double pch_build_ms, uint32_t npchs, bool is_daemon,
    const LinkProfile* link_prof = nullptr,
    const gpucc::experiments::CompilePathStats* path_stats = nullptr)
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
    if (path_stats) {
        print_path_stats_json(*path_stats, num_waves, is_daemon, link_prof);
    }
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

std::string escape_make_token(const std::string& s, bool is_target_mq) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '$') {
            out.append("$$");
        } else if (c == ' ' || c == '\t') {
            for (size_t b = i; b > 0 && s[b - 1] == '\\'; b--) out.push_back('\\');
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '#') {
            out.push_back('\\');
            out.push_back('#');
        } else if (is_target_mq && c == ':') {
            out.push_back('\\');
            out.push_back(':');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string format_depfile_content(
    const std::vector<std::string>& formatted_targets,
    const std::string& primary_src,
    const std::vector<std::string>& headers,
    bool emit_phony)
{
    std::string out;
    out.reserve(256 + headers.size() * 64);

    size_t col = 0;
    for (size_t i = 0; i < formatted_targets.size(); i++) {
        if (i > 0) { out.push_back(' '); col++; }
        out.append(formatted_targets[i]);
        col += formatted_targets[i].size();
    }
    out.push_back(':');
    col++;

    auto emit_prereq = [&](const std::string& raw_p) {
        std::string esc = escape_make_token(raw_p, false);
        if (col + 1 + esc.size() > 75 && col > 2) {
            out.append(" \\\n ");
            col = 1;
        }
        out.push_back(' ');
        out.append(esc);
        col += 1 + esc.size();
    };

    emit_prereq(primary_src);
    for (const auto& h : headers) emit_prereq(h);
    out.push_back('\n');

    if (emit_phony) {
        for (const auto& h : headers) {
            out.append(escape_make_token(h, true));
            out.append(":\n");
        }
    }
    return out;
}

struct DepVfsHelper {
    bool ready = false;
    std::vector<VfsFileEntry> files;
    std::vector<char>         paths;
    std::vector<std::string>  sys_prefixes;
    std::string               cwd_prefix;
    size_t                    num_user_inc_dirs = 0;
    std::unordered_map<std::string, int> stem_counts;

    void init(const CliOpts& opt, const GpuVfs& vfs) {
        if (ready) return;
        ready = true;
        num_user_inc_dirs = opt.inc_dirs.size();
        if (vfs.num_files > 0u && vfs.d_files) {
            files.resize(vfs.num_files);
            CUDA_CHECK(cudaMemcpy(files.data(), vfs.d_files,
                                  sizeof(VfsFileEntry) * vfs.num_files, cudaMemcpyDeviceToHost));
        }
        if (vfs.paths_size > 0u && vfs.d_paths) {
            paths.resize(vfs.paths_size);
            CUDA_CHECK(cudaMemcpy(paths.data(), vfs.d_paths,
                                  vfs.paths_size, cudaMemcpyDeviceToHost));
        }
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : "";
        if (!cwd.empty()) {
            cwd_prefix = cwd;
            if (cwd_prefix.back() != '/') cwd_prefix.push_back('/');
        }
        auto add_sys = [&](const std::string& raw) {
            if (raw.empty()) return;
            std::string p = raw;
            if (p[0] != '/' && !cwd_prefix.empty()) p = cwd_prefix + p;
            p = HostVfsBuilder::norm_path(p);
            while (p.size() > 1 && p.back() == '/') p.pop_back();
            if (!p.empty()) sys_prefixes.push_back(std::move(p));
        };
        for (const auto& d : opt.isystem_dirs) add_sys(d);
        for (const auto& d : opt.idirafter_dirs) add_sys(d);
        add_sys(opt.builtin_inc);
        add_sys("/usr/include");
        add_sys("/usr/local/include");
        add_sys("/usr/lib/gcc");

        stem_counts.reserve(opt.inputs.size() * 2 + 16);
        for (const auto& inp : opt.inputs) stem_counts[fast_stem(inp)]++;
    }

    bool is_sys_file(uint32_t fid, const std::string& fpath) const {
        if (fid < files.size() && files[fid].include_dir_id >= 0) {
            return (size_t)files[fid].include_dir_id >= num_user_inc_dirs;
        }
        for (const auto& pfx : sys_prefixes) {
            if (fpath.size() >= pfx.size() && fpath.compare(0, pfx.size(), pfx) == 0 &&
                (fpath.size() == pfx.size() || fpath[pfx.size()] == '/')) {
                return true;
            }
        }
        return false;
    }

    bool emit_tu(
        const CliOpts& opt,
        uint32_t orig_idx,
        int32_t root_fid,
        const uint32_t* bits_row,
        uint32_t inc_words,
        FILE* override_fp = nullptr) const
    {
        if (orig_idx >= opt.inputs.size()) return false;
        const std::string& src = opt.inputs[orig_idx];
        bool primary_is_rel = (!src.empty() && src[0] != '/');

        std::vector<std::string> headers;
        std::unordered_set<std::string> seen_hdrs;
        if (bits_row && inc_words > 0u) {
            uint32_t nfiles = (uint32_t)files.size();
            for (uint32_t w = 0u; w < inc_words; w++) {
                uint32_t mask = bits_row[w];
                while (mask != 0u) {
                    uint32_t b = (uint32_t)__builtin_ctz(mask);
                    mask &= mask - 1u;
                    uint32_t fid = (w << 5) | b;
                    if (fid >= nfiles || (int32_t)fid == root_fid) continue;
                    const VfsFileEntry& fe = files[fid];
                    if (fe.path_len == 0u || fe.path_off + fe.path_len > paths.size()) continue;
                    std::string fp(paths.data() + fe.path_off, fe.path_len);
                    if (fp.empty() || fp[0] == '<') continue;
                    if (opt.dep_exclude_sys && is_sys_file(fid, fp)) continue;
                    if (!seen_hdrs.insert(fp).second) continue;
                    if (primary_is_rel && !cwd_prefix.empty() && fp.rfind(cwd_prefix, 0) == 0) {
                        headers.push_back(fp.substr(cwd_prefix.size()));
                    } else {
                        headers.push_back(std::move(fp));
                    }
                }
            }
        }

        // Resolve output artifact path for default target / default .d filename
        std::string tu_out_path;
        if (!opt.batch_out_files.empty() && orig_idx < opt.batch_out_files.size() &&
            !opt.batch_out_files[orig_idx].empty()) {
            tu_out_path = opt.batch_out_files[orig_idx];
        } else if (opt.compile_only) {
            if (opt.inputs.size() == 1u && !opt.out_file.empty()) {
                tu_out_path = opt.out_file;
            } else {
                auto it = stem_counts.find(fast_stem(src));
                bool dup = (it != stem_counts.end() && it->second > 1);
                std::string full, rel;
                make_obj_names(src, opt.out_dir, orig_idx, dup, full, rel);
                tu_out_path = full;
            }
        } else {
            if (opt.inputs.size() == 1u && !opt.out_file.empty()) {
                tu_out_path = opt.out_file;
            } else {
                tu_out_path = fast_stem(src) + ".o";
            }
        }

        // Resolve target list (-MT / -MQ / default)
        const std::vector<DepTargetSpec>* exp_mts = nullptr;
        if (!opt.batch_dep_targets.empty() && orig_idx < opt.batch_dep_targets.size() &&
            !opt.batch_dep_targets[orig_idx].empty()) {
            exp_mts = &opt.batch_dep_targets[orig_idx];
        } else if (!opt.dep_targets.empty()) {
            exp_mts = &opt.dep_targets;
        }
        std::vector<std::string> fmt_targets;
        if (exp_mts) {
            fmt_targets.reserve(exp_mts->size());
            for (const auto& t : *exp_mts) {
                fmt_targets.push_back(t.quote ? escape_make_token(t.target, true) : t.target);
            }
        } else if (opt.dep_only) {
            fmt_targets.push_back(escape_make_token(fast_stem(src) + ".o", true));
        } else {
            fmt_targets.push_back(escape_make_token(tu_out_path, true));
        }

        std::string content = format_depfile_content(fmt_targets, src, headers, opt.dep_phony);

        if (override_fp) {
            if (!content.empty() && fwrite(content.data(), 1, content.size(), override_fp) != content.size()) {
                return false;
            }
            return true;
        }

        std::string dep_path;
        if (!opt.batch_dep_files.empty() && orig_idx < opt.batch_dep_files.size() &&
            !opt.batch_dep_files[orig_idx].empty()) {
            dep_path = opt.batch_dep_files[orig_idx];
        } else if (!opt.dep_file.empty()) {
            dep_path = opt.dep_file;
        } else {
            dep_path = replace_ext_with_d(tu_out_path);
        }

        if (dep_path == "-") {
            if (!content.empty() && fwrite(content.data(), 1, content.size(), stdout) != content.size()) {
                return false;
            }
            fflush(stdout);
            return true;
        }

        FILE* fp = fopen(dep_path.c_str(), "wb");
        if (!fp) {
            fprintf(stderr, "gpucc: error: cannot open dependency output file '%s'\n", dep_path.c_str());
            return false;
        }
        bool ok = content.empty() || (fwrite(content.data(), 1, content.size(), fp) == content.size());
        if (fclose(fp) != 0) ok = false;
        return ok;
    }
};

void print_manifest_summary(
    gpucc::manifest::ManifestMode mode,
    const gpucc::manifest::ManifestRunCounters& c,
    bool to_stderr)
{
    if (mode == gpucc::manifest::ManifestMode::Off) return;
    const char* hit_str = c.exact_hit ? "exact" : (c.partial_hit ? "partial" : "none");
    FILE* fp = to_stderr ? stderr : stdout;
    const char* tag = to_stderr ? "[TRACE-MANIFEST]" : "[gpucc manifest]";
    fprintf(fp, "%s mode=%s requested=%u dirty=%u preprocessed=%u pp_visits=%u compiled=%u reused=%u hit=%s fallback=%s",
            tag,
            gpucc::manifest::manifest_mode_name(mode),
            c.requested, c.dirty, c.preprocessed, c.pp_visits, c.compiled, c.reused,
            hit_str, gpucc::manifest::manifest_fallback_name(c.fallback));
    if (mode == gpucc::manifest::ManifestMode::Shadow) {
        fprintf(fp, " shadow_checked=%u shadow_false_hits=%u shadow_missed=%u",
                c.shadow_checked, c.shadow_false_hits, c.shadow_missed_opps);
    }
    fprintf(fp, "\n");
    fflush(fp);
}

struct CompileRunSummary {
    CompileProfile prof{};
    gpucc::experiments::CompilePathStats path_stats{};
    uint32_t num_waves = 0;
    double pch_build_ms = 0.0;
    uint32_t npchs = 0;
    gpucc::manifest::ManifestMode manifest_mode = gpucc::manifest::ManifestMode::Off;
    gpucc::manifest::ManifestRunCounters manifest_cnt{};
};

int run_compile_impl(
    const CliOpts& opt,
    DaemonState* daemon,
    VramLinkArena* vram_arena,
    CompileRunSummary* summary_out,
    const VfsValidationReport* prevalidated_change_report = nullptr)
{
    auto validate_inputs_fallback = [&]() -> bool {
        for (const auto& inp : opt.inputs) {
            struct stat st{};
            if (::stat(inp.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || ::access(inp.c_str(), R_OK) != 0) {
                fprintf(stderr, "gpucc: error: cannot open input file '%s'\n", inp.c_str());
                fflush(stderr);
                return false;
            }
        }
        return true;
    };

    const bool env_verify       = gpucc::experiments::env_flag_enabled("GPUCC_VERIFY");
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

    const auto exp_flags        = gpucc::exp_i::parse_experiments();
    const bool fast_startup     = exp_flags.startup;
    const bool fast_pipeline    = exp_flags.pipeline;

    // Cold-start overlap: initialize CUDA context + WC-pinned DMA pool in background with HostVfsBuilder
    std::thread cuda_init_thr;
    size_t stack_prepaid_vram = 0;
    if (!daemon) {
        cuda_init_thr = std::thread([fast_startup, &stack_prepaid_vram]() {
            auto t0 = Clock::now();
            cudaFree(0);
            auto t1 = Clock::now();
            size_t mf0 = 0, mf1 = 0, mt = 0;
            if (fast_startup) {
                size_t want = 57344u;
                if (const char* s = getenv("GPUCC_STACK_SIZE"); s && s[0]) {
                    unsigned long v = strtoul(s, nullptr, 10);
                    if (v >= 4096ul && v <= 131072ul) want = (size_t)v;
                }
                cudaMemGetInfo(&mf0, &mt);
                cudaError_t serr = cudaDeviceSetLimit(cudaLimitStackSize, want);
                if (serr != cudaSuccess) {
                    cudaGetLastError();
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    cudaMemGetInfo(&mf0, &mt);
                    serr = cudaDeviceSetLimit(cudaLimitStackSize, want);
                    if (serr != cudaSuccess) {
                        cudaGetLastError();
                        ensure_cuda_stack_size(16384u);
                    }
                }
                if (serr == cudaSuccess && cudaMemGetInfo(&mf1, &mt) == cudaSuccess && mf0 > mf1) {
                    stack_prepaid_vram = mf0 - mf1;
                }
            } else {
                ensure_cuda_stack_size(16384u);
            }
            auto t2 = Clock::now();
            (void)gpu_dev_info();
            auto t3 = Clock::now();
            gpucc::cache::warm_wc_h2d_pool();
            auto t4 = Clock::now();
            if (gpucc::strace::enabled()) {
                auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                gpucc::strace::log("cuda_init_thr.done", ms(t0, t4),
                    "cudaFree0=%.2f stack=%u:%.2f(vram=%.0fMB) devinfo=%.2f wc_pool=%.2f",
                    ms(t0, t1), fast_startup ? 57344u : 16384u, ms(t1, t2),
                    stack_prepaid_vram / 1048576.0, ms(t2, t3), ms(t3, t4));
            }
        });
    }

    auto wall_t0 = Clock::now();
    CompileProfile tot{};
    tot.total_tus = (uint32_t)opt.inputs.size();

    bool enable_pch = !opt.dump_pp && !opt.dump_tokens && !opt.dep_gen &&
                      (opt.inputs.size() >= 16 && !gpucc::experiments::env_flag_enabled("GPUCC_NO_PCH"));
    uint32_t max_pchs = compute_max_pchs(opt, daemon, enable_pch);

    const gpucc::manifest::ManifestMode manifest_mode =
        daemon ? gpucc::manifest::get_manifest_mode() : gpucc::manifest::ManifestMode::Off;
    const bool manifest_enabled = (manifest_mode != gpucc::manifest::ManifestMode::Off);
    const bool do_trace = gpucc::experiments::env_flag_enabled("GPUCC_TRACE");

    // Pre-compute disk output naming & disk-hit writer (shared by pre-VFS persistent manifest,
    // in-daemon manifest shortcut, and wave-level TU cache hits!)
    const uint32_t req_tus = (uint32_t)opt.inputs.size();
    std::unordered_map<std::string, int> disk_stem_counts;
    auto make_tu_disk_names = [&](uint32_t orig_idx, std::string& out_p, std::string& out_r) {
        bool dup = disk_stem_counts[fast_stem(opt.inputs[orig_idx])] > 1;
        if (!opt.batch_out_files.empty() && orig_idx < opt.batch_out_files.size() &&
            !opt.batch_out_files[orig_idx].empty()) {
            out_p = opt.batch_out_files[orig_idx];
            out_r = fast_stem(opt.batch_out_files[orig_idx]) + ".o";
        } else if (req_tus == 1 && !opt.out_file.empty()) {
            out_p = opt.out_file;
            out_r = fast_stem(opt.out_file) + ".o";
        } else {
            make_obj_names(opt.inputs[orig_idx], opt.out_dir, orig_idx, dup, out_p, out_r);
        }
    };
    if (need_disk_outputs) {
        disk_stem_counts.reserve(opt.inputs.size() * 2 + 16);
        for (const auto& p : opt.inputs) disk_stem_counts[fast_stem(p)]++;
    }

    auto write_disk_hits = [&](const std::vector<const gpucc::tucache::TuCacheEntry*>& hits,
                               const std::vector<std::string>& paths,
                               const std::vector<std::string>& rels,
                               bool append_ar, bool precreated_flag) -> bool {
        const size_t nh = hits.size();
        if (nh == 0u) return true;
        WriteJob job;
        job.tu_off.resize(nh);
        job.tu_size.resize(nh);
        job.sink.dir_fd = (!opt.batch_out_files.empty() || (req_tus == 1 && !opt.out_file.empty())) ? -1 : out_dir_fd;
        job.sink.archive_path = opt.emit_archive;
        job.sink.paths = paths;
        job.sink.rel_names = rels;
        job.append_archive = append_ar;
        job.precreated = precreated_flag;

        const uint8_t* base0 = nullptr;
        for (size_t i = 0; i < nh; i++) {
            if (hits[i]->elf_size > 0u && hits[i]->h_ptr) { base0 = hits[i]->h_ptr; break; }
        }
        bool single_slab = (base0 != nullptr);
        if (single_slab) {
            uintptr_t p0 = reinterpret_cast<uintptr_t>(base0);
            for (size_t i = 0; i < nh; i++) {
                if (hits[i]->elf_size == 0u) { job.tu_off[i] = 0u; job.tu_size[i] = 0u; continue; }
                uintptr_t pi = reinterpret_cast<uintptr_t>(hits[i]->h_ptr);
                if (!hits[i]->h_ptr || pi < p0 || (pi - p0) > (256ULL << 20)) {
                    single_slab = false;
                    break;
                }
                job.tu_off[i]  = (uint32_t)(pi - p0);
                job.tu_size[i] = hits[i]->elf_size;
            }
        }
        if (single_slab) {
            job.base_ptr = const_cast<uint8_t*>(base0);
        } else {
            size_t tot_b = 0;
            for (size_t i = 0; i < nh; i++) tot_b += hits[i]->elf_size;
            job.fallback_buf.resize(tot_b);
            size_t cur = 0;
            for (size_t i = 0; i < nh; i++) {
                job.tu_off[i]  = (uint32_t)cur;
                job.tu_size[i] = hits[i]->elf_size;
                if (hits[i]->elf_size > 0u && hits[i]->h_ptr) {
                    std::memcpy(job.fallback_buf.data() + cur, hits[i]->h_ptr, hits[i]->elf_size);
                }
                cur += hits[i]->elf_size;
            }
            job.base_ptr = job.fallback_buf.data();
        }
        if (do_verify_elf) {
            for (size_t i = 0; i < nh; i++) {
                std::string err;
                if (!verify_elf64_obj(job.base_ptr + job.tu_off[i], job.tu_size[i], err)) {
                    fprintf(stderr, "[GPUCC_VERIFY_FAIL] ELF verification failed for '%s': %s\n",
                            job.sink.paths[i].c_str(), err.c_str());
                    return false;
                }
            }
        }
        bool werr = false;
        write_all_parallel(job, werr);
        return !werr;
    };

    auto install_vram_hit = [&](uint32_t orig_idx, const gpucc::tucache::TuCacheEntry* hit) -> bool {
        if (do_verify_elf && hit->elf_size > 0u && hit->h_ptr) {
            std::string err;
            if (!verify_elf64_obj(hit->h_ptr, hit->elf_size, err)) {
                fprintf(stderr, "[GPUCC_VERIFY_FAIL] ELF verification failed for '%s': %s\n",
                        opt.inputs[orig_idx].c_str(), err.c_str());
                return false;
            }
        }
        if (orig_idx >= vram_arena->compiled_tu_objs.size()) {
            vram_arena->compiled_tu_objs.resize(orig_idx + 1);
        }
        VramObjDesc& desc = vram_arena->compiled_tu_objs[orig_idx];
        desc.tu_index     = orig_idx;
        desc.origin       = hit->origin;
        desc.size         = hit->elf_size;
        desc.d_ptr        = hit->d_ptr;
        desc.h_ptr        = hit->h_ptr;
        desc.name         = opt.inputs[orig_idx];
        desc.obj_basename = fast_stem(desc.name) + ".o";
        if (hit->origin == 0u) vram_arena->pure_gpu_tus++;
        else vram_arena->hybrid_tus++;
        return true;
    };

    // =========================================================================
    // Pre-VFS Persistent Manifest Fast Path (-c / --outdir / host-link / userspace -o)
    // Validates tracked files+dirs on CPU before HostVfsBuilder, VFS H2D, or GPU PP!
    // =========================================================================
    const bool allow_persist_disk_manifest =
        ((!in_vram_mode && need_disk_outputs && opt.emit_archive.empty()) ||
         (in_vram_mode && !manifest_enabled && opt.emit_bzimage.empty() &&
          !opt.gpu_kallsyms && !opt.gpu_sorttable)) &&
        req_tus > 0u &&
        !opt.dep_gen && !opt.dep_only && !opt.dump_pp && !opt.dump_macros_dM &&
        !opt.dump_ir && !do_verify_ir && !do_verify_braces &&
        (manifest_mode != gpucc::manifest::ManifestMode::Shadow) &&
        !gpucc::experiments::current_config().explicit_none &&
        !gpucc::experiments::env_flag_enabled("GPUCC_NO_O3_FAST") &&
        !gpucc::experiments::env_flag_enabled("GPUCC_NO_TU_CACHE") &&
        !gpucc::experiments::env_flag_enabled("GPUCC_MANIFEST_FORCE_UNCERTAIN") &&
        gpucc::cache::is_cache_enabled() && !gpucc::cache::is_cold_cache();

    std::string persist_manifest_env_key;
    std::string persist_manifest_req_key;
    if (allow_persist_disk_manifest) {
        persist_manifest_env_key = gpucc::manifest::build_manifest_env_key(opt, enable_pch, max_pchs);
        persist_manifest_req_key = gpucc::manifest::build_manifest_request_key(persist_manifest_env_key, opt.inputs);

        // If an in-daemon manifest slot already exists AND its Tier-1 inotify VFS slot is valid,
        // let the 1-us inotify path below handle exact/partial hits directly!
        bool skip_pmf_for_tier1 = false;
        if (daemon && manifest_mode == gpucc::manifest::ManifestMode::Active) {
            uint64_t pmf_h = fnv1a_hash(persist_manifest_req_key.data(), (uint32_t)persist_manifest_req_key.size());
            if (daemon->find_manifest_slot(pmf_h, persist_manifest_req_key) != nullptr) {
                skip_pmf_for_tier1 = true;
            }
        }

        if (!skip_pmf_for_tier1) {
            auto t_pmf0 = Clock::now();
            std::vector<gpucc::tucache::TuDigest256> pmf_digests;
            if (gpucc::manifest::try_validate_persistent_manifest(persist_manifest_req_key, req_tus, pmf_digests)) {
                if (daemon) {
                    daemon->ensure_cuda_ready();
                } else if (cuda_init_thr.joinable()) {
                    cuda_init_thr.join();
                    cudaSetDevice(0);
                }
                gpucc::tucache::TuCacheLease pmf_lease;
                uint32_t n_pmf_hits = gpucc::tucache::acquire_tu_cache_lease(
                    pmf_digests, /*allow_persistent_load=*/true, pmf_lease);
                if (n_pmf_hits == req_tus && pmf_lease.entries.size() == req_tus) {
                    tot.host_vfs_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_pmf0).count();
                    auto tw0 = Clock::now();
                    if (in_vram_mode) {
                        vram_arena->reset(req_tus);
                        vram_arena->pinned_tu_slabs = pmf_lease.pinned_slabs;
                        for (uint32_t i = 0; i < req_tus; i++) {
                            const auto& ent = pmf_lease.entries[i];
                            if (!install_vram_hit(i, &ent)) {
                                if (out_dir_fd >= 0) ::close(out_dir_fd);
                                return 1;
                            }
                            tot.total_tokens     += ent.tok_count;
                            tot.total_funcs      += ent.func_count;
                            tot.total_code_bytes += ent.text_size;
                        }
                    } else {
                        std::vector<const gpucc::tucache::TuCacheEntry*> ptrs(req_tus);
                        std::vector<std::string> paths(req_tus), rels(req_tus);
                        for (uint32_t i = 0; i < req_tus; i++) {
                            ptrs[i] = &pmf_lease.entries[i];
                            make_tu_disk_names(i, paths[i], rels[i]);
                            tot.total_tokens     += ptrs[i]->tok_count;
                            tot.total_funcs      += ptrs[i]->func_count;
                            tot.total_code_bytes += ptrs[i]->text_size;
                        }
                        if (!write_disk_hits(ptrs, paths, rels, false, false)) {
                            if (out_dir_fd >= 0) ::close(out_dir_fd);
                            return 1;
                        }
                    }
                    tot.host_write_ms = std::chrono::duration<double, std::milli>(Clock::now() - tw0).count();
                    tot.total_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_t0).count();

                    gpucc::experiments::CompilePathStats pstats{};
                    pstats.requested    = req_tus;
                    pstats.reused       = req_tus;
                    gpucc::manifest::ManifestRunCounters mcnt{};
                    mcnt.requested      = req_tus;
                    mcnt.reused         = req_tus;
                    mcnt.exact_hit      = true;
                    mcnt.fallback       = gpucc::manifest::ManifestFallbackReason::None;

                    if (do_trace) {
                        fprintf(stderr, "[TRACE-PMF] Persistent pre-VFS manifest HIT (%u TUs, val+load=%.2fms, write=%.2fms, wall=%.2fms)\n",
                                req_tus, tot.host_vfs_ms, tot.host_write_ms, tot.total_wall_ms);
                        fflush(stderr);
                    }
                    if (summary_out) {
                        summary_out->prof          = tot;
                        summary_out->path_stats    = pstats;
                        summary_out->num_waves     = 0u;
                        summary_out->pch_build_ms  = 0.0;
                        summary_out->npchs         = 0u;
                        summary_out->manifest_mode = manifest_mode;
                        summary_out->manifest_cnt  = mcnt;
                    } else if (opt.profile) {
                        print_compile_profile(tot, 0u, 0.0, 0u, daemon != nullptr, nullptr, &pstats);
                        if (manifest_enabled) print_manifest_summary(manifest_mode, mcnt, false);
                    }
                    fflush(stdout);
                    fflush(stderr);
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    if ((opt.compile_only || !opt.out_dir.empty()) && !in_vram_mode && !daemon && !getenv("GPUCC_CLEAN_EXIT")) _exit(0);
                    return 0;
                }
            }
        }
    }

    VfsSetupResult vfs_res;
    if (!setup_vfs_and_snapshot(opt, daemon, enable_pch, max_pchs, manifest_enabled, cuda_init_thr, wall_t0, vfs_res, prevalidated_change_report) ||
        vfs_res.all_tu_fids.size() < opt.inputs.size()) {
        if (cuda_init_thr.joinable()) cuda_init_thr.join();
        if (out_dir_fd >= 0) ::close(out_dir_fd);
        if (validate_inputs_fallback()) {
            fprintf(stderr, "gpucc: error: cannot open input file '%s'\n",
                    opt.inputs.empty() ? "" : opt.inputs[0].c_str());
            fflush(stderr);
        }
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

    const uint32_t total_tus = (uint32_t)vfs_res.all_tu_fids.size();
    const uint32_t planned_npchs = enable_pch ? (uint32_t)vfs_res.pch_plan.synth_fids.size() : 0u;
    const bool use_tu_cache =
        need_outputs && !opt.dump_ir && !do_verify_ir && !do_verify_braces &&
        gpucc::cache::is_cache_enabled() && !gpucc::cache::is_cold_cache() &&
        !gpucc::experiments::env_flag_enabled("GPUCC_NO_TU_CACHE");

    gpucc::experiments::CompilePathStats path_stats{};
    path_stats.requested = total_tus;

    // =========================================================================
    // Pre-PP Compile Manifest Lookup (before PCH restore, wave alloc, or GPU PP!)
    // =========================================================================
    std::string cur_manifest_env_key;
    std::string cur_manifest_req_key;
    uint64_t cur_manifest_req_hash = 0;
    gpucc::manifest::CompileManifest* cur_manifest_slot = nullptr;
    gpucc::manifest::ManifestPlan manifest_plan;
    gpucc::manifest::ManifestRunCounters manifest_cnt{};
    manifest_cnt.requested = total_tus;

    if (daemon && manifest_enabled) {
        cur_manifest_env_key  = gpucc::manifest::build_manifest_env_key(opt, enable_pch, max_pchs);
        cur_manifest_req_key  = gpucc::manifest::build_manifest_request_key(cur_manifest_env_key, opt.inputs);
        cur_manifest_req_hash = fnv1a_hash(cur_manifest_req_key.data(), (uint32_t)cur_manifest_req_key.size());
        cur_manifest_slot     = daemon->find_manifest_slot(cur_manifest_req_hash, cur_manifest_req_key);
        static const gpucc::manifest::CompileManifest kEmptyManifest{};
        const gpucc::manifest::CompileManifest& prev_manifest =
            cur_manifest_slot ? *cur_manifest_slot
                              : ((daemon->last_manifest_slot && daemon->last_manifest_slot->valid)
                                     ? *daemon->last_manifest_slot
                                     : kEmptyManifest);
        const bool allow_partial = in_vram_mode || opt.emit_archive.empty();
        manifest_plan = gpucc::manifest::plan_compile_manifest(
            manifest_mode, prev_manifest, opt,
            cur_manifest_env_key, cur_manifest_req_key,
            vfs_res.vfs_tier1_hit, vfs_res.vfs_stat_hash, vfs_res.vfs_generation,
            vfs_res.vfs_report, vfs_res.pch_plan, vfs_res.pch_closure_sigs, vfs_res.tu_deps,
            use_tu_cache, allow_partial);
        manifest_cnt.fallback = manifest_plan.fallback;

        // Validated Exact-Repeat Shortcut: 0 PCH restore, 0 wave alloc, 0 GPU PP, 0 Merkle-SHA256!
        if (manifest_mode == gpucc::manifest::ManifestMode::Active &&
            manifest_plan.exact_hit &&
            cur_manifest_slot != nullptr &&
            manifest_plan.clean_lease.entries.size() == total_tus &&
            (in_vram_mode || opt.emit_archive.empty()))
        {
            auto tw0 = Clock::now();
            if (in_vram_mode) {
                vram_arena->reset(total_tus);
                vram_arena->pinned_tu_slabs = manifest_plan.clean_lease.pinned_slabs;
                for (uint32_t i = 0; i < total_tus; i++) {
                    const auto& ent = manifest_plan.clean_lease.entries[i];
                    if (!install_vram_hit(i, &ent)) {
                        if (out_dir_fd >= 0) ::close(out_dir_fd);
                        return 1;
                    }
                    tot.total_tokens     += ent.tok_count;
                    tot.total_funcs      += ent.func_count;
                    tot.total_code_bytes += ent.text_size;
                }
            } else {
                std::vector<const gpucc::tucache::TuCacheEntry*> ptrs(total_tus);
                std::vector<std::string> paths(total_tus), rels(total_tus);
                for (uint32_t i = 0; i < total_tus; i++) {
                    ptrs[i] = &manifest_plan.clean_lease.entries[i];
                    make_tu_disk_names(i, paths[i], rels[i]);
                    tot.total_tokens     += ptrs[i]->tok_count;
                    tot.total_funcs      += ptrs[i]->func_count;
                    tot.total_code_bytes += ptrs[i]->text_size;
                }
                if (!write_disk_hits(ptrs, paths, rels, false, false)) {
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
            tot.host_write_ms = std::chrono::duration<double, std::milli>(Clock::now() - tw0).count();
            tot.total_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_t0).count();

            manifest_cnt.dirty        = 0u;
            manifest_cnt.preprocessed = 0u;
            manifest_cnt.pp_visits    = 0u;
            manifest_cnt.compiled     = 0u;
            manifest_cnt.reused       = total_tus;
            manifest_cnt.exact_hit    = true;
            manifest_cnt.fallback     = gpucc::manifest::ManifestFallbackReason::None;
            cur_manifest_slot->total_exact_hits++;
            cur_manifest_slot->last_used = ++daemon->lru_clock;

            path_stats.requested    = total_tus;
            path_stats.dirty        = 0u;
            path_stats.preprocessed = 0u;
            path_stats.pp_visits    = 0u;
            path_stats.compiled     = 0u;
            path_stats.reused       = total_tus;

            // Publish validated generation + pinned object lease for Agent C (image replay / incremental link)
            std::vector<uint32_t> no_dirty;
            cur_manifest_slot->generation = daemon->manifest_gen_clock;
            gpucc::manifest::publish_compile_manifest(
                *cur_manifest_slot, daemon->last_validated_compile,
                cur_manifest_env_key, cur_manifest_req_key, cur_manifest_req_hash,
                vfs_res.vfs_stat_hash, vfs_res.vfs_generation,
                /*exact_manifest_hit=*/true, /*had_any_diagnostics=*/false,
                no_dirty, cur_manifest_slot->tus, vfs_res.pch_closure_sigs,
                &manifest_plan.clean_lease);
            daemon->manifest_gen_clock = cur_manifest_slot->generation;
            daemon->last_manifest_slot = cur_manifest_slot;

            if (do_trace) print_manifest_summary(manifest_mode, manifest_cnt, true);
            if (summary_out) {
                summary_out->prof          = tot;
                summary_out->path_stats    = path_stats;
                summary_out->num_waves     = 0u;
                summary_out->pch_build_ms  = 0.0;
                summary_out->npchs         = planned_npchs;
                summary_out->manifest_mode = manifest_mode;
                summary_out->manifest_cnt  = manifest_cnt;
            } else if (opt.profile) {
                print_compile_profile(tot, 0u, 0.0, planned_npchs, true, nullptr, &path_stats);
                print_manifest_summary(manifest_mode, manifest_cnt, false);
            }
            fflush(stdout);
            fflush(stderr);
            if (out_dir_fd >= 0) ::close(out_dir_fd);
            return 0;
        }
    }

    const bool use_manifest_partial =
        (daemon != nullptr) &&
        (manifest_mode == gpucc::manifest::ManifestMode::Active) &&
        manifest_plan.partial_hit &&
        !manifest_plan.dirty_tu_indices.empty() &&
        !manifest_plan.clean_tu_indices.empty() &&
        (in_vram_mode || opt.emit_archive.empty());

    // Record manifest fallback reason in path_stats when manifest was active and fell back
    if (daemon && manifest_mode == gpucc::manifest::ManifestMode::Active &&
        !manifest_plan.exact_hit && !use_manifest_partial &&
        manifest_plan.fallback != gpucc::manifest::ManifestFallbackReason::None) {
        path_stats.fallbacks.push_back(
            std::string("manifest:") + gpucc::manifest::manifest_fallback_name(manifest_plan.fallback));
    }

    // Determine whether any TU that will actually be preprocessed uses a PCH slot
    bool any_work_uses_pch = (planned_npchs > 0u);
    if (use_manifest_partial && planned_npchs > 0u) {
        any_work_uses_pch = false;
        for (uint32_t oi : manifest_plan.dirty_tu_indices) {
            if (oi < vfs_res.pch_plan.tu_pch_id.size() && vfs_res.pch_plan.tu_pch_id[oi] >= 0) {
                any_work_uses_pch = true;
                break;
            }
        }
    }

    // Background parse_ir CUBIN preload overlapped with PCH DMA + Wave 0 Frontend (startup mode)
    struct ScopedThreadJoin {
        std::thread& thr;
        ~ScopedThreadJoin() { if (thr.joinable()) thr.join(); }
    };
    std::thread cubin_preload_thr;
    ScopedThreadJoin cubin_preload_guard{cubin_preload_thr};
    if (fast_startup && !opt.dump_pp && !opt.dump_tokens && !syntax_only) {
        cubin_preload_thr = std::thread([]() {
            cudaSetDevice(0);
            gpu_arch_d_preload_parse_ir();
        });
    }

    GpuPchContext local_pch_ctx;
    double pch_build_ms = 0.0;
    const bool allow_tu_cache_check = use_tu_cache;
    const bool likely_tu_cache_hit = allow_tu_cache_check && gpucc::tucache::has_any_tu_cache_data();

    AsyncPchDmaState async_pch_dma;
    ScopedThreadJoin async_pch_dma_guard{async_pch_dma.thr};
    std::thread bg_pch_save_thr;
    ScopedThreadJoin bg_pch_save_guard{bg_pch_save_thr};
    const GpuPchContext* active_pch = nullptr;
    bool pp_pch_ready = false;
    if (planned_npchs > 0u && any_work_uses_pch) {
        if (likely_tu_cache_hit) {
            // Fast path for GPU Merkle-SHA256 TU Cache hits: only load lightweight PP Pass0 + PpPchState (~15MB),
            // deferring 1.9 GiB Arch-D GpuPchContext TuEnv slabs unless a TU actually misses the cache!
            if (daemon && (vfs_res.vfs_tier1_hit || vfs_res.have_tracking)) {
                DaemonPchSlot* hit = daemon->find_pch_slot(
                    planned_npchs, opt.compile_flags, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
                if (hit) {
                    hit->last_used = ++daemon->lru_clock;
                    active_pch = &hit->ctx;
                }
            }
            if (daemon && vfs_res.vfs_tier1_hit &&
                daemon->active_pp_pch_matches(vfs_res.vfs.d_data, planned_npchs, opt.compile_flags,
                                              vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi)) {
                pp_pch_ready = true;
            } else {
                double pp0_ms = 0.0;
                if (!pp_try_load_persistent_pass0_and_pchs(
                        vfs_res.vfs, planned_npchs, opt.compile_flags, vfs_res.vfs_stat_hash,
                        vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi, pp0_ms)) {
                    gpu_pp_refresh_pch_states(vfs_res.vfs, vfs_res.pch_plan.synth_fids, pp0_ms);
                    if (vfs_res.have_tracking && (vfs_res.cur_pch_sig_lo != 0 || vfs_res.cur_pch_sig_hi != 0)) {
                        pp_save_persistent_pass0_and_pchs(
                            vfs_res.vfs, planned_npchs, opt.compile_flags, vfs_res.vfs_stat_hash,
                            vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
                    }
                }
                pch_build_ms += pp0_ms;
                if (daemon) {
                    daemon->set_active_pp_pch(vfs_res.vfs.d_data, planned_npchs, opt.compile_flags,
                                              vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
                }
                pp_pch_ready = true;
            }
        } else {
            active_pch = setup_multi_pch(
                opt, daemon, enable_pch, vfs_res, local_pch_ctx, pch_build_ms, false,
                fast_startup ? &async_pch_dma : nullptr,
                fast_startup ? &bg_pch_save_thr : nullptr);
            pp_pch_ready = (active_pch && active_pch->num_pchs > 0u) || async_pch_dma.active;
        }
    }
    auto ensure_active_pch = [&]() {
        if (async_pch_dma.active) {
            auto tj0 = Clock::now();
            if (async_pch_dma.thr.joinable()) async_pch_dma.thr.join();
            double j_ms = std::chrono::duration<double, std::milli>(Clock::now() - tj0).count();
            if (gpucc::strace::enabled()) {
                gpucc::strace::log("pch.async_dma_join_wait", j_ms, "ok=%d", async_pch_dma.ok ? 1 : 0);
            }
            async_pch_dma.active = false;
            if (async_pch_dma.ok && async_pch_dma.target_ctx && async_pch_dma.target_ctx->num_pchs == async_pch_dma.K) {
                pch_build_ms += std::chrono::duration<double, std::milli>(Clock::now() - async_pch_dma.tp0).count();
                if (async_pch_dma.slot && daemon) {
                    async_pch_dma.slot->compile_flags = opt.compile_flags;
                    async_pch_dma.slot->sig_lo        = vfs_res.cur_pch_sig_lo;
                    async_pch_dma.slot->sig_hi        = vfs_res.cur_pch_sig_hi;
                    async_pch_dma.slot->last_used     = ++daemon->lru_clock;
                    async_pch_dma.slot->valid         = true;
                    daemon->set_active_pp_pch(vfs_res.vfs.d_data, async_pch_dma.K, opt.compile_flags,
                                              vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
                }
                active_pch = async_pch_dma.target_ctx;
                if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Persistent /dev/shm Multi-PCH async DMA HIT (%u PCHs, join_wait=%.2fms!)\n",
                            async_pch_dma.K, j_ms);
                    fflush(stderr);
                }
                return;
            }
            // Corrupt/truncated .gpch fallback: release partial allocation and rebuild cleanly!
            if (async_pch_dma.target_ctx) gpu_release_multi_pch(*async_pch_dma.target_ctx);
        }
        if (!active_pch && planned_npchs > 0u && any_work_uses_pch) {
            active_pch = setup_multi_pch(
                opt, daemon, enable_pch, vfs_res, local_pch_ctx, pch_build_ms, pp_pch_ready,
                nullptr, fast_startup ? &bg_pch_save_thr : nullptr);
        }
    };

    const uint32_t work_tus = use_manifest_partial
                                  ? (uint32_t)manifest_plan.dirty_tu_indices.size()
                                  : total_tus;
    uint32_t eff_batch_size = opt.batch_size;
    if (cf_has_debug(opt.compile_flags) && work_tus >= 650u && eff_batch_size > 768u &&
        !gpucc::experiments::env_flag_enabled("GPUCC_NO_ELASTIC_BATCH")) {
        eff_batch_size = 768u;
    }
    if ((!likely_tu_cache_hit || cf_has_debug(opt.compile_flags)) &&
        work_tus >= 650u && eff_batch_size > 256u &&
        !gpucc::experiments::env_flag_enabled("GPUCC_NO_ELASTIC_BATCH")) {
        size_t mfree = 0, mtotal = 0;
        if (cudaMemGetInfo(&mfree, &mtotal) == cudaSuccess) {
            size_t own_reusable = gpu_arch_d_reusable_vram_bytes();
            if (daemon) {
                own_reusable += (size_t)daemon->ts.src_cap + (size_t)daemon->ts.cap_tokens * 31ULL;
                if (fast_startup || fast_pipeline) {
                    own_reusable += std::max(daemon->stack_prepaid_vram, gpu_arch_d_prepaid_stack_vram_bytes());
                }
            } else if (fast_startup || fast_pipeline) {
                own_reusable += std::max(stack_prepaid_vram, gpu_arch_d_prepaid_stack_vram_bytes());
            }
            size_t eff_avail = mfree + own_reusable;
            // Post-PCH available VRAM check (counting our own reusable ArchDPool + async mempool + TokenStream slabs!)
            if (eff_avail < (4500ULL << 20) && eff_batch_size > 256u) {
                eff_batch_size = 256u;
            } else if (eff_avail < (7500ULL << 20) && eff_batch_size > 440u) {
                eff_batch_size = 440u;
            } else if (eff_avail < (11200ULL << 20) && eff_batch_size > 768u) {
                eff_batch_size = 768u;
            } else if (fast_pipeline &&
                       work_tus > eff_batch_size &&
                       work_tus <= eff_batch_size + (eff_batch_size / 4u) &&
                       eff_avail >= (15000ULL << 20)) {
                // Tail-wave elastic coalescing (Section 4.5): absorb a tiny <=25% tail wave (e.g. 1500+157 -> 1657)
                // when ample 24GB VRAM headroom exists, eliminating Wave 1 tail overhead and recovering Cross-PCH ICF!
                eff_batch_size = work_tus;
                if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PIPE] Coalesced tail wave: %u TUs into 1 wave (eff_avail=%.0fMB)\n",
                            work_tus, eff_avail / 1048576.0);
                    fflush(stderr);
                }
            }
        }
    }
    uint32_t num_waves = (work_tus + eff_batch_size - 1) / eff_batch_size;
    std::vector<uint32_t> wave_order;
    if (use_manifest_partial) {
        wave_order = manifest_plan.dirty_tu_indices;
    } else if (opt.dump_pp || opt.dump_tokens || opt.dump_ir) {
        wave_order.resize(total_tus);
        for (uint32_t i = 0; i < total_tus; i++) wave_order[i] = i;
    } else {
        wave_order = build_tail_wave_order(total_tus, eff_batch_size, num_waves, vfs_res.tu_tail_weights);
    }

    std::vector<std::string> all_out_paths;
    std::vector<std::string> all_rel_names;
    if (need_disk_outputs) {
        all_out_paths.resize(work_tus);
        all_rel_names.resize(work_tus);
        for (uint32_t pos = 0; pos < work_tus; pos++) {
            make_tu_disk_names(wave_order[pos], all_out_paths[pos], all_rel_names[pos]);
        }
    }

    if (in_vram_mode) {
        vram_arena->reset(total_tus);
    }

    // Track per-TU manifest records across clean + dirty TUs for publishing on success
    std::vector<gpucc::manifest::ManifestTuRecord> manifest_records;
    std::vector<uint8_t> manifest_rec_valid;
    std::vector<gpucc::tucache::TuDigest256> persist_tu_digests;
    std::vector<uint8_t> persist_tu_valid;
    bool any_wave_had_diag = false;
    if (daemon && manifest_enabled) {
        manifest_records.resize(total_tus);
        manifest_rec_valid.assign(total_tus, 0u);
        manifest_cnt.dirty = work_tus;
    }
    if (allow_persist_disk_manifest && use_tu_cache) {
        persist_tu_digests.resize(total_tus);
        persist_tu_valid.assign(total_tus, 0u);
    }

    // On a partial manifest hit, install all clean TUs immediately before running 1 PP pass on dirty TUs!
    if (use_manifest_partial) {
        auto tcw0 = Clock::now();
        const size_t n_clean = manifest_plan.clean_tu_indices.size();
        if (in_vram_mode) {
            vram_arena->pinned_tu_slabs = manifest_plan.clean_lease.pinned_slabs;
            for (size_t k = 0; k < n_clean; k++) {
                uint32_t oi = manifest_plan.clean_tu_indices[k];
                const auto& ent = manifest_plan.clean_lease.entries[k];
                if (!install_vram_hit(oi, &ent)) {
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
                tot.total_tokens     += ent.tok_count;
                tot.total_funcs      += ent.func_count;
                tot.total_code_bytes += ent.text_size;
            }
        } else {
            std::vector<const gpucc::tucache::TuCacheEntry*> ptrs(n_clean);
            std::vector<std::string> paths(n_clean), rels(n_clean);
            for (size_t k = 0; k < n_clean; k++) {
                uint32_t oi = manifest_plan.clean_tu_indices[k];
                ptrs[k] = &manifest_plan.clean_lease.entries[k];
                make_tu_disk_names(oi, paths[k], rels[k]);
                tot.total_tokens     += ptrs[k]->tok_count;
                tot.total_funcs      += ptrs[k]->func_count;
                tot.total_code_bytes += ptrs[k]->text_size;
            }
            if (!write_disk_hits(ptrs, paths, rels, false, false)) {
                if (out_dir_fd >= 0) ::close(out_dir_fd);
                return 1;
            }
        }
        for (size_t k = 0; k < n_clean; k++) {
            uint32_t oi = manifest_plan.clean_tu_indices[k];
            if (cur_manifest_slot && oi < cur_manifest_slot->tus.size()) {
                manifest_records[oi] = cur_manifest_slot->tus[oi];
                if (oi < persist_tu_valid.size()) {
                    persist_tu_digests[oi] = cur_manifest_slot->tus[oi].digest;
                    persist_tu_valid[oi]   = 1u;
                }
            }
            // Refresh current slot index + dep info (PCH closure sig & digest remain identical!)
            int8_t cpid = (oi < vfs_res.pch_plan.tu_pch_id.size()) ? vfs_res.pch_plan.tu_pch_id[oi] : int8_t(-1);
            manifest_records[oi].pch_id = cpid;
            if (oi < vfs_res.tu_deps.size()) manifest_records[oi].dep = vfs_res.tu_deps[oi];
            manifest_rec_valid[oi] = 1u;
        }
        tot.host_write_ms += std::chrono::duration<double, std::milli>(Clock::now() - tcw0).count();
        manifest_cnt.reused += (uint32_t)n_clean;
        path_stats.reused   += (uint32_t)n_clean;
        manifest_cnt.partial_hit = true;
    }

    OutdirPrecreator precreator;
    if (need_disk_outputs && !opt.out_dir.empty() && opt.emit_archive.empty() && out_dir_fd >= 0 && work_tus >= 32) {
        precreator.start(out_dir_fd, all_rel_names, eff_batch_size, num_waves);
    }

    PinnedBufferMgr pin_mgr;
    if (need_disk_outputs) {
        if (daemon) {
            daemon->ensure_h_pinned();
            pin_mgr.init_daemon(daemon->h_pinned[0], daemon->h_pinned[1], daemon->h_pinned_cap);
        } else {
            pin_mgr.init_cold(work_tus, eff_batch_size, num_waves);
        }
    }

    int8_t* d_tu_pch_id = nullptr;
    if ((active_pch && active_pch->num_pchs > 0) || pp_pch_ready) {
        if (daemon) d_tu_pch_id = daemon->ensure_d_pch_id(eff_batch_size);
        else CUDA_CHECK(cudaMalloc(&d_tu_pch_id, eff_batch_size));
    }

    TuDesc* d_tus = nullptr;
    if (daemon) d_tus = daemon->ensure_d_tus(eff_batch_size);
    else CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * eff_batch_size));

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
        auto t_fin0 = Clock::now();
        if (async_pch_dma.thr.joinable()) async_pch_dma.thr.join();
        if (cubin_preload_thr.joinable()) cubin_preload_thr.join();
        if (bg_pch_save_thr.joinable())   bg_pch_save_thr.join();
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
        if (fast_startup && in_vram_mode && rc == 0 && !getenv("GPUCC_CLEAN_EXIT")) {
            // Standalone --gpu-ld exits via _exit(0) right after gpu_kernel_link (~50ms later):
            // skip 70+ synchronous cudaFree() calls when >= 1 GiB VRAM is already free for link!
            size_t mfree = 0, mtotal = 0;
            if (cudaMemGetInfo(&mfree, &mtotal) == cudaSuccess && mfree < (1024ULL << 20)) {
                gpu_release_multi_pch(local_pch_ctx);
            }
            if (gpucc::strace::enabled()) {
                gpucc::strace::log("compile.finish_and_return_fast_skip",
                    std::chrono::duration<double, std::milli>(Clock::now() - t_fin0).count(),
                    "vram_free=%.0fMB", mfree / 1048576.0);
            }
            return rc;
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
        if (!in_vram_mode) {
            gpucc::tucache::release_tu_elf_cache();
            gpu_arch_d_release_pool();
        }
        gpu_frontend_release_cache();
        HostVfsBuilder::free_gpu(vfs_res.vfs);
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("compile.finish_and_return_cudafrees",
                std::chrono::duration<double, std::milli>(Clock::now() - t_fin0).count());
        }
        return rc;
    };

    DepVfsHelper dep_helper;
    auto ensure_dep_helper = [&]() -> const DepVfsHelper& {
        if (!dep_helper.ready) dep_helper.init(opt, vfs_res.vfs);
        return dep_helper;
    };

    // Stage dump mode 1: -E / --dump-pp / -E -dM / -M / -MM (Preprocess only, skip lexer/backend/linker)
    if (opt.dump_pp) {
        FILE* out_fp = stdout;
        bool close_out_fp = false;
        std::string opened_out_path;
        if (opt.dep_only) {
            if (!opt.dep_file.empty() && opt.dep_file != "-") {
                opened_out_path = opt.dep_file;
            } else if (!opt.out_file.empty() && opt.out_file != "-") {
                opened_out_path = opt.out_file;
            }
        } else if (!opt.out_file.empty() && opt.out_file != "-") {
            opened_out_path = opt.out_file;
        }
        if (!opened_out_path.empty()) {
            out_fp = fopen(opened_out_path.c_str(), "wb");
            if (!out_fp) {
                fprintf(stderr, "gpucc: error: cannot open output file '%s'\n", opened_out_path.c_str());
                return finish_and_return(1);
            }
            close_out_fp = true;
        }
        std::vector<char> raw_buf;
        std::vector<char> clean_buf;
        bool pp_had_err = false;
        for (uint32_t w = 0; w < num_waves; w++) {
            uint32_t w_start = w * eff_batch_size;
            uint32_t w_count = (w_start + eff_batch_size <= total_tus) ? eff_batch_size : (total_tus - w_start);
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
            PpDepCapture dep_cap{};
            dep_cap.record_includes    = opt.dep_gen;
            dep_cap.keep_macros_for_dM = opt.dump_macros_dM;
            PpDepCapture* dep_cap_ptr  = (opt.dep_gen || opt.dump_macros_dM) ? &dep_cap : nullptr;
            run_gpu_preprocessor(vfs_res.vfs, d_tus, w_count, ts, pp_ms, false, nullptr,
                                 &diag_arena, opt.compile_flags, dep_cap_ptr);
            uint32_t h_pp_cnt = read_diag_cnt();
            if (h_pp_cnt > 0u) {
                std::vector<uint8_t> tu_failed(w_count, 0u);
                if (print_gpu_diagnostics(diag_arena, h_pp_cnt, vfs_res.vfs, ts, nullptr,
                                          opt.compile_flags, w_count, tu_failed)) {
                    pp_had_err = true;
                }
            }
            if (opt.dep_only) {
                if (!pp_had_err) {
                    const auto& dh = ensure_dep_helper();
                    for (uint32_t i = 0; i < w_count; i++) {
                        uint32_t orig_idx = wave_order[w_start + i];
                        const uint32_t* row = dep_cap.tu_inc_bits.empty()
                                                  ? nullptr
                                                  : (dep_cap.tu_inc_bits.data() + (size_t)i * dep_cap.inc_words_per_tu);
                        if (!dh.emit_tu(opt, orig_idx, vfs_res.all_tu_fids[orig_idx],
                                        row, dep_cap.inc_words_per_tu, out_fp)) {
                            pp_had_err = true;
                        }
                    }
                }
                continue;
            }
            if (opt.dump_macros_dM) {
                if (!pp_had_err) {
                    for (uint32_t i = 0; i < w_count; i++) {
                        std::string mtxt;
                        if (pp_dump_live_macros(i, mtxt) && !mtxt.empty()) {
                            fwrite(mtxt.data(), 1, mtxt.size(), out_fp);
                        }
                    }
                    if (opt.dep_gen) {
                        const auto& dh = ensure_dep_helper();
                        for (uint32_t i = 0; i < w_count; i++) {
                            uint32_t orig_idx = wave_order[w_start + i];
                            const uint32_t* row = dep_cap.tu_inc_bits.empty()
                                                      ? nullptr
                                                      : (dep_cap.tu_inc_bits.data() + (size_t)i * dep_cap.inc_words_per_tu);
                            if (!dh.emit_tu(opt, orig_idx, vfs_res.all_tu_fids[orig_idx],
                                            row, dep_cap.inc_words_per_tu, nullptr)) {
                                pp_had_err = true;
                            }
                        }
                    }
                }
                continue;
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
            if (!pp_had_err && opt.dep_gen) {
                const auto& dh = ensure_dep_helper();
                for (uint32_t i = 0; i < w_count; i++) {
                    uint32_t orig_idx = wave_order[w_start + i];
                    const uint32_t* row = dep_cap.tu_inc_bits.empty()
                                              ? nullptr
                                              : (dep_cap.tu_inc_bits.data() + (size_t)i * dep_cap.inc_words_per_tu);
                    if (!dh.emit_tu(opt, orig_idx, vfs_res.all_tu_fids[orig_idx],
                                    row, dep_cap.inc_words_per_tu, nullptr)) {
                        pp_had_err = true;
                    }
                }
            }
        }
        fflush(out_fp);
        if (close_out_fp) {
            fclose(out_fp);
            if (pp_had_err && !opened_out_path.empty()) ::unlink(opened_out_path.c_str());
        }
        return finish_and_return(pp_had_err ? 1 : 0);
    }

    // Stage dump mode 2: --dump-tokens (Frontend only: PP + Lexer + Brace Indexer)
    if (opt.dump_tokens) {
        uint32_t total_unmatched = 0;
        bool tok_had_err = false;
        for (uint32_t w = 0; w < num_waves; w++) {
            uint32_t w_start = w * eff_batch_size;
            uint32_t w_count = (w_start + eff_batch_size <= total_tus) ? eff_batch_size : (total_tus - w_start);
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

    // Lazy host mirror of GpuVfs (downloaded at most once per build ONLY when -g emits DWARF!)
    std::vector<VfsFileEntry> dbg_vfs_files;
    std::vector<char>         dbg_vfs_paths;
    std::vector<char>         dbg_vfs_data;
    GpuVfs                    dbg_host_vfs{};
    bool                      dbg_vfs_ready = false;
    auto ensure_dbg_host_vfs = [&]() -> const GpuVfs* {
        if (dbg_vfs_ready) return &dbg_host_vfs;
        dbg_vfs_ready = true;
        dbg_host_vfs = vfs_res.vfs;
        if (vfs_res.vfs.num_files > 0u && vfs_res.vfs.d_files) {
            dbg_vfs_files.resize(vfs_res.vfs.num_files);
            CUDA_CHECK(cudaMemcpy(dbg_vfs_files.data(), vfs_res.vfs.d_files,
                                  sizeof(VfsFileEntry) * vfs_res.vfs.num_files, cudaMemcpyDeviceToHost));
            dbg_host_vfs.d_files = dbg_vfs_files.data();
        } else {
            dbg_host_vfs.d_files = nullptr;
        }
        if (vfs_res.vfs.paths_size > 0u && vfs_res.vfs.d_paths) {
            dbg_vfs_paths.resize(vfs_res.vfs.paths_size);
            CUDA_CHECK(cudaMemcpy(dbg_vfs_paths.data(), vfs_res.vfs.d_paths,
                                  vfs_res.vfs.paths_size, cudaMemcpyDeviceToHost));
            dbg_host_vfs.d_paths = dbg_vfs_paths.data();
        } else {
            dbg_host_vfs.d_paths = nullptr;
        }
        if (vfs_res.vfs.data_size > 0u && vfs_res.vfs.d_data) {
            dbg_vfs_data.resize(vfs_res.vfs.data_size);
            CUDA_CHECK(cudaMemcpy(dbg_vfs_data.data(), vfs_res.vfs.d_data,
                                  vfs_res.vfs.data_size, cudaMemcpyDeviceToHost));
            dbg_host_vfs.d_data = dbg_vfs_data.data();
        } else {
            dbg_host_vfs.d_data = nullptr;
        }
        return &dbg_host_vfs;
    };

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

    // Prepare slot-independent per-PCH-closure signatures for manifest-mode Merkle-SHA256 digests
    std::vector<std::pair<uint64_t, uint64_t>> per_pch_sigs_vec;
    if (manifest_enabled && !vfs_res.pch_closure_sigs.empty()) {
        per_pch_sigs_vec.resize(vfs_res.pch_closure_sigs.size());
        for (size_t k = 0; k < vfs_res.pch_closure_sigs.size(); k++) {
            per_pch_sigs_vec[k] = {vfs_res.pch_closure_sigs[k].lo, vfs_res.pch_closure_sigs[k].hi};
        }
    }
    const bool cross_tu_opt_active = (cf_opt_level(opt.compile_flags) >= 2u && total_tus > 1u);
    const uint64_t cross_tu_req_h =
        cur_manifest_req_hash
            ? cur_manifest_req_hash
            : (!persist_manifest_req_key.empty()
                   ? fnv1a_hash(persist_manifest_req_key.data(), (uint32_t)persist_manifest_req_key.size())
                   : 0ULL);
    const uint64_t manifest_extra_wave_salt =
        cross_tu_opt_active
            ? ((vfs_res.vfs_stat_hash ^ cross_tu_req_h) | 1ULL)
            : 0ULL;

    auto record_manifest_tu = [&](uint32_t orig_idx, const gpucc::tucache::TuDigest256& dig,
                                  uint32_t tok_c, uint32_t fn_c, uint32_t txt_sz, uint8_t orig_kind) {
        if (orig_idx < persist_tu_valid.size()) {
            persist_tu_digests[orig_idx] = dig;
            persist_tu_valid[orig_idx]   = 1u;
        }
        if (!daemon || !manifest_enabled || orig_idx >= manifest_records.size()) return;
        auto& mr = manifest_records[orig_idx];
        mr.orig_idx   = orig_idx;
        mr.input_path = opt.inputs[orig_idx];
        int8_t pid    = (orig_idx < vfs_res.pch_plan.tu_pch_id.size()) ? vfs_res.pch_plan.tu_pch_id[orig_idx] : int8_t(-1);
        mr.pch_id     = pid;
        mr.pch_sig    = (pid >= 0 && (size_t)pid < vfs_res.pch_closure_sigs.size())
                            ? vfs_res.pch_closure_sigs[(size_t)pid]
                            : PchClosureSig{};
        mr.dep        = (orig_idx < vfs_res.tu_deps.size()) ? vfs_res.tu_deps[orig_idx] : TuDepInfo{};
        mr.digest     = dig;
        mr.tok_count  = tok_c;
        mr.func_count = fn_c;
        mr.text_size  = txt_sz;
        mr.origin     = orig_kind;
        manifest_rec_valid[orig_idx] = 1u;
    };

    for (uint32_t w = 0; w < num_waves; w++) {
        auto tw_s0 = Clock::now();
        uint32_t w_start = w * eff_batch_size;
        uint32_t w_count = (w_start + eff_batch_size <= work_tus) ? eff_batch_size : (work_tus - w_start);
        int slot = (int)(w & 1);

        std::vector<uint32_t> wave_orig_idx(w_count);
        std::vector<TuDesc> h_tus(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            uint32_t orig_idx = wave_order[w_start + i];
            wave_orig_idx[i] = orig_idx;
            memset(&h_tus[i], 0, sizeof(TuDesc));
            h_tus[i].tu_id = i;
            h_tus[i].vfs_file_id = vfs_res.all_tu_fids[orig_idx];
        }
        std::vector<int8_t> h_pch_ids;
        if (d_tu_pch_id) {
            h_pch_ids.resize(w_count);
            for (uint32_t i = 0; i < w_count; i++) h_pch_ids[i] = vfs_res.pch_plan.tu_pch_id[wave_orig_idx[i]];
        }
        if (fast_pipeline) {
            static TuDesc* s_pin_tus = nullptr;
            static int8_t* s_pin_pid = nullptr;
            static size_t  s_pin_cap = 0;
            if (w_count > s_pin_cap) {
                if (s_pin_tus) { cudaFreeHost(s_pin_tus); s_pin_tus = nullptr; }
                if (s_pin_pid) { cudaFreeHost(s_pin_pid); s_pin_pid = nullptr; }
                size_t want = (w_count < 2048u) ? 2048u : ((size_t)w_count + 256u);
                if (cudaMallocHost(&s_pin_tus, sizeof(TuDesc) * want) == cudaSuccess &&
                    cudaMallocHost(&s_pin_pid, want) == cudaSuccess) {
                    s_pin_cap = want;
                } else {
                    if (s_pin_tus) { cudaFreeHost(s_pin_tus); s_pin_tus = nullptr; }
                    if (s_pin_pid) { cudaFreeHost(s_pin_pid); s_pin_pid = nullptr; }
                    s_pin_cap = 0;
                }
            }
            if (s_pin_tus && w_count <= s_pin_cap) {
                memcpy(s_pin_tus, h_tus.data(), sizeof(TuDesc) * w_count);
                CUDA_CHECK(cudaMemcpyAsync(d_tus, s_pin_tus, sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice, 0));
                if (d_tu_pch_id) {
                    memcpy(s_pin_pid, h_pch_ids.data(), w_count);
                    CUDA_CHECK(cudaMemcpyAsync(d_tu_pch_id, s_pin_pid, w_count, cudaMemcpyHostToDevice, 0));
                }
            } else {
                CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
                if (d_tu_pch_id) CUDA_CHECK(cudaMemcpy(d_tu_pch_id, h_pch_ids.data(), w_count, cudaMemcpyHostToDevice));
            }
        } else {
            CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
            if (d_tu_pch_id) {
                CUDA_CHECK(cudaMemcpy(d_tu_pch_id, h_pch_ids.data(), w_count, cudaMemcpyHostToDevice));
            }
        }
        auto tw_s1 = Clock::now();

        std::vector<std::string> wave_out_paths;
        std::vector<std::string> wave_rel_names;
        if (need_disk_outputs) {
            wave_out_paths.resize(w_count);
            wave_rel_names.resize(w_count);
            for (uint32_t i = 0; i < w_count; i++) {
                wave_out_paths[i] = all_out_paths[w_start + i];
                wave_rel_names[i] = all_rel_names[w_start + i];
            }
        }

        reset_diag();
        CompileProfile wp{};
        std::vector<gpucc::tucache::TuDigest256> wave_digests;
        bool wave_allow_cache_store = false;
        bool wave_is_partial_subwave = false;
        PpDepCapture wave_dep_cap{};
        wave_dep_cap.record_includes = opt.dep_gen;
        PpDepCapture* wave_dep_ptr = opt.dep_gen ? &wave_dep_cap : nullptr;

        if (use_tu_cache) {
            run_gpu_preprocessor(vfs_res.vfs, d_tus, w_count, ts, wp.gpu_preprocess_ms, false,
                                 d_tu_pch_id, &diag_arena, opt.compile_flags, wave_dep_ptr);
            path_stats.preprocessed += w_count;
            path_stats.pp_visits    += w_count;
            if (manifest_enabled) {
                manifest_cnt.preprocessed += w_count;
                manifest_cnt.pp_visits    += w_count;
            }
            wp.total_pp_bytes = ts.src_size;
            uint32_t h_pp_cnt = read_diag_cnt();
            if (h_pp_cnt == 0u) {
                auto th0 = Clock::now();
                gpucc::tucache::compute_wave_tu_digests(
                    ts.d_src, d_tus, d_tu_pch_id, w_count, opt.compile_flags,
                    vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi, wave_digests,
                    per_pch_sigs_vec.empty() ? nullptr : per_pch_sigs_vec.data(),
                    (uint32_t)per_pch_sigs_vec.size(),
                    manifest_extra_wave_salt);
                std::vector<const gpucc::tucache::TuCacheEntry*> wave_hits;
                uint32_t wave_restored_disk = 0u;
                uint32_t n_hits = gpucc::tucache::lookup_wave_tu_cache(wave_digests, wave_hits, &wave_restored_disk);
                path_stats.restored_disk += wave_restored_disk;
                double hash_lookup_ms = std::chrono::duration<double, std::milli>(Clock::now() - th0).count();
                if (do_trace) {
                    fprintf(stderr, "[TRACE-TUCACHE] wave=%u hits=%u/%u (merkle_sha256+lookup=%.2fms)\n",
                            w, n_hits, w_count, hash_lookup_ms);
                    fflush(stderr);
                }

                // Stage 1 Shadow Validation: verify zero false hit predictions against actual GPU PP + Merkle-SHA256!
                if (daemon && manifest_mode == gpucc::manifest::ManifestMode::Shadow &&
                    !manifest_plan.shadow_pred_hit.empty())
                {
                    for (uint32_t i = 0; i < w_count; i++) {
                        uint32_t oi = wave_orig_idx[i];
                        if (oi < manifest_plan.shadow_pred_hit.size() && manifest_plan.shadow_pred_hit[oi]) {
                            manifest_cnt.shadow_checked++;
                            bool digest_ok = (wave_digests[i] == manifest_plan.shadow_pred_digest[oi]);
                            bool entry_ok  = (wave_hits[i] != nullptr);
                            if (!digest_ok || !entry_ok) {
                                manifest_cnt.shadow_false_hits++;
                                if (cur_manifest_slot) cur_manifest_slot->total_shadow_false_hits++;
                                fprintf(stderr, "[MANIFEST-SHADOW-ERROR] false hit predicted for TU %u (%s): digest_ok=%d entry_ok=%d\n",
                                        oi, opt.inputs[oi].c_str(), (int)digest_ok, (int)entry_ok);
                                fflush(stderr);
                            }
                        } else if (wave_hits[i] != nullptr) {
                            manifest_cnt.shadow_missed_opps++;
                        }
                    }
                }

                // 100% GPU Merkle-SHA256 Preprocessed-TU Cache Hit!
                if (n_hits == w_count) {
                    path_stats.reused += w_count;
                    for (uint32_t i = 0; i < w_count; i++) {
                        wp.total_tokens     += wave_hits[i]->tok_count;
                        wp.total_funcs      += wave_hits[i]->func_count;
                        wp.total_code_bytes += wave_hits[i]->text_size;
                        record_manifest_tu(wave_orig_idx[i], wave_digests[i],
                                           wave_hits[i]->tok_count, wave_hits[i]->func_count,
                                           wave_hits[i]->text_size, wave_hits[i]->origin);
                    }
                    if (manifest_enabled) manifest_cnt.reused += w_count;
                    auto tw0 = Clock::now();
                    if (in_vram_mode) {
                        for (uint32_t i = 0; i < w_count; i++) {
                            if (!install_vram_hit(wave_orig_idx[i], wave_hits[i])) {
                                return finish_and_return(1);
                            }
                        }
                    } else {
                        if (writer_thr.joinable()) {
                            auto twj0 = Clock::now();
                            writer_thr.join();
                            async_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - twj0).count();
                        }
                        bool wave_precreated = precreator.wait_wave(w);
                        if (!write_disk_hits(wave_hits, wave_out_paths, wave_rel_names, w > 0, wave_precreated)) {
                            precreator.join_all();
                            pin_mgr.join();
                            return finish_and_return(1);
                        }
                    }
                    if (opt.dep_gen) {
                        const auto& dh = ensure_dep_helper();
                        for (uint32_t i = 0; i < w_count; i++) {
                            uint32_t orig_idx = wave_orig_idx[i];
                            const uint32_t* row = wave_dep_cap.tu_inc_bits.empty()
                                                      ? nullptr
                                                      : (wave_dep_cap.tu_inc_bits.data() + (size_t)i * wave_dep_cap.inc_words_per_tu);
                            if (!dh.emit_tu(opt, orig_idx, vfs_res.all_tu_fids[orig_idx],
                                            row, wave_dep_cap.inc_words_per_tu, nullptr)) {
                                precreator.join_all();
                                pin_mgr.join();
                                return finish_and_return(1);
                            }
                        }
                    }
                    wp.host_write_ms       += std::chrono::duration<double, std::milli>(Clock::now() - tw0).count();
                    tot.gpu_preprocess_ms  += wp.gpu_preprocess_ms;
                    tot.host_write_ms      += wp.host_write_ms;
                    tot.total_funcs        += wp.total_funcs;
                    tot.total_tokens       += wp.total_tokens;
                    tot.total_pp_bytes     += wp.total_pp_bytes;
                    tot.total_code_bytes   += wp.total_code_bytes;
                    continue;
                }

                // Partial Incremental Hit (1..75% modified files): install hits immediately and compile ONLY misses!
                // Disable partial wave repacking when cross-TU optimization (-O2/-O3) is active!
                const bool allow_wave_repack = !cross_tu_opt_active;
                if (allow_wave_repack && n_hits > 0u && opt.emit_archive.empty() &&
                    (w_count - n_hits) * 4u <= w_count * 3u)
                {
                    bool wave_precreated = need_disk_outputs ? precreator.wait_wave(w) : false;
                    std::vector<const gpucc::tucache::TuCacheEntry*> hit_entries;
                    std::vector<std::string> hit_paths, hit_rels;
                    std::vector<uint32_t> miss_orig_idx;
                    std::vector<gpucc::tucache::TuDigest256> miss_digests;
                    std::vector<std::string> miss_paths, miss_rels;
                    uint32_t sub_count = w_count - n_hits;
                    path_stats.reused    += n_hits;
                    path_stats.dirty     += sub_count;
                    path_stats.pp_visits += sub_count;
                    miss_orig_idx.reserve(sub_count);
                    miss_digests.reserve(sub_count);

                    auto thw0 = Clock::now();
                    for (uint32_t i = 0; i < w_count; i++) {
                        if (wave_hits[i]) {
                            wp.total_tokens     += wave_hits[i]->tok_count;
                            wp.total_funcs      += wave_hits[i]->func_count;
                            wp.total_code_bytes += wave_hits[i]->text_size;
                            if (opt.dep_gen) {
                                const auto& dh = ensure_dep_helper();
                                uint32_t orig_idx = wave_orig_idx[i];
                                const uint32_t* row = wave_dep_cap.tu_inc_bits.empty()
                                                          ? nullptr
                                                          : (wave_dep_cap.tu_inc_bits.data() + (size_t)i * wave_dep_cap.inc_words_per_tu);
                                if (!dh.emit_tu(opt, orig_idx, vfs_res.all_tu_fids[orig_idx],
                                                row, wave_dep_cap.inc_words_per_tu, nullptr)) {
                                    precreator.join_all();
                                    pin_mgr.join();
                                    return finish_and_return(1);
                                }
                            }
                            record_manifest_tu(wave_orig_idx[i], wave_digests[i],
                                               wave_hits[i]->tok_count, wave_hits[i]->func_count,
                                               wave_hits[i]->text_size, wave_hits[i]->origin);
                            if (in_vram_mode) {
                                if (!install_vram_hit(wave_orig_idx[i], wave_hits[i])) {
                                    return finish_and_return(1);
                                }
                            } else {
                                hit_entries.push_back(wave_hits[i]);
                                hit_paths.push_back(wave_out_paths[i]);
                                hit_rels.push_back(wave_rel_names[i]);
                            }
                        } else {
                            miss_orig_idx.push_back(wave_orig_idx[i]);
                            miss_digests.push_back(wave_digests[i]);
                            if (need_disk_outputs) {
                                miss_paths.push_back(wave_out_paths[i]);
                                miss_rels.push_back(wave_rel_names[i]);
                            }
                        }
                    }
                    if (manifest_enabled) manifest_cnt.reused += n_hits;
                    if (!in_vram_mode && !hit_entries.empty()) {
                        if (writer_thr.joinable()) {
                            auto twj0 = Clock::now();
                            writer_thr.join();
                            async_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - twj0).count();
                        }
                        if (!write_disk_hits(hit_entries, hit_paths, hit_rels, false, wave_precreated)) {
                            precreator.join_all();
                            pin_mgr.join();
                            return finish_and_return(1);
                        }
                    }
                    wp.host_write_ms += std::chrono::duration<double, std::milli>(Clock::now() - thw0).count();

                    // Re-pack d_tus and d_tu_pch_id for ONLY the sub_count miss TUs
                    w_count = sub_count;
                    wave_orig_idx = std::move(miss_orig_idx);
                    wave_digests  = std::move(miss_digests);
                    if (need_disk_outputs) {
                        wave_out_paths = std::move(miss_paths);
                        wave_rel_names = std::move(miss_rels);
                    }
                    h_tus.assign(w_count, TuDesc{});
                    for (uint32_t i = 0; i < w_count; i++) {
                        h_tus[i].tu_id = i;
                        h_tus[i].vfs_file_id = vfs_res.all_tu_fids[wave_orig_idx[i]];
                    }
                    CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
                    if (d_tu_pch_id) {
                        std::vector<int8_t> h_sub_pch(w_count);
                        for (uint32_t i = 0; i < w_count; i++) h_sub_pch[i] = vfs_res.pch_plan.tu_pch_id[wave_orig_idx[i]];
                        CUDA_CHECK(cudaMemcpy(d_tu_pch_id, h_sub_pch.data(), w_count, cudaMemcpyHostToDevice));
                        h_pch_ids = std::move(h_sub_pch);
                    }
                    double sub_pp_ms = 0.0;
                    run_gpu_preprocessor(vfs_res.vfs, d_tus, w_count, ts, sub_pp_ms, false,
                                         d_tu_pch_id, &diag_arena, opt.compile_flags, wave_dep_ptr);
                    if (manifest_enabled) manifest_cnt.pp_visits += w_count;
                    wp.gpu_preprocess_ms += sub_pp_ms;
                    run_gpu_data_parallel_lexer(ts, d_tus, w_count, wp.gpu_lex_dfa_ms, wp.gpu_lex_tok_ms,
                                                &diag_arena, opt.compile_flags);
                    run_gpu_structural_indexer(ts, d_tus, w_count, wp.gpu_struct_idx_ms, &diag_arena);
                    wp.total_tokens += ts.total_tokens;
                    wave_allow_cache_store = true;
                    wave_is_partial_subwave = true;
                } else {
                    // Cold / majority miss: PP already ran on all w_count TUs; run Lexer + Structural Indexer directly!
                    path_stats.dirty += w_count;
                    run_gpu_data_parallel_lexer(ts, d_tus, w_count, wp.gpu_lex_dfa_ms, wp.gpu_lex_tok_ms,
                                                &diag_arena, opt.compile_flags);
                    run_gpu_structural_indexer(ts, d_tus, w_count, wp.gpu_struct_idx_ms, &diag_arena);
                    wp.total_tokens = ts.total_tokens;
                    wave_allow_cache_store = true;
                }
            } else {
                // Preprocessor emitted diagnostics -> run Lexer + Indexer and skip cache storage
                path_stats.dirty += w_count;
                any_wave_had_diag = true;
                run_gpu_data_parallel_lexer(ts, d_tus, w_count, wp.gpu_lex_dfa_ms, wp.gpu_lex_tok_ms,
                                            &diag_arena, opt.compile_flags);
                run_gpu_structural_indexer(ts, d_tus, w_count, wp.gpu_struct_idx_ms, &diag_arena);
                wp.total_tokens = ts.total_tokens;
            }
        } else if (opt.dep_gen) {
            path_stats.preprocessed += w_count;
            path_stats.pp_visits    += w_count;
            path_stats.dirty        += w_count;
            run_gpu_preprocessor(vfs_res.vfs, d_tus, w_count, ts, wp.gpu_preprocess_ms, false,
                                 d_tu_pch_id, &diag_arena, opt.compile_flags, wave_dep_ptr);
            if (manifest_enabled) {
                manifest_cnt.preprocessed += w_count;
                manifest_cnt.pp_visits    += w_count;
            }
            wp.total_pp_bytes = ts.src_size;
            run_gpu_data_parallel_lexer(ts, d_tus, w_count, wp.gpu_lex_dfa_ms, wp.gpu_lex_tok_ms,
                                        &diag_arena, opt.compile_flags);
            run_gpu_structural_indexer(ts, d_tus, w_count, wp.gpu_struct_idx_ms, &diag_arena);
            wp.total_tokens = ts.total_tokens;
        } else {
            auto t_fe0 = Clock::now();
            path_stats.preprocessed += w_count;
            path_stats.pp_visits    += w_count;
            path_stats.dirty        += w_count;
            gpu_run_frontend(vfs_res.vfs, d_tus, w_count, ts, wp, d_tu_pch_id, &diag_arena, opt.compile_flags);
            if (manifest_enabled) {
                manifest_cnt.preprocessed += w_count;
                manifest_cnt.pp_visits    += w_count;
            }
            if (gpucc::strace::enabled()) {
                gpucc::strace::log("wave.frontend",
                    std::chrono::duration<double, std::milli>(Clock::now() - t_fe0).count(),
                    "w=%u tus=%u pp=%.2f dfa=%.2f tok=%.2f idx=%.2f",
                    w, w_count, wp.gpu_preprocess_ms, wp.gpu_lex_dfa_ms, wp.gpu_lex_tok_ms, wp.gpu_struct_idx_ms);
            }
        }
        auto tw_s2 = Clock::now();
        ensure_active_pch();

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
                            opt.inputs[wave_orig_idx[i]].c_str(), unmatched);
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
        if ((need_disk_outputs || (need_outputs && cf_has_debug(opt.compile_flags))) && !had_error) {
            if (daemon) {
                obj_out.pinned_buf = pin_mgr.h_pinned[slot];
                obj_out.pinned_cap = pin_mgr.h_pinned_cap;
            } else if (need_disk_outputs) {
                obj_out.start_bg_pin = [&]() { pin_mgr.launch_bg_reg(); };
                obj_out.ensure_pinned_ready = [&, slot](uint8_t*& pbuf, size_t& pcap) {
                    pin_mgr.join();
                    pbuf = pin_mgr.h_pinned[slot];
                    pcap = pin_mgr.h_pinned[slot] ? pin_mgr.h_pinned_cap : 0;
                };
            }
        }

        reset_diag();
        BackendOpts bopt{};
        bopt.dump_ir           = opt.dump_ir;
        bopt.skip_elf          = skip_elf || had_error;
        bopt.verify_ir         = do_verify_ir;
        bopt.verify_elf        = do_verify_elf;
        bopt.diag              = diag_arena;
        bopt.vfs               = &vfs_res.vfs;
        bopt.wave_orig_indices = wave_orig_idx.data();
        bopt.input_names       = &opt.inputs;
        if (!h_pch_ids.empty()) {
            bopt.wave_pch_ids = h_pch_ids.data();
        }
        if (in_vram_mode && !bopt.skip_elf) {
            bopt.vram_link_arena = vram_arena;
        }
        if (cubin_preload_thr.joinable()) {
            auto tcp0 = Clock::now();
            cubin_preload_thr.join();
            if (gpucc::strace::enabled()) {
                gpucc::strace::log("bg.preload_parse_ir_join_wait",
                    std::chrono::duration<double, std::milli>(Clock::now() - tcp0).count());
            }
        }

        path_stats.compiled += w_count;
        gpu_run_backend_arch_d(ts, d_tus, w_count, wp, obj_out, opt.compile_flags,
                               (active_pch && active_pch->num_pchs) ? active_pch : nullptr,
                               d_tu_pch_id, &bopt);
        auto tw_s3 = Clock::now();

        uint32_t h_be_cnt = (fast_pipeline && bopt.diag_cnt_valid) ? bopt.diag_cnt_out : read_diag_cnt();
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
            if (opt.dep_gen && !wave_has_err && !had_error) {
                const auto& dh = ensure_dep_helper();
                for (uint32_t i = 0; i < w_count; i++) {
                    uint32_t orig_idx = wave_orig_idx[i];
                    const uint32_t* row = wave_dep_cap.tu_inc_bits.empty()
                                              ? nullptr
                                              : (wave_dep_cap.tu_inc_bits.data() + (size_t)i * wave_dep_cap.inc_words_per_tu);
                    if (!dh.emit_tu(opt, orig_idx, vfs_res.all_tu_fids[orig_idx],
                                    row, wave_dep_cap.inc_words_per_tu, nullptr)) {
                        had_error = true;
                    }
                }
            }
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

        if (opt.dep_gen && !wave_has_err && !had_error) {
            const auto& dh = ensure_dep_helper();
            for (uint32_t i = 0; i < w_count; i++) {
                uint32_t orig_idx = wave_orig_idx[i];
                const uint32_t* row = wave_dep_cap.tu_inc_bits.empty()
                                          ? nullptr
                                          : (wave_dep_cap.tu_inc_bits.data() + (size_t)i * wave_dep_cap.inc_words_per_tu);
                if (!dh.emit_tu(opt, orig_idx, vfs_res.all_tu_fids[orig_idx],
                                row, wave_dep_cap.inc_words_per_tu, nullptr)) {
                    precreator.join_all();
                    pin_mgr.join();
                    return finish_and_return(1);
                }
            }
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

        const bool can_store_cache =
            wave_allow_cache_store && !had_error && !wave_has_err && !writer_err &&
            (h_fe_cnt == 0u) && (h_be_cnt == 0u) && (wave_digests.size() == w_count);
        if (h_fe_cnt > 0u || h_be_cnt > 0u) any_wave_had_diag = true;
        if (manifest_enabled) manifest_cnt.compiled += w_count;
        const bool persist_wave_pack =
            !gpucc::experiments::env_flag_enabled("GPUCC_NO_O3_FAST") ||
            (!wave_is_partial_subwave && !use_manifest_partial);
        const uint32_t avg_tok = w_count ? (ts.total_tokens / w_count) : 0u;
        const uint32_t rem_tok = w_count ? (ts.total_tokens - avg_tok * (w_count - 1u)) : 0u;
        const uint32_t avg_fn  = w_count ? (wp.total_funcs / w_count) : 0u;
        const uint32_t rem_fn  = w_count ? (wp.total_funcs - avg_fn * (w_count - 1u)) : 0u;

        auto tw0 = Clock::now();
        if (bopt.debug_snap) {
            // Unified DWARF v4 Section & Relocation Injection Path (covers pure-GPU, Mini-GAS, Full-GAS,
            // -c / --outdir / --emit-archive disk outputs, VramLinkArena in-VRAM linking, and .gtup TU cache!):
            bool used_pinned = (obj_out.pinned_buf && obj_out.total_bytes > 0u &&
                                obj_out.total_bytes <= obj_out.pinned_cap && obj_out.elf_buf.empty());
            const uint8_t* raw_base = used_pinned ? obj_out.pinned_buf : obj_out.elf_buf.data();

            std::vector<CompiledObjResult::HybridRamObj> hyb_objs;
            if (obj_out.async_finalize_hybrid_to_ram) {
                if (!obj_out.async_finalize_hybrid_to_ram(hyb_objs)) {
                    precreator.join_all();
                    pin_mgr.join();
                    return finish_and_return(1);
                }
            }

            std::vector<const uint8_t*> in_ptrs(w_count, nullptr);
            std::vector<uint32_t>       in_sizes(w_count, 0u);
            std::vector<uint8_t>        tu_origins(w_count, 0u);
            for (uint32_t i = 0; i < w_count; i++) {
                in_ptrs[i]  = raw_base + obj_out.tu_off[i];
                in_sizes[i] = obj_out.tu_size[i];
            }
            for (const auto& ho : hyb_objs) {
                if (ho.tu_id < w_count) {
                    in_ptrs[ho.tu_id]    = ho.elf_bytes.data();
                    in_sizes[ho.tu_id]   = (uint32_t)ho.elf_bytes.size();
                    tu_origins[ho.tu_id] = ho.origin;
                }
            }

            PpSourceMapSnapshot pp_smap;
            const bool have_smap = pp_fetch_source_map_snapshot(pp_smap);
            const GpuVfs* host_vfs_ptr = have_smap ? ensure_dbg_host_vfs() : nullptr;

            std::vector<std::vector<uint8_t>> dwarf_elfs;
            std::string dwarf_err;
            if (!gpucc::dwarf::inject_dwarf_wave_parallel(
                    *bopt.debug_snap,
                    have_smap ? &pp_smap : nullptr,
                    host_vfs_ptr,
                    nullptr,
                    in_ptrs,
                    in_sizes,
                    dwarf_elfs,
                    &dwarf_err) || dwarf_elfs.size() != w_count) {
                fprintf(stderr, "gpucc: error: DWARF v4 generation failed: %s\n",
                        dwarf_err.empty() ? "unknown error" : dwarf_err.c_str());
                precreator.join_all();
                pin_mgr.join();
                return finish_and_return(1);
            }

            if (do_verify_elf) {
                bool elf_fail = false;
                for (uint32_t i = 0; i < w_count; i++) {
                    std::string verr;
                    if (!verify_elf64_obj(dwarf_elfs[i].data(), dwarf_elfs[i].size(), verr)) {
                        const char* nm = (wave_orig_idx[i] < opt.inputs.size())
                                             ? opt.inputs[wave_orig_idx[i]].c_str()
                                             : "<tu>";
                        fprintf(stderr, "[GPUCC_VERIFY_FAIL] DWARF ELF verification failed for '%s': %s\n",
                                nm, verr.c_str());
                        elf_fail = true;
                    }
                }
                if (elf_fail) {
                    precreator.join_all();
                    pin_mgr.join();
                    return finish_and_return(1);
                }
            }

            std::vector<const gpucc::tucache::TuCacheEntry*> stored_entries;
            if (can_store_cache) {
                std::vector<gpucc::tucache::TuStoreInput> store_in(w_count);
                for (uint32_t i = 0; i < w_count; i++) {
                    store_in[i].digest     = wave_digests[i];
                    store_in[i].h_ptr      = dwarf_elfs[i].data();
                    store_in[i].d_ptr      = nullptr;
                    store_in[i].elf_size   = (uint32_t)dwarf_elfs[i].size();
                    store_in[i].text_size  = (i < obj_out.tu_text_size.size()) ? obj_out.tu_text_size[i] : 0u;
                    store_in[i].tok_count  = (i == 0u) ? rem_tok : avg_tok;
                    store_in[i].func_count = (i == 0u) ? rem_fn  : avg_fn;
                    store_in[i].origin     = tu_origins[i];
                }
                if (gpucc::tucache::store_wave_tu_cache(store_in, persist_wave_pack, stored_entries) &&
                    stored_entries.size() == w_count) {
                    for (uint32_t i = 0; i < w_count; i++) {
                        if (!stored_entries[i]) continue;
                        record_manifest_tu(wave_orig_idx[i], wave_digests[i],
                                           stored_entries[i]->tok_count, stored_entries[i]->func_count,
                                           stored_entries[i]->text_size, stored_entries[i]->origin);
                    }
                }
            }

            if (in_vram_mode) {
                if (!pending_hybrid_objs.empty()) {
                    if (!upload_hybrid_ram_objs_to_arena(pending_hybrid_objs, opt.inputs, false, *vram_arena)) {
                        return finish_and_return(1);
                    }
                    pending_hybrid_objs.clear();
                }
                if (stored_entries.size() == w_count) {
                    bool all_stored = true;
                    for (uint32_t i = 0; i < w_count; i++) if (!stored_entries[i]) { all_stored = false; break; }
                    if (all_stored) {
                        for (uint32_t i = 0; i < w_count; i++) {
                            if (!install_vram_hit(wave_orig_idx[i], stored_entries[i])) {
                                return finish_and_return(1);
                            }
                        }
                    } else {
                        stored_entries.clear();
                    }
                }
                if (stored_entries.size() != w_count) {
                    std::vector<CompiledObjResult::HybridRamObj> all_ram_objs(w_count);
                    for (uint32_t i = 0; i < w_count; i++) {
                        all_ram_objs[i].tu_id     = i;
                        all_ram_objs[i].orig_idx  = wave_orig_idx[i];
                        all_ram_objs[i].origin    = tu_origins[i];
                        all_ram_objs[i].elf_bytes = std::move(dwarf_elfs[i]);
                    }
                    if (!upload_hybrid_ram_objs_to_arena(all_ram_objs, opt.inputs, false, *vram_arena)) {
                        return finish_and_return(1);
                    }
                }
            } else {
                bool wave_precreated = (wave_is_partial_subwave || use_manifest_partial) ? true : precreator.wait_wave(w);
                WriteJob job;
                job.tu_off.resize(w_count);
                job.tu_size.resize(w_count);
                size_t tot_dwarf_b = 0;
                for (uint32_t i = 0; i < w_count; i++) tot_dwarf_b += dwarf_elfs[i].size();
                job.fallback_buf.resize(tot_dwarf_b);
                size_t cur_b = 0;
                for (uint32_t i = 0; i < w_count; i++) {
                    job.tu_off[i]  = (uint32_t)cur_b;
                    job.tu_size[i] = (uint32_t)dwarf_elfs[i].size();
                    if (!dwarf_elfs[i].empty()) {
                        std::memcpy(job.fallback_buf.data() + cur_b, dwarf_elfs[i].data(), dwarf_elfs[i].size());
                    }
                    cur_b += dwarf_elfs[i].size();
                }
                job.base_ptr = job.fallback_buf.data();
                job.sink.dir_fd = (!opt.batch_out_files.empty() || (total_tus == 1 && !opt.out_file.empty())) ? -1 : out_dir_fd;
                job.sink.archive_path = opt.emit_archive;
                job.sink.paths = wave_out_paths;
                job.sink.rel_names = wave_rel_names;
                job.append_archive = (w > 0);
                job.precreated = wave_precreated;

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
        } else if (in_vram_mode) {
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
                if (num_waves > 1 && !can_store_cache) {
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
            if (can_store_cache) {
                std::vector<gpucc::tucache::TuStoreInput> store_in(w_count);
                bool all_valid = true;
                for (uint32_t i = 0; i < w_count; i++) {
                    uint32_t orig_idx = wave_orig_idx[i];
                    if (orig_idx >= vram_arena->compiled_tu_objs.size()) { all_valid = false; break; }
                    const VramObjDesc& d = vram_arena->compiled_tu_objs[orig_idx];
                    if (d.size > 0u && !d.h_ptr && !d.d_ptr) { all_valid = false; break; }
                    store_in[i].digest     = wave_digests[i];
                    store_in[i].h_ptr      = d.h_ptr;
                    store_in[i].d_ptr      = d.d_ptr;
                    store_in[i].elf_size   = d.size;
                    store_in[i].text_size  = (i < obj_out.tu_text_size.size()) ? obj_out.tu_text_size[i] : 0u;
                    store_in[i].tok_count  = (i == 0u) ? rem_tok : avg_tok;
                    store_in[i].func_count = (i == 0u) ? rem_fn  : avg_fn;
                    store_in[i].origin     = d.origin;
                }
                if (all_valid) {
                    std::vector<const gpucc::tucache::TuCacheEntry*> stored;
                    if (gpucc::tucache::store_wave_tu_cache(store_in, persist_wave_pack, stored) &&
                        stored.size() == w_count) {
                        for (uint32_t i = 0; i < w_count; i++) {
                            if (!stored[i]) continue;
                            VramObjDesc& d = vram_arena->compiled_tu_objs[wave_orig_idx[i]];
                            d.d_ptr = stored[i]->d_ptr;
                            d.h_ptr = stored[i]->h_ptr;
                            record_manifest_tu(wave_orig_idx[i], wave_digests[i],
                                               stored[i]->tok_count, stored[i]->func_count,
                                               stored[i]->text_size, stored[i]->origin);
                        }
                    }
                }
            }
        } else {
        bool wave_precreated = (wave_is_partial_subwave || use_manifest_partial) ? true : precreator.wait_wave(w);
        OutputSink sink;
        sink.dir_fd = (!opt.batch_out_files.empty() || (total_tus == 1 && !opt.out_file.empty())) ? -1 : out_dir_fd;
        sink.archive_path = opt.emit_archive;
        sink.paths = wave_out_paths;
        sink.rel_names = wave_rel_names;
        bool append_ar = (w > 0);

        if (obj_out.async_finalize_and_write) {
            auto raw_fn = std::move(obj_out.async_finalize_and_write);
            auto fn = [raw_fn = std::move(raw_fn), do_verify_elf](const OutputSink& s, bool app_ar) -> bool {
                if (!raw_fn(s, app_ar)) return false;
                if (do_verify_elf && !verify_sink_elfs(s)) return false;
                return true;
            };
            if (num_waves > 1 && !can_store_cache) {
                writer_thr = std::thread([fn = std::move(fn), sink = std::move(sink), append_ar, &writer_err]() {
                    if (!fn(sink, append_ar)) writer_err = true;
                });
            } else {
                if (!fn(sink, append_ar)) {
                    precreator.join_all();
                    pin_mgr.join();
                    return finish_and_return(1);
                }
                if (can_store_cache && sink.archive_path.empty()) {
                    std::vector<std::vector<uint8_t>> disk_bufs(w_count);
                    std::vector<gpucc::tucache::TuStoreInput> store_in(w_count);
                    bool ok_rd = true;
                    for (uint32_t i = 0; i < w_count; i++) {
                        std::string rel = (i < sink.rel_names.size()) ? sink.rel_names[i] : std::string();
                        if (!read_file_bytes(sink.dir_fd, rel, sink.paths[i], disk_bufs[i])) {
                            ok_rd = false;
                            break;
                        }
                        store_in[i].digest     = wave_digests[i];
                        store_in[i].h_ptr      = disk_bufs[i].data();
                        store_in[i].d_ptr      = nullptr;
                        store_in[i].elf_size   = (uint32_t)disk_bufs[i].size();
                        store_in[i].text_size  = (i < obj_out.tu_text_size.size()) ? obj_out.tu_text_size[i] : 0u;
                        store_in[i].tok_count  = (i == 0u) ? rem_tok : avg_tok;
                        store_in[i].func_count = (i == 0u) ? rem_fn  : avg_fn;
                        store_in[i].origin     = 1u;
                    }
                    if (ok_rd) {
                        std::vector<const gpucc::tucache::TuCacheEntry*> stored;
                        if (gpucc::tucache::store_wave_tu_cache(store_in, persist_wave_pack, stored) &&
                            stored.size() == w_count) {
                            for (uint32_t i = 0; i < w_count; i++) {
                                if (!stored[i]) continue;
                                record_manifest_tu(wave_orig_idx[i], wave_digests[i],
                                                   stored[i]->tok_count, stored[i]->func_count,
                                                   stored[i]->text_size, stored[i]->origin);
                            }
                        }
                    }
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

            if (can_store_cache) {
                std::vector<gpucc::tucache::TuStoreInput> store_in(w_count);
                for (uint32_t i = 0; i < w_count; i++) {
                    store_in[i].digest     = wave_digests[i];
                    store_in[i].h_ptr      = job.base_ptr + job.tu_off[i];
                    store_in[i].d_ptr      = nullptr;
                    store_in[i].elf_size   = job.tu_size[i];
                    store_in[i].text_size  = (i < obj_out.tu_text_size.size()) ? obj_out.tu_text_size[i] : 0u;
                    store_in[i].tok_count  = (i == 0u) ? rem_tok : avg_tok;
                    store_in[i].func_count = (i == 0u) ? rem_fn  : avg_fn;
                    store_in[i].origin     = 0u;
                }
                std::vector<const gpucc::tucache::TuCacheEntry*> stored;
                if (gpucc::tucache::store_wave_tu_cache(store_in, persist_wave_pack, stored) &&
                    stored.size() == w_count) {
                    for (uint32_t i = 0; i < w_count; i++) {
                        if (!stored[i]) continue;
                        record_manifest_tu(wave_orig_idx[i], wave_digests[i],
                                           stored[i]->tok_count, stored[i]->func_count,
                                           stored[i]->text_size, stored[i]->origin);
                    }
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

    auto t_fl0 = Clock::now();
    if (!flush_pending_hybrid()) {
        precreator.join_all();
        pin_mgr.join();
        return finish_and_return(1);
    }
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("compile.flush_pending_hybrid",
            std::chrono::duration<double, std::milli>(Clock::now() - t_fl0).count());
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

    // Publish updated CompileManifest & ValidatedCompileResult ONLY after 100% successful compile!
    if (daemon && manifest_enabled) {
        gpucc::manifest::CompileManifest* dst_slot =
            cur_manifest_slot ? cur_manifest_slot
                              : daemon->pick_manifest_slot(cur_manifest_req_hash, cur_manifest_req_key);
        if (manifest_mode == gpucc::manifest::ManifestMode::Shadow) {
            dst_slot->total_shadow_runs++;
        } else if (manifest_cnt.partial_hit) {
            dst_slot->total_partial_hits++;
        } else if (manifest_cnt.fallback != gpucc::manifest::ManifestFallbackReason::None) {
            dst_slot->record_fallback(manifest_cnt.fallback);
        }

        bool all_recs_ready = use_tu_cache && !any_wave_had_diag && (manifest_rec_valid.size() == total_tus);
        if (all_recs_ready) {
            for (uint32_t i = 0; i < total_tus; i++) {
                if (!manifest_rec_valid[i]) { all_recs_ready = false; break; }
            }
        }
        if (all_recs_ready && total_tus > 0u) {
            std::vector<gpucc::tucache::TuDigest256> all_digs(total_tus);
            for (uint32_t i = 0; i < total_tus; i++) all_digs[i] = manifest_records[i].digest;
            gpucc::tucache::TuCacheLease pub_lease;
            uint32_t nh = gpucc::tucache::acquire_tu_cache_lease(all_digs, /*allow_persistent_load=*/false, pub_lease);
            if (in_vram_mode && nh == total_tus) {
                vram_arena->pinned_tu_slabs = pub_lease.pinned_slabs;
            }
            dst_slot->generation = daemon->manifest_gen_clock;
            gpucc::manifest::publish_compile_manifest(
                *dst_slot, daemon->last_validated_compile,
                cur_manifest_env_key, cur_manifest_req_key, cur_manifest_req_hash,
                vfs_res.vfs_stat_hash, vfs_res.vfs_generation,
                /*exact_manifest_hit=*/false, /*had_any_diagnostics=*/false,
                manifest_plan.dirty_tu_indices, manifest_records, vfs_res.pch_closure_sigs,
                (nh == total_tus) ? &pub_lease : nullptr);
            daemon->manifest_gen_clock = dst_slot->generation;
            dst_slot->last_used        = ++daemon->lru_clock;
            daemon->last_manifest_slot = dst_slot;
        } else if (any_wave_had_diag) {
            dst_slot->had_any_diagnostics = true;
            dst_slot->valid = false;
            daemon->last_validated_compile.invalidate();
        }
        if (do_trace) print_manifest_summary(manifest_mode, manifest_cnt, true);
    }

    // Persist disk-mode compile manifest to /dev/shm after 100% clean, diagnostic-free build!
    if (allow_persist_disk_manifest && use_tu_cache && !any_wave_had_diag &&
        vfs_res.have_tracking && vfs_res.tracked_files_ptr && vfs_res.tracked_dirs_ptr &&
        persist_tu_valid.size() == total_tus && total_tus > 0u)
    {
        bool all_pmf_valid = true;
        for (uint32_t i = 0; i < total_tus; i++) {
            if (!persist_tu_valid[i]) { all_pmf_valid = false; break; }
        }
        if (all_pmf_valid) {
            bool any_vol = false;
            for (const auto& td : vfs_res.tu_deps) {
                if (td.has_volatile_builtin) { any_vol = true; break; }
            }
            gpucc::manifest::save_persistent_manifest(
                persist_manifest_req_key,
                *vfs_res.tracked_files_ptr,
                *vfs_res.tracked_dirs_ptr,
                persist_tu_digests,
                any_vol);
        }
    }

    uint32_t npchs = active_pch ? active_pch->num_pchs : (pp_pch_ready ? planned_npchs : 0u);
    if (!vfs_res.vfs_tier1_hit && npchs > 0u &&
        vfs_res.have_tracking && vfs_res.vfs.num_files >= 64u) {
        auto t_pphc0 = Clock::now();
        pp_save_persistent_hdr_caches(
            vfs_res.vfs, npchs, opt.compile_flags,
            vfs_res.vfs_stat_hash, vfs_res.cur_pch_sig_lo, vfs_res.cur_pch_sig_hi);
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("compile.pp_save_persistent_hdr_caches",
                std::chrono::duration<double, std::milli>(Clock::now() - t_pphc0).count());
        }
    }

    auto wall_t1 = Clock::now();
    tot.total_wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    if (summary_out) {
        summary_out->prof          = tot;
        summary_out->path_stats    = path_stats;
        summary_out->num_waves     = num_waves;
        summary_out->pch_build_ms  = pch_build_ms;
        summary_out->npchs         = npchs;
        summary_out->manifest_mode = manifest_mode;
        summary_out->manifest_cnt  = manifest_cnt;
    } else if (opt.profile) {
        print_compile_profile(tot, num_waves, pch_build_ms, npchs, daemon != nullptr, nullptr, &path_stats);
        print_manifest_summary(manifest_mode, manifest_cnt, false);
    }

    return finish_and_return(0);
}

} // namespace

int run_compile(const CliOpts& opt, DaemonState* daemon) {
    gpucc::experiments::ExperimentConfig ecfg;
    std::string eerr;
    if (!gpucc::experiments::parse_experiments_from_env(ecfg, eerr)) {
        fprintf(stderr, "gpucc: error: %s\n", eerr.c_str());
        fflush(stderr);
        return 1;
    }
    gpucc::experiments::ActiveExperimentsGuard eguard(ecfg);
    return run_compile_impl(opt, daemon, nullptr, nullptr);
}

int run_compile_and_link(const CliOpts& opt, DaemonState* daemon) {
    if (opt.has_immediate_query()) {
        return handle_driver_query(opt);
    }
    if (opt.query_verbose) {
        print_driver_verbose_banner(stderr);
        fflush(stderr);
    }
    gpucc::experiments::ExperimentConfig ecfg;
    std::string eerr;
    if (!gpucc::experiments::parse_experiments_from_env(ecfg, eerr)) {
        fprintf(stderr, "gpucc: error: %s\n", eerr.c_str());
        fflush(stderr);
        return 1;
    }
    gpucc::experiments::ActiveExperimentsGuard eguard(ecfg);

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
        if (resolve_vram) {
            if (daemon) daemon->ensure_cuda_ready();
            else cudaFree(0);
        }
        int rc = 1;
        if (build_link_invocation_spec(opt, arena, daemon ? &daemon->link_cache : nullptr,
                                       resolve_vram, spec, link_prof)) {
            if (daemon && gpucc::replay::is_replay_enabled() &&
                gpucc::cache::is_cache_enabled() && !gpucc::cache::is_cold_cache()) {
                spec.replay_cache = &daemon->image_replay_cache;
            }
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
            gpucc::experiments::CompilePathStats empty_stats{};
            print_path_stats_json(empty_stats, 0u, daemon != nullptr, &link_prof);
        }
        fflush(stdout);
        fflush(stderr);
        if (!daemon && !getenv("GPUCC_CLEAN_EXIT")) _exit(rc);
        if (!daemon) {
            gpucc::tucache::release_tu_elf_cache();
            gpu_arch_d_release_pool();
        }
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
        const bool env_verify = gpucc::experiments::env_flag_enabled("GPUCC_VERIFY");
        const bool is_kernel_gpu_link = (GPUCC_HAS_GPU_LINKER != 0) &&
                                        (!opt.linker_script.empty() || opt.gpu_kallsyms ||
                                         opt.gpu_sorttable || !opt.emit_bzimage.empty());
        const bool allow_replay = daemon != nullptr &&
                                  is_kernel_gpu_link &&
                                  gpucc::replay::is_replay_enabled() &&
                                  !opt.dep_gen && !opt.dep_only && !opt.dump_pp && !opt.dump_macros_dM &&
                                  !opt.dump_ir && !opt.verify_ir && !opt.verify_elf &&
                                  !opt.verify_braces && !env_verify &&
                                  gpucc::cache::is_cache_enabled() && !gpucc::cache::is_cold_cache() &&
                                  !gpucc::experiments::env_flag_enabled("GPUCC_NO_TU_CACHE");

        // Level-1 Pre-Compile Replay Check (`GPUCC_EXPERIMENTS=manifest,replay`):
        // Validates VFS + external .o/.a + linker script + boot tree BEFORE PP/PCH/compile/link!
        std::string replay_req_key;
        uint64_t replay_req_key_hash = 0;
        VfsValidationReport pre_vfs_report{};
        bool have_pre_vfs_change = false;
        if (allow_replay) {
            bool enable_pch = !opt.dump_pp && !opt.dump_tokens && !opt.dep_gen &&
                              (opt.inputs.size() >= 16 && !gpucc::experiments::env_flag_enabled("GPUCC_NO_PCH"));
            uint32_t max_pchs = compute_max_pchs(opt, daemon, enable_pch);
            std::string env_key;
            build_daemon_keys(opt, enable_pch, max_pchs, env_key, replay_req_key);
            replay_req_key_hash = fnv1a_hash(replay_req_key.data(), (uint32_t)replay_req_key.size());

            DaemonVfsSnapshot* hit_slot = daemon->find_vfs_slot(replay_req_key_hash, replay_req_key);
            if (hit_slot) {
                bool inotify_clean = false;
                if (hit_slot->inotify_armed && hit_slot->inotify_fd >= 0) {
                    struct pollfd pfd{};
                    pfd.fd = hit_slot->inotify_fd;
                    pfd.events = POLLIN;
                    inotify_clean = (::poll(&pfd, 1, 0) == 0);
                }
                if (hit_slot->validate_disk_detailed(pre_vfs_report)) {
                    uint64_t vfs_gen = daemon->get_vfs_slot_gen(hit_slot);
                    std::string ltree = infer_linux_tree_from_opts(opt);
                    std::string rerr;
                    gpucc::replay::Digest256 pre_key{};
                    if (daemon->image_replay_cache.compute_pre_compile_key(
                            opt, replay_req_key, *hit_slot, vfs_gen, &daemon->link_cache, ltree, pre_key, rerr)) {
                        double val_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_t0).count();
                        std::string out_vm = opt.out_file.empty() ? "a.out" : opt.out_file;
                        gpucc::replay::ReplayArtifactEntry meta;
                        double pub_ms = 0.0;
                        uint64_t cloned = 0, copied = 0;
                        int rrc = daemon->image_replay_cache.try_pre_compile_replay(
                            pre_key, *hit_slot, vfs_gen, inotify_clean, out_vm, opt.emit_bzimage,
                            &meta, pub_ms, cloned, copied, rerr);
                        if (rrc == 1) {
                            hit_slot->last_used = ++daemon->lru_clock;
                            double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_t0).count();
                            if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                                fprintf(stderr, "[TRACE-REPLAY] PRE-COMPILE HIT val=%.2fms pub=%.2fms total=%.2fms cloned=%lluB copied=%lluB (inotify_clean=%d)\n",
                                        val_ms, pub_ms, total_ms,
                                        (unsigned long long)cloned, (unsigned long long)copied,
                                        inotify_clean ? 1 : 0);
                                fflush(stderr);
                            }
                            if (opt.profile) {
                                CompileProfile rprof{};
                                rprof.total_tus        = meta.total_tus ? meta.total_tus : (uint32_t)opt.inputs.size();
                                rprof.total_tokens     = meta.total_tokens;
                                rprof.total_funcs      = meta.total_funcs;
                                rprof.total_code_bytes = meta.total_code_bytes;
                                rprof.host_vfs_ms      = val_ms;
                                rprof.total_wall_ms    = total_ms;
                                LinkProfile rlink{};
                                rlink.used_gpu_linker  = true;
                                rlink.link_mode        = "replay";
                                rlink.link_executions  = 0;
                                rlink.gpu_link_ms      = pub_ms;
                                rlink.total_link_ms    = pub_ms;
                                gpucc::experiments::CompilePathStats rstats{};
                                rstats.requested       = (uint32_t)opt.inputs.size();
                                print_compile_profile(rprof, 0, 0.0, 0, true, &rlink, &rstats);
                            }
                            fflush(stdout);
                            fflush(stderr);
                            return 0;
                        }
                        if (rrc < 0) {
                            fprintf(stderr, "gpucc: link error: %s\n", rerr.c_str());
                            fflush(stderr);
                            return 1;
                        }
                        if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                            fprintf(stderr, "[TRACE-REPLAY] PRE-COMPILE MISS (rrc=0 vfs_gen=%llu inotify_clean=%d key=%s)\n",
                                    (unsigned long long)vfs_gen, inotify_clean ? 1 : 0, pre_key.to_hex().substr(0, 16).c_str());
                            fflush(stderr);
                        }
                    } else if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                        fprintf(stderr, "[TRACE-REPLAY] PRE-COMPILE KEY ERR: %s\n", rerr.c_str());
                        fflush(stderr);
                    }
                } else {
                    // Evict inotify-touched paths from host RAM file cache & hand off detailed
                    // change report to setup_vfs_and_snapshot() so manifest partial reuse stays exact!
                    for (const auto& tp : pre_vfs_report.inotify_touched_paths) {
                        daemon->vfs_cache.erase_file(tp);
                    }
                    have_pre_vfs_change = true;
                    hit_slot->invalidate(false);
                    daemon->bump_vfs_slot_gen(hit_slot);
                    if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                        fprintf(stderr, "[TRACE-REPLAY] PRE-COMPILE SKIP (vfs_changed)\n");
                        fflush(stderr);
                    }
                }
            } else if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                fprintf(stderr, "[TRACE-REPLAY] PRE-COMPILE SKIP (no_vfs_slot)\n");
                fflush(stderr);
            }
        }

        VramLinkArena local_arena;
        if (!daemon) {
            local_arena.default_slab_bytes = (opt.inputs.size() <= 8) ? (4ULL << 20) : (64ULL << 20);
        }
        VramLinkArena& arena = daemon ? daemon->link_arena : local_arena;
        if (daemon && opt.inputs.size() >= 650 && !arena.slabs.empty()) {
            // Free any prior wide-wave device link slab before single-wave Decl/ParseIR so full 24 GB VRAM is available
            if (!gpucc::exp_i::pipeline_enabled()) {
                arena.release_device_slabs();
            } else if (daemon->cuda_ready) {
                size_t mfree = 0, mtotal = 0;
                if (cudaMemGetInfo(&mfree, &mtotal) == cudaSuccess && mfree < (8ULL << 30)) {
                    arena.release_device_slabs();
                }
            }
        }
        arena.skip_hybrid_h2d = is_kernel_gpu_link;

        CompileRunSummary csum{};
        int rc = run_compile_impl(opt, daemon, &arena, &csum, have_pre_vfs_change ? &pre_vfs_report : nullptr);
        LinkProfile link_prof{};
        gpucc::replay::Digest256 post_key{};
        bool post_stored = false;
        if (rc == 0) {
            auto t_ls0 = Clock::now();
            LinkInvocationSpec spec;
            const bool resolve_vram = (GPUCC_HAS_GPU_LINKER != 0);
            if (!build_link_invocation_spec(opt, arena, daemon ? &daemon->link_cache : nullptr,
                                            resolve_vram, spec, link_prof)) {
                rc = 1;
            } else {
                if (gpucc::strace::enabled()) {
                    gpucc::strace::log("link.build_spec",
                        std::chrono::duration<double, std::milli>(Clock::now() - t_ls0).count(),
                        "cache_ms=%.2f", link_prof.cache_load_ms);
                }
                if (allow_replay) {
                    spec.replay_cache           = &daemon->image_replay_cache;
                    spec.post_replay_key_out    = &post_key;
                    spec.post_replay_stored_out = &post_stored;
                    spec.stat_total_tus         = csum.prof.total_tus;
                    spec.stat_total_tokens      = csum.prof.total_tokens;
                    spec.stat_total_funcs       = csum.prof.total_funcs;
                    spec.stat_total_code_bytes  = csum.prof.total_code_bytes;
                }
                rc = run_gpu_or_fallback_link(spec, link_prof);
            }
        }
        if (rc == 0 && allow_replay && post_stored) {
            DaemonVfsSnapshot* cur_slot = daemon->find_vfs_slot(replay_req_key_hash, replay_req_key);
            if (cur_slot) {
                uint64_t vfs_gen = daemon->get_vfs_slot_gen(cur_slot);
                std::string ltree = infer_linux_tree_from_opts(opt);
                std::string rerr;
                gpucc::replay::Digest256 pre_key{};
                if (daemon->image_replay_cache.compute_pre_compile_key(
                        opt, replay_req_key, *cur_slot, vfs_gen, &daemon->link_cache, ltree, pre_key, rerr)) {
                    daemon->image_replay_cache.bind_pre_key(pre_key, post_key, cur_slot, vfs_gen);
                }
            }
        }
        if (rc == 0 && opt.profile) {
            csum.prof.total_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_t0).count();
            print_compile_profile(csum.prof, csum.num_waves, csum.pch_build_ms, csum.npchs, daemon != nullptr, &link_prof, &csum.path_stats);
            print_manifest_summary(csum.manifest_mode, csum.manifest_cnt, false);
        }
        fflush(stdout);
        fflush(stderr);
        if (!daemon && !getenv("GPUCC_CLEAN_EXIT")) _exit(rc);
        if (!daemon) {
            gpucc::tucache::release_tu_elf_cache();
            gpu_arch_d_release_pool();
        }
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
    if (opt.dep_gen && !opt.dep_only && opt.inputs.size() == 1u) {
        std::string tgt = opt.out_file.empty() ? (fast_stem(opt.inputs[0]) + ".o") : opt.out_file;
        if (comp_opt.dep_file.empty()) {
            comp_opt.dep_file = opt.out_file.empty() ? (fast_stem(opt.inputs[0]) + ".d") : replace_ext_with_d(opt.out_file);
        }
        if (comp_opt.dep_targets.empty()) {
            comp_opt.dep_targets.push_back(DepTargetSpec{tgt, true});
        }
    }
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
