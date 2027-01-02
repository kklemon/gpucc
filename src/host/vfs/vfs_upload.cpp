#include "host/vfs/vfs_builder.hpp"
#include "host/vfs/persistent_cache.hpp"
#include "core/dev_utils.cuh"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string_view>

void HostVfsBuilder::upload_to_gpu(GpuVfs& out_vfs, PersistentVfsSlab* slab) {
    memset(&out_vfs, 0, sizeof(out_vfs));
    out_vfs.data_size    = raw_data_size;
    out_vfs.paths_size   = (uint32_t)paths_buf.size();
    out_vfs.num_files    = (uint32_t)files.size();
    out_vfs.hash_cap     = built_hash_cap;
    out_vfs.num_inc_dirs = (uint32_t)inc_dirs.size();
    out_vfs.predefs_len  = (uint32_t)predefs.size();

    char* d_slab = nullptr;
    if (slab) {
        d_slab = slab->ensure(upload_total_bytes);
        CUDA_CHECK(cudaMemcpy(d_slab, upload_ptr, upload_total_bytes, cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMalloc(&d_slab, upload_total_bytes));
        if (upload_total_bytes >= (4ULL * 1024 * 1024)) {
            if (!gpucc::cache::mem_to_vram_parallel(upload_ptr, (uint8_t*)d_slab, upload_total_bytes)) {
                CUDA_CHECK(cudaMemcpy(d_slab, upload_ptr, upload_total_bytes, cudaMemcpyHostToDevice));
            }
        } else {
            CUDA_CHECK(cudaMemcpy(d_slab, upload_ptr, upload_total_bytes, cudaMemcpyHostToDevice));
        }
    }

    out_vfs.d_data    = d_slab;
    out_vfs.d_paths   = d_slab + off_paths;
    out_vfs.d_files   = (VfsFileEntry*)(d_slab + off_files);
    out_vfs.d_hash    = (VfsLookupSlot*)(d_slab + off_hash);
    out_vfs.d_inc_off = (uint32_t*)(d_slab + off_inc_off);
    out_vfs.d_inc_len = (uint32_t*)(d_slab + off_inc_len);
    out_vfs.d_predefs = d_slab + off_predefs;
    out_vfs.d_keys    = out_vfs.d_paths;
    out_vfs.num_force_inc = (uint32_t)(built_force_fids.size() < 8 ? built_force_fids.size() : 8);
    for (uint32_t k = 0; k < out_vfs.num_force_inc; k++) out_vfs.force_inc_fids[k] = built_force_fids[k];
}

std::vector<int32_t> HostVfsBuilder::build_and_upload(
    const std::vector<std::string>& tu_paths,
    const std::vector<std::string>& user_inc_dirs,
    const std::string& builtin_inc_dir,
    const std::vector<std::string>& cli_defines,
    GpuVfs& out_vfs,
    const std::vector<std::string>& force_includes,
    bool nostdinc,
    uint32_t compile_flags,
    bool is_c11,
    MultiPchPlan* out_pch_plan,
    uint32_t max_pchs)
{
    auto fids = build_host(tu_paths, user_inc_dirs, builtin_inc_dir, cli_defines,
                           force_includes, nostdinc, compile_flags, is_c11,
                           out_pch_plan, max_pchs, nullptr);
    if (fids.empty() && !tu_paths.empty()) exit(1);
    upload_to_gpu(out_vfs, nullptr);
    return fids;
}

void HostVfsBuilder::free_gpu(GpuVfs& v) {
    if (v.d_data) cudaFree(v.d_data);
    memset(&v, 0, sizeof(v));
}

void HostVfsBuilder::compute_tu_tail_weights(const std::vector<int32_t>& tu_fids, std::vector<uint64_t>& out_w) const {
    const size_t n = tu_fids.size();
    out_w.assign(n, 0);
    global_vfs_pool().parallel_for(n, [&](size_t i) {
        int32_t fid = tu_fids[i];
        if (fid < 0 || (size_t)fid >= payloads.size()) return;
        const auto& pl = payloads[(size_t)fid];
        const char* ptr = pl.ptr ? pl.ptr : pl.virt_bytes.data();
        size_t len = pl.len;
        uint64_t w = (uint64_t)len;
        if (ptr && len > 0) {
            auto has = [&](const char* needle, size_t nlen) -> bool {
                return ::memmem(ptr, len, needle, nlen) != nullptr;
            };
            if (has("STATIC_CALL", 11) || has("PCI_FIXUP", 9) || has("console_initcall", 16) ||
                has("SYSCALL_DEFINE", 14) || has("asm(\"", 5) || has("asm (\"", 6) ||
                has("__asm__(\"", 9) || has("__asm__ (\"", 10) || has("__asm(\"", 7)) {
                w += 100000000ULL;
            } else if (has("asm", 3) || has("BUG", 3) || has("WARN", 4) ||
                       has("static_branch", 13) || has("static_key", 10) || has("cpu_has", 7) ||
                       has("ALTERNATIVE", 11) || has("set_bit", 7) || has("clear_bit", 9) ||
                       has("change_bit", 10) || has("test_and_", 9) || has("cmpxchg", 7) ||
                       has("xchg", 4) || has("atomic_", 7) || has("spin_", 5) ||
                       has("local_irq", 9) || has("get_user", 8) || has("put_user", 8) ||
                       has("copy_from_user", 14) || has("copy_to_user", 12) ||
                       has("per_cpu", 7) || has("this_cpu", 8) ||
                       has("rdmsr", 5) || has("wrmsr", 5) || has("cpuid", 5) || has("rdtsc", 5) ||
                       has("barrier(", 8) || has("smp_mb", 6) || has("inb(", 4) || has("outb(", 5) ||
                       has("inw(", 4) || has("outw(", 5) || has("inl(", 4) || has("outl(", 5)) {
                w += 10000000ULL;
            }
        }
        out_w[i] = w;
    }, 32);
}

bool HostVfsBuilder::collect_tracking_and_pch_sig(
    const std::string& env_key,
    const MultiPchPlan& plan,
    std::vector<VfsTrackedFile>& out_files,
    std::vector<VfsTrackedDir>& out_dirs,
    uint64_t& out_pch_sig_lo,
    uint64_t& out_pch_sig_hi,
    std::vector<PchClosureSig>* out_pch_closure_sigs,
    const std::vector<int32_t>* tu_fids,
    std::vector<TuDepInfo>* out_tu_deps)
{
    out_files.clear();
    out_dirs.clear();
    out_pch_sig_lo = 0;
    out_pch_sig_hi = 0;
    if (out_pch_closure_sigs) out_pch_closure_sigs->clear();
    if (out_tu_deps) out_tu_deps->clear();

    std::unordered_set<std::string> dir_set;
    dir_set.reserve(inc_dirs.size() + iquote_dirs.size() + 64);
    for (const auto& d : inc_dirs) {
        if (!is_immutable_sys_path(d, cached_builtin_inc_dir)) dir_set.insert(d);
    }
    for (const auto& d : iquote_dirs) {
        if (!is_immutable_sys_path(d, cached_builtin_inc_dir)) dir_set.insert(d);
    }
    for (size_t s = 0; s < DIR_SHARDS; s++) {
        for (const auto& kv : dir_stat_shards[s].map) {
            if (!is_immutable_sys_path(kv.first, cached_builtin_inc_dir)) dir_set.insert(kv.first);
        }
    }

    const size_t nf = files.size();
    out_files.reserve(nf);
    for (size_t i = 0; i < nf; i++) {
        const auto& pl = payloads[i];
        if (!pl.virt_bytes.empty()) continue;
        if (!pl.has_stat && !pl.cached) return false;
        std::string fpath(paths_buf.data() + files[i].path_off, files[i].path_len);
        if (is_immutable_sys_path(fpath, cached_builtin_inc_dir)) continue;
        VfsTrackedFile tf;
        tf.path                 = std::move(fpath);
        tf.st_dev               = pl.cached ? pl.cached->st_dev               : pl.st_dev;
        tf.st_ino               = pl.cached ? pl.cached->st_ino               : pl.st_ino;
        tf.st_size              = pl.cached ? pl.cached->st_size              : pl.st_size;
        tf.mtime_sec            = pl.cached ? pl.cached->mtime_sec            : pl.mtime_sec;
        tf.mtime_nsec           = pl.cached ? pl.cached->mtime_nsec           : pl.mtime_nsec;
        tf.content_hash         = pl.cached ? pl.cached->content_hash         : pl.content_hash;
        tf.has_volatile_builtin = pl.cached ? pl.cached->has_volatile_builtin : pl.has_volatile_builtin;
        tf.has_dynamic_include  = pl.cached ? pl.cached->has_dynamic_include  : pl.has_dynamic_include;
        std::string pdir = dirname_of(tf.path);
        if (!is_immutable_sys_path(pdir, cached_builtin_inc_dir)) dir_set.insert(std::move(pdir));
        out_files.push_back(std::move(tf));
    }

    out_dirs.reserve(dir_set.size());
    for (const auto& d : dir_set) {
        DirStatInfo dsi = get_dir_stat(d);
        out_dirs.push_back({d, dsi.exists, dsi.st_dev, dsi.st_ino, dsi.mtime_sec, dsi.mtime_nsec});
    }
    std::sort(out_dirs.begin(), out_dirs.end(), [](const VfsTrackedDir& a, const VfsTrackedDir& b) {
        return a.path < b.path;
    });

    struct Hash128 {
        uint64_t h1 = 14695981039346656037ULL;
        uint64_t h2 = 0x9e3779b97f4a7c15ULL;
        void mix_bytes(const void* p, size_t n) {
            const uint8_t* b = (const uint8_t*)p;
            for (size_t i = 0; i < n; i++) {
                h1 ^= b[i]; h1 *= 1099511628211ULL;
                h2 = (h2 ^ ((uint64_t)b[i] + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2))) * 0xbf58476d1ce4e5b9ULL;
            }
        }
        void mix_u64(uint64_t v) { mix_bytes(&v, sizeof(v)); }
        void mix_str(std::string_view s) { mix_u64((uint64_t)s.size()); mix_bytes(s.data(), s.size()); }
    };

    auto mix_fid_meta = [&](Hash128& hh, int32_t fid) {
        std::string_view fp(paths_buf.data() + files[fid].path_off, files[fid].path_len);
        hh.mix_str(fp);
        const auto& pl = payloads[fid];
        if (pl.cached) {
            const auto& cf = *pl.cached;
            hh.mix_u64((uint64_t)cf.st_dev);
            hh.mix_u64((uint64_t)cf.st_ino);
            hh.mix_u64((uint64_t)cf.st_size);
            hh.mix_u64((uint64_t)cf.mtime_sec);
            hh.mix_u64((uint64_t)cf.mtime_nsec);
            hh.mix_u64(cf.content_hash);
        } else if (pl.has_stat) {
            hh.mix_u64((uint64_t)pl.st_dev);
            hh.mix_u64((uint64_t)pl.st_ino);
            hh.mix_u64((uint64_t)pl.st_size);
            hh.mix_u64((uint64_t)pl.mtime_sec);
            hh.mix_u64((uint64_t)pl.mtime_nsec);
            hh.mix_u64(pl.content_hash);
        } else {
            hh.mix_u64(files[fid].data_len);
        }
    };

    // Compute per-TU transitive dependency closure hashes + volatile/dynamic-include flags
    if (tu_fids && out_tu_deps) {
        const size_t nt = tu_fids->size();
        out_tu_deps->resize(nt);
        // Precompute per-file metadata hash + path ordering once so per-TU BFS is O(closure_size)
        std::vector<uint64_t> fid_meta_lo(nf, 0), fid_meta_hi(nf, 0);
        std::vector<uint8_t>  fid_vol(nf, 0), fid_dyn(nf, 0);
        for (size_t i = 0; i < nf; i++) {
            Hash128 fh;
            mix_fid_meta(fh, (int32_t)i);
            fid_meta_lo[i] = fh.h1;
            fid_meta_hi[i] = fh.h2;
            const auto& pl = payloads[i];
            fid_vol[i] = (pl.cached ? pl.cached->has_volatile_builtin : pl.has_volatile_builtin) ? 1u : 0u;
            fid_dyn[i] = (pl.cached ? pl.cached->has_dynamic_include  : pl.has_dynamic_include)  ? 1u : 0u;
        }

        auto compute_one_tu = [&](size_t ti) {
            TuDepInfo dep{};
            int32_t root_fid = (*tu_fids)[ti];
            if (root_fid < 0 || (size_t)root_fid >= nf) {
                (*out_tu_deps)[ti] = dep;
                return;
            }
            // Fast visited bitset + BFS stack
            const size_t nwords = (nf + 63u) >> 6;
            std::vector<uint64_t> vis(nwords, 0ULL);
            std::vector<int32_t> stk;
            std::vector<int32_t> closure;
            stk.reserve(128);
            closure.reserve(128);

            auto push_fid = [&](int32_t f) {
                if (f < 0 || (size_t)f >= nf) return;
                uint64_t bit = 1ULL << ((uint32_t)f & 63u);
                if (vis[(size_t)f >> 6] & bit) return;
                vis[(size_t)f >> 6] |= bit;
                stk.push_back(f);
            };
            push_fid(root_fid);
            for (int32_t ff : built_force_fids) push_fid(ff);

            bool any_vol = false;
            bool any_dyn = false;
            while (!stk.empty()) {
                int32_t u = stk.back(); stk.pop_back();
                closure.push_back(u);
                if (fid_vol[u]) any_vol = true;
                if (fid_dyn[u]) any_dyn = true;
                for (int32_t v : file_direct_incs[u]) push_fid(v);
            }
            std::sort(closure.begin(), closure.end(), [&](int32_t a, int32_t b) {
                std::string_view sa(paths_buf.data() + files[a].path_off, files[a].path_len);
                std::string_view sb(paths_buf.data() + files[b].path_off, files[b].path_len);
                return sa < sb;
            });

            Hash128 th;
            th.mix_u64((uint64_t)closure.size());
            for (int32_t fid : closure) {
                th.mix_u64(fid_meta_lo[fid]);
                th.mix_u64(fid_meta_hi[fid]);
                th.mix_u64((uint64_t)file_direct_incs[fid].size());
            }
            dep.hash_lo = th.h1 ? th.h1 : 1ULL;
            dep.hash_hi = th.h2 ? th.h2 : 1ULL;
            dep.has_volatile_builtin = any_vol;
            dep.has_dynamic_include  = any_dyn;
            (*out_tu_deps)[ti] = dep;
        };

        if (nt <= 16u) {
            for (size_t ti = 0; ti < nt; ti++) compute_one_tu(ti);
        } else {
            global_vfs_pool().parallel_for(nt, compute_one_tu, 16);
        }
    }

    const uint32_t K = (uint32_t)plan.anchor_fids.size();
    if (K == 0u) {
        return true;
    }

    // Aggregate hash (for Multi-PCH snapshot compatibility) + slot-independent per-PCH-closure digests!
    Hash128 agg;
    agg.mix_str(env_key);
    agg.mix_str(predefs);
    agg.mix_u64((uint64_t)inc_dirs.size());
    for (const auto& d : inc_dirs) {
        agg.mix_str(d);
        if (is_immutable_sys_path(d, cached_builtin_inc_dir)) {
            agg.mix_u64(1ULL);
        } else {
            DirStatInfo dsi = get_dir_stat(d);
            agg.mix_u64(dsi.exists ? 1ULL : 0ULL);
            agg.mix_u64((uint64_t)dsi.mtime_sec);
            agg.mix_u64((uint64_t)dsi.mtime_nsec);
        }
    }
    agg.mix_u64(K);

    // Base environment hash for per-PCH-closure digests (excludes unrelated directory mtimes!)
    Hash128 closure_env_base;
    closure_env_base.mix_str("GPUCC_PCH_CLOSURE_V1");
    closure_env_base.mix_str(env_key);
    closure_env_base.mix_str(predefs);
    closure_env_base.mix_u64((uint64_t)inc_dirs.size());
    for (const auto& d : inc_dirs) closure_env_base.mix_str(d);
    closure_env_base.mix_u64((uint64_t)built_force_fids.size());
    for (int32_t ff : built_force_fids) {
        if (ff >= 0 && (size_t)ff < nf) {
            closure_env_base.mix_str(std::string_view(paths_buf.data() + files[ff].path_off, files[ff].path_len));
        }
    }

    if (out_pch_closure_sigs) out_pch_closure_sigs->resize(K);

    std::vector<uint8_t> vis(nf, 0);
    std::vector<int32_t> stk;
    std::vector<int32_t> closure;
    for (uint32_t k = 0; k < K; k++) {
        std::fill(vis.begin(), vis.end(), 0);
        stk.clear();
        closure.clear();
        Hash128 ch = closure_env_base;

        for (int32_t ff : built_force_fids) stk.push_back(ff);
        if (k < plan.synth_fids.size()) {
            int32_t sf = plan.synth_fids[k];
            if (sf >= 0 && (size_t)sf < nf && !payloads[sf].virt_bytes.empty()) {
                ch.mix_str(payloads[sf].virt_bytes);
            }
        }
        if (k < plan.anchor_groups.size() && !plan.anchor_groups[k].empty()) {
            agg.mix_u64((uint64_t)plan.anchor_groups[k].size());
            ch.mix_u64((uint64_t)plan.anchor_groups[k].size());
            for (int32_t af : plan.anchor_groups[k]) {
                stk.push_back(af);
                std::string_view ap(paths_buf.data() + files[af].path_off, files[af].path_len);
                agg.mix_str(ap);
                ch.mix_str(ap);
            }
        } else {
            stk.push_back(plan.anchor_fids[k]);
            std::string_view ap(paths_buf.data() + files[plan.anchor_fids[k]].path_off, files[plan.anchor_fids[k]].path_len);
            agg.mix_str(ap);
            ch.mix_str(ap);
        }
        while (!stk.empty()) {
            int32_t u = stk.back(); stk.pop_back();
            if (u < 0 || (size_t)u >= nf || vis[u]) continue;
            vis[u] = 1;
            closure.push_back(u);
            for (int32_t v : file_direct_incs[u]) {
                if (v >= 0 && (size_t)v < nf && !vis[v]) stk.push_back(v);
            }
        }
        std::sort(closure.begin(), closure.end(), [&](int32_t a, int32_t b) {
            std::string_view sa(paths_buf.data() + files[a].path_off, files[a].path_len);
            std::string_view sb(paths_buf.data() + files[b].path_off, files[b].path_len);
            return sa < sb;
        });
        agg.mix_u64((uint64_t)closure.size());
        ch.mix_u64((uint64_t)closure.size());
        for (int32_t fid : closure) {
            mix_fid_meta(agg, fid);
            mix_fid_meta(ch, fid);
        }
        if (out_pch_closure_sigs) {
            (*out_pch_closure_sigs)[k] = PchClosureSig{
                ch.h1 ? ch.h1 : 1ULL,
                ch.h2 ? ch.h2 : 1ULL
            };
        }
    }
    out_pch_sig_lo = agg.h1;
    out_pch_sig_hi = agg.h2;
    return true;
}
