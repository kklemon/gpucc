#include "driver/linker.hpp"
#include "driver/experiments_i.hpp"
#include "driver/startup_trace.hpp"
#include "core/dev_utils.cuh"
#include "core/experiments.hpp"
#include "daemon/daemon_link_cache.hpp"
#include "host/elf/ar_reader.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#if GPUCC_HAS_GPU_LINKER
#include "daemon/image_replay_cache.hpp"
#include "driver/tu_elf_cache.hpp"
#include "linker/gpu_linker.hpp"
#include "linker/kernel/fast_bzimage.hpp"
#include "linker/kernel/gpu_kernel_link.hpp"
#include "linker/kernel/gpu_klink_pool.hpp"
#include "linker/kernel/incremental_kernel_link.hpp"
#endif

namespace {

using Clock = std::chrono::high_resolution_clock;

size_t align_up(size_t v, size_t align) {
    if (align <= 1) return v;
    return (v + align - 1) & ~(align - 1);
}

std::string strip_leading_dot_slash(const std::string& s) {
    size_t pos = 0;
    while (pos + 2 <= s.size() && s[pos] == '.' && s[pos + 1] == '/') pos += 2;
    return (pos == 0) ? s : s.substr(pos);
}

std::string normalize_to_obj_path(const std::string& raw) {
    std::string p = strip_leading_dot_slash(raw);
    if (has_suffix(p, ".c") || has_suffix(p, ".S") || has_suffix(p, ".s") || has_suffix(p, ".i")) {
        p.replace(p.size() - 2, 2, ".o");
    }
    return p;
}

std::string basename_only(const std::string& p) {
    size_t slash = p.find_last_of('/');
    return (slash == std::string::npos) ? p : p.substr(slash + 1);
}

bool write_bytes_fd(int dir_fd, const std::string& rel_name, const uint8_t* data, size_t sz) {
    int fd = ::openat(dir_fd, rel_name.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t done = 0;
    while (done < sz) {
        ssize_t w = ::write(fd, data + done, sz - done);
        if (w <= 0) {
            ::close(fd);
            return false;
        }
        done += (size_t)w;
    }
    ::close(fd);
    return true;
}

std::string make_fast_link_tmp_dir() {
    static std::atomic<uint64_t> link_seq{0};
    std::string suffix = "gpucc_link_" + std::to_string(::getpid()) + "_" +
                         std::to_string(link_seq.fetch_add(1, std::memory_order_relaxed));
    struct stat st{};
    if (::stat("/dev/shm", &st) == 0 && S_ISDIR(st.st_mode) && ::access("/dev/shm", W_OK | X_OK) == 0) {
        return "/dev/shm/" + suffix;
    }
    return "/tmp/" + suffix;
}

bool load_external_into_cold_arena(
    const std::string& path,
    VramLinkArena& arena,
    const ArchiveExcludeMatcher& matcher,
    bool whole_archive,
    ResolvedLinkInput& out,
    std::string* err_out)
{
    std::vector<uint8_t> raw;
    if (!host_elf::read_whole_file(path, raw)) {
        if (err_out) *err_out = "cannot read external link input '" + path + "'";
        return false;
    }

    if (host_elf::is_gnu_archive_magic(raw.data(), raw.size())) {
        host_elf::ParsedArchive parsed;
        if (!host_elf::parse_gnu_archive(raw.data(), raw.size(), path, parsed, err_out)) {
            return false;
        }
        out.is_archive      = true;
        out.is_thin_archive = parsed.is_thin;

        std::vector<int32_t> old_to_new(parsed.members.size(), -1);
        std::vector<std::vector<uint8_t>> thin_bufs;
        if (parsed.is_thin) thin_bufs.resize(parsed.members.size());

        size_t total_packed = 0;
        std::vector<size_t> kept_idx;
        std::vector<size_t> kept_off;
        std::vector<size_t> kept_sz;

        for (size_t i = 0; i < parsed.members.size(); i++) {
            const auto& pm = parsed.members[i];
            if (matcher.is_excluded(pm.name)) continue;
            size_t msz = pm.size;
            if (parsed.is_thin) {
                if (!host_elf::read_whole_file(pm.resolved_path, thin_bufs[i])) {
                    if (err_out) *err_out = "cannot read thin archive member '" + pm.resolved_path + "'";
                    return false;
                }
                msz = thin_bufs[i].size();
            }
            old_to_new[i] = (int32_t)kept_idx.size();
            kept_idx.push_back(i);
            kept_off.push_back(total_packed);
            kept_sz.push_back(msz);
            total_packed += align_up(msz, 16);
        }

        uint8_t* d_base = nullptr;
        if (total_packed > 0) {
            std::vector<uint8_t> packed(total_packed, 0);
            for (size_t k = 0; k < kept_idx.size(); k++) {
                size_t orig = kept_idx[k];
                size_t sz   = kept_sz[k];
                if (sz == 0) continue;
                const uint8_t* src = parsed.is_thin
                                         ? thin_bufs[orig].data()
                                         : (raw.data() + parsed.members[orig].data_offset);
                memcpy(packed.data() + kept_off[k], src, sz);
            }
            d_base = arena.append_h2d(packed.data(), packed.size(), 16);
            arena.h2d_bytes += packed.size();
        }

        out.vram_objs.reserve(kept_idx.size());
        for (size_t k = 0; k < kept_idx.size(); k++) {
            const auto& pm = parsed.members[kept_idx[k]];
            VramObjDesc d;
            d.d_ptr         = (kept_sz[k] > 0 && d_base) ? (d_base + kept_off[k]) : nullptr;
            d.size          = (uint32_t)kept_sz[k];
            d.tu_index      = UINT32_MAX;
            d.origin        = 4;
            d.whole_archive = whole_archive;
            d.name          = path + "(" + pm.name + ")";
            d.obj_basename  = pm.basename;
            out.vram_objs.push_back(std::move(d));
        }

        out.ar_symtab.reserve(parsed.symtab.size());
        for (const auto& s : parsed.symtab) {
            if (s.member_idx < old_to_new.size() && old_to_new[s.member_idx] >= 0) {
                out.ar_symtab.push_back(ResolvedLinkInput::ArSym{s.name, (uint32_t)old_to_new[s.member_idx]});
            }
        }
        return true;
    }

    // Standalone .o / .so
    uint8_t* d_ptr = nullptr;
    bool is_e64 = host_elf::is_elf64_magic(raw.data(), raw.size());
    if (!raw.empty()) {
        d_ptr = arena.append_h2d(raw.data(), raw.size(), 16);
        arena.h2d_bytes += raw.size();
    }
    VramObjDesc d;
    d.d_ptr         = d_ptr;
    d.size          = (uint32_t)raw.size();
    d.tu_index      = UINT32_MAX;
    d.origin        = 3;
    d.whole_archive = whole_archive;
    d.is_elf64      = is_e64;
    d.name          = path;
    d.obj_basename  = basename_only(path);
    out.vram_objs.push_back(std::move(d));
    return true;
}

} // namespace

// ============================================================================
// VramLinkArena
// ============================================================================

void VramLinkArena::reset(size_t num_compiled_tus) {
    for (auto& s : slabs) s.used = 0;
    host_slabs.clear();
    hybrid_owned_objs.clear();
    pinned_tu_slabs.clear();
    view_slabs.clear();
    view_ready_used = 0;
    view_pinned_host_used = 0;
    generation++;
    if (generation == 0u) generation = 1u;
    compiled_tu_objs.assign(num_compiled_tus, VramObjDesc{});
    pure_gpu_tus          = 0;
    hybrid_tus            = 0;
    pure_gpu_d2h_bytes    = 0;
    hybrid_d2h_bytes      = 0;
    d2d_bytes             = 0;
    h2d_bytes             = 0;
    view_meta_d2h_bytes   = 0;
    view_payload_bytes    = 0;
    view_elided_elf_bytes = 0;
    vram_d2d_ms           = 0.0;
    hybrid_reup_ms        = 0.0;
}

void VramLinkArena::release_device_slabs() {
    for (auto& s : slabs) {
        if (s.d_base) {
            cudaFree(s.d_base);
            s.d_base = nullptr;
        }
    }
    slabs.clear();
}

static std::mutex g_thp_pin_mu;
static std::unordered_set<void*> g_thp_pin_ptrs;

static void free_vram_arena_pinned(uint8_t* p) {
    if (!p) return;
    bool is_thp = false;
    {
        std::lock_guard<std::mutex> lk(g_thp_pin_mu);
        is_thp = (g_thp_pin_ptrs.erase(p) > 0);
    }
    if (is_thp) {
        cudaHostUnregister(p);
        std::free(p);
    } else {
        cudaFreeHost(p);
    }
}

void VramLinkArena::release_all() {
    release_device_slabs();
    if (pinned_host_buf) {
        free_vram_arena_pinned(pinned_host_buf);
        pinned_host_buf = nullptr;
        pinned_host_cap = 0;
    }
    if (view_pinned_host_buf) {
        free_vram_arena_pinned(view_pinned_host_buf);
        view_pinned_host_buf = nullptr;
        view_pinned_host_cap = 0;
        view_pinned_host_used = 0;
    }
    for (void* ev : view_ready_events) {
        if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
    }
    view_ready_events.clear();
    view_ready_used = 0;
    view_slabs.clear();
    host_slabs.clear();
    hybrid_owned_objs.clear();
    pinned_tu_slabs.clear();
    compiled_tu_objs.clear();
}

uint8_t* VramLinkArena::alloc_view_pinned_host(size_t bytes, size_t align) {
    if (bytes == 0) return nullptr;
    size_t off = align_up(view_pinned_host_used, align);
    if (view_pinned_host_buf && off + bytes <= view_pinned_host_cap) {
        view_pinned_host_used = off + bytes;
        return view_pinned_host_buf + off;
    }
    // Never reallocate if earlier waves already hold pointers into view_pinned_host_buf!
    if (view_pinned_host_used > 0) return nullptr;
    if (view_pinned_host_buf) {
        free_vram_arena_pinned(view_pinned_host_buf);
        view_pinned_host_buf = nullptr;
        view_pinned_host_cap = 0;
    }
    size_t want = std::max<size_t>(bytes * 2 + (2ULL << 20), 6ULL << 20);
    size_t thp_sz = (want + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
    void* p = nullptr;
    if (::posix_memalign(&p, 2ULL << 20, thp_sz) == 0 && p) {
        ::madvise(p, thp_sz, MADV_HUGEPAGE);
        volatile char* vp = static_cast<volatile char*>(p);
        for (size_t off = 0; off < thp_sz; off += (2ULL << 20)) vp[off] = 0;
        if (cudaHostRegister(p, thp_sz, cudaHostRegisterDefault) == cudaSuccess) {
            {
                std::lock_guard<std::mutex> lk(g_thp_pin_mu);
                g_thp_pin_ptrs.insert(p);
            }
            view_pinned_host_buf  = static_cast<uint8_t*>(p);
            view_pinned_host_cap  = thp_sz;
            view_pinned_host_used = bytes;
            return view_pinned_host_buf;
        }
        std::free(p);
    }
    want = (want + 4095ULL) & ~size_t(4095ULL);
    if (cudaMallocHost(&view_pinned_host_buf, want) == cudaSuccess) {
        view_pinned_host_cap = want;
        view_pinned_host_used = bytes;
        return view_pinned_host_buf;
    }
    return nullptr;
}

void* VramLinkArena::record_view_ready_event() {
    cudaEvent_t ev = nullptr;
    if (view_ready_used < view_ready_events.size()) {
        ev = static_cast<cudaEvent_t>(view_ready_events[view_ready_used++]);
    } else {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return nullptr;
        view_ready_events.push_back(ev);
        view_ready_used = view_ready_events.size();
    }
    CUDA_CHECK(cudaEventRecord(ev, 0));
    return ev;
}

uint8_t* VramLinkArena::ensure_pinned_host(size_t bytes) {
    if (bytes == 0) return nullptr;
    if (pinned_host_buf && bytes <= pinned_host_cap) return pinned_host_buf;
    if (pinned_host_buf) {
        free_vram_arena_pinned(pinned_host_buf);
        pinned_host_buf = nullptr;
        pinned_host_cap = 0;
    }
    size_t want = (bytes + (16ULL << 20)) & ~(size_t(4095));
    if (want >= (2ULL << 20)) {
        size_t thp_sz = (want + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
        void* p = nullptr;
        if (::posix_memalign(&p, 2ULL << 20, thp_sz) == 0 && p) {
            ::madvise(p, thp_sz, MADV_HUGEPAGE);
            volatile char* vp = static_cast<volatile char*>(p);
            for (size_t off = 0; off < thp_sz; off += (2ULL << 20)) vp[off] = 0;
            if (cudaHostRegister(p, thp_sz, cudaHostRegisterDefault) == cudaSuccess) {
                {
                    std::lock_guard<std::mutex> lk(g_thp_pin_mu);
                    g_thp_pin_ptrs.insert(p);
                }
                pinned_host_buf = static_cast<uint8_t*>(p);
                pinned_host_cap = thp_sz;
                return pinned_host_buf;
            }
            std::free(p);
        }
    }
    if (cudaMallocHost(&pinned_host_buf, want) == cudaSuccess) {
        pinned_host_cap = want;
        return pinned_host_buf;
    }
    return nullptr;
}

uint8_t* VramLinkArena::alloc_device(size_t bytes, size_t align) {
    if (bytes == 0) return nullptr;
    for (auto& s : slabs) {
        size_t off = align_up(s.used, align);
        if (off + bytes <= s.cap) {
            s.used = off + bytes;
            return s.d_base + off;
        }
    }
    size_t min_sz = align_up(bytes, align);
    size_t cap    = (min_sz > default_slab_bytes) ? min_sz : default_slab_bytes;
    uint8_t* base = nullptr;
    CUDA_CHECK(cudaMalloc(&base, cap));
    slabs.push_back(VramSlab{base, cap, bytes});
    return base;
}

uint8_t* VramLinkArena::append_d2d(const uint8_t* d_src, size_t bytes, size_t align) {
    if (bytes == 0 || !d_src) return nullptr;
    uint8_t* dst = alloc_device(bytes, align);
    CUDA_CHECK(cudaMemcpyAsync(dst, d_src, bytes, cudaMemcpyDeviceToDevice));
    return dst;
}

uint8_t* VramLinkArena::append_h2d(const uint8_t* h_src, size_t bytes, size_t align) {
    if (bytes == 0 || !h_src) return nullptr;
    uint8_t* dst = alloc_device(bytes, align);
    // Synchronous host-buffer transfer guarantees caller may free h_src immediately
    CUDA_CHECK(cudaMemcpy(dst, h_src, bytes, cudaMemcpyHostToDevice));
    return dst;
}

size_t VramLinkArena::total_allocated_bytes() const {
    size_t sum = 0;
    for (const auto& s : slabs) sum += s.cap;
    return sum;
}

size_t VramLinkArena::total_used_bytes() const {
    size_t sum = 0;
    for (const auto& s : slabs) sum += s.used;
    return sum;
}

// ============================================================================
// ArchiveExcludeMatcher
// ============================================================================

void ArchiveExcludeMatcher::clear() {
    exact_rel_paths.clear();
    basenames.clear();
    explicit_basenames.clear();
}

void ArchiveExcludeMatcher::add_source_or_obj(const std::string& path, bool is_explicit) {
    if (path.empty()) return;
    std::string norm = normalize_to_obj_path(path);
    if (norm.empty()) return;
    std::string base = basename_only(norm);
    if (norm.find('/') != std::string::npos) {
        exact_rel_paths.insert(norm);
    } else if (is_explicit) {
        explicit_basenames.insert(base);
    }
    basenames.insert(base);
}

void ArchiveExcludeMatcher::populate(const CliOpts& opt) {
    clear();
    if (opt.auto_dedup_archive_objs) {
        for (const auto& inp : opt.inputs) {
            add_source_or_obj(inp, false);
        }
    }
    for (const auto& spec : opt.exclude_archive_objs) {
        size_t pos = 0;
        while (pos <= spec.size()) {
            size_t comma = spec.find(',', pos);
            std::string tok = (comma == std::string::npos)
                                  ? spec.substr(pos)
                                  : spec.substr(pos, comma - pos);
            if (tok == "auto" || tok == "AutoCompiled") {
                for (const auto& inp : opt.inputs) add_source_or_obj(inp, false);
            } else if (tok.size() > 1 && tok[0] == '@') {
                std::ifstream ifs(tok.substr(1));
                std::string line;
                while (std::getline(ifs, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                        line.pop_back();
                    }
                    if (!line.empty()) add_source_or_obj(line, true);
                }
            } else if (!tok.empty()) {
                add_source_or_obj(tok, true);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
}

bool ArchiveExcludeMatcher::is_excluded(const std::string& member_name) const {
    if (exact_rel_paths.empty() && basenames.empty() && explicit_basenames.empty()) return false;
    std::string norm = normalize_to_obj_path(member_name);
    if (norm.empty()) return false;

    if (norm.find('/') == std::string::npos) {
        return basenames.count(norm) > 0 || explicit_basenames.count(norm) > 0;
    }

    // Member has a directory component (e.g. thin archive "arch/x86/lib/cmdline.o")
    if (exact_rel_paths.count(norm) > 0) return true;
    std::string base = basename_only(norm);
    if (explicit_basenames.count(base) > 0) return true;

    // Check suffix match against compiled paths (e.g. "/abs/linux/arch/x86/lib/cmdline.o" vs "arch/x86/lib/cmdline.o")
    for (const auto& p : exact_rel_paths) {
        if (p.size() > norm.size() &&
            p.compare(p.size() - norm.size(), norm.size(), norm) == 0 &&
            p[p.size() - norm.size() - 1] == '/') {
            return true;
        }
        if (norm.size() > p.size() &&
            norm.compare(norm.size() - p.size(), p.size(), p) == 0 &&
            norm[norm.size() - p.size() - 1] == '/') {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Bridge Helpers & Invocation Spec Builder
// ============================================================================

std::string infer_linux_tree_from_opts(const CliOpts& opt) {
    if (!opt.linux_tree.empty()) return opt.linux_tree;
    if (opt.linker_script.empty()) return "";
    const std::string marker = "/arch/x86/kernel/vmlinux.lds";
    size_t pos = opt.linker_script.find(marker);
    if (pos != std::string::npos) {
        return (pos == 0) ? "/" : opt.linker_script.substr(0, pos);
    }
    if (opt.linker_script == "arch/x86/kernel/vmlinux.lds") return ".";
    return "";
}

bool should_use_gpu_linker(const CliOpts& opt) {
    if (opt.force_host_ld || !opt.use_gpu_ld) return false;
    if (opt.ld_emulation == "elf_i386" || opt.ld_emulation == "i386") return false;
    if (gpucc::experiments::env_flag_enabled("GPUCC_FORCE_HOST_LD")) return false;
    return true;
}

bool build_link_invocation_spec(
    const CliOpts& opt,
    VramLinkArena& arena,
    DaemonLinkCache* link_cache,
    bool resolve_external_to_vram,
    LinkInvocationSpec& out_spec,
    LinkProfile& prof)
{
    auto t0 = Clock::now();
    out_spec = LinkInvocationSpec{};
    out_spec.opt                  = &opt;
    out_spec.arena                = &arena;
    out_spec.link_cache           = link_cache;
    out_spec.output_path          = opt.out_file.empty() ? "a.out" : opt.out_file;
    out_spec.linker_script        = opt.linker_script;
    out_spec.entry_symbol         = opt.entry_symbol;
    out_spec.emit_bzimage         = opt.emit_bzimage;
    out_spec.linux_tree           = infer_linux_tree_from_opts(opt);
    out_spec.build_id             = opt.build_id;
    out_spec.orphan_handling      = opt.orphan_handling;
    out_spec.ld_emulation         = opt.ld_emulation;
    out_spec.gpu_kallsyms         = opt.gpu_kallsyms;
    out_spec.gpu_sorttable        = opt.gpu_sorttable;
    out_spec.nostdlib             = opt.nostdlib;
    out_spec.nolibc               = opt.nolibc;
    out_spec.nodefaultlibs        = opt.nodefaultlibs;
    out_spec.is_static            = opt.is_static;
    out_spec.no_pie               = opt.no_pie;
    out_spec.is_pie               = opt.is_pie;
    out_spec.is_shared            = opt.is_shared;
    out_spec.is_relocatable       = opt.is_relocatable;
    out_spec.is_rdynamic          = opt.is_rdynamic;
    out_spec.is_pthread           = opt.is_pthread;
    out_spec.no_dynamic_linker    = opt.no_dynamic_linker;
    out_spec.no_warn_rwx_segments = opt.no_warn_rwx_segments;
    out_spec.force_host_ld        = opt.force_host_ld;
    out_spec.lib_dirs             = opt.lib_dirs;
    out_spec.z_options            = opt.z_options;
    out_spec.extra_wl_flags       = opt.extra_wl_flags;
    bool any_archive = false;
    for (const auto& item : opt.link_items) {
        if (item.kind == LinkInputKind::ArchiveFile) { any_archive = true; break; }
    }
    if (any_archive || !opt.exclude_archive_objs.empty()) {
        out_spec.exclude_matcher.populate(opt);
    }

    out_spec.resolved_inputs.reserve(opt.link_items.size());
    for (const auto& item : opt.link_items) {
        ResolvedLinkInput r;
        r.kind          = item.kind;
        r.path          = item.value;
        r.tu_index      = item.tu_index;
        r.whole_archive = item.whole_archive;
        r.in_group      = item.in_group;

        if (item.kind == LinkInputKind::CompiledTu) {
            if (item.tu_index < arena.compiled_tu_objs.size()) {
                VramObjDesc d = arena.compiled_tu_objs[item.tu_index];
                d.whole_archive = item.whole_archive;
                r.vram_objs.push_back(std::move(d));
            }
        } else if (resolve_external_to_vram &&
                   (item.kind == LinkInputKind::ObjectFile ||
                    item.kind == LinkInputKind::ArchiveFile)) {
            std::string err;
            if (link_cache) {
                bool hit = false;
                const CachedLinkInput* cached = link_cache->get_or_load(item.value, hit, &err);
                if (!cached) {
                    fprintf(stderr, "gpucc: link error: %s\n", err.c_str());
                    return false;
                }
                r.from_cache      = hit;
                r.is_archive      = cached->is_archive;
                r.is_thin_archive = cached->is_thin_archive;
                if (hit) prof.cache_hits++;
                else prof.cache_misses++;

                if (cached->is_archive) {
                    std::vector<int32_t> old_to_new(cached->members.size(), -1);
                    r.vram_objs.reserve(cached->members.size());
                    for (size_t m = 0; m < cached->members.size(); m++) {
                        const auto& cm = cached->members[m];
                        if (out_spec.exclude_matcher.is_excluded(cm.name)) continue;
                        old_to_new[m] = (int32_t)r.vram_objs.size();
                        VramObjDesc d;
                        d.d_ptr         = cm.d_ptr;
                        d.h_ptr         = cm.h_ptr;
                        d.size          = cm.size;
                        d.tu_index      = UINT32_MAX;
                        d.origin        = 4;
                        d.whole_archive = item.whole_archive;
                        d.is_elf64      = cm.is_elf64;
                        d.name          = item.value + "(" + cm.name + ")";
                        d.obj_basename  = cm.basename;
                        r.vram_objs.push_back(std::move(d));
                    }
                    r.ar_symtab.reserve(cached->ar_symtab.size());
                    for (const auto& s : cached->ar_symtab) {
                        if (s.member_idx < old_to_new.size() && old_to_new[s.member_idx] >= 0) {
                            r.ar_symtab.push_back(ResolvedLinkInput::ArSym{s.name, (uint32_t)old_to_new[s.member_idx]});
                        }
                    }
                } else if (!cached->members.empty()) {
                    const auto& cm = cached->members[0];
                    VramObjDesc d;
                    d.d_ptr         = cm.d_ptr;
                    d.h_ptr         = cm.h_ptr;
                    d.size          = cm.size;
                    d.tu_index      = UINT32_MAX;
                    d.origin        = 3;
                    d.whole_archive = item.whole_archive;
                    d.is_elf64      = cm.is_elf64;
                    d.name          = item.value;
                    d.obj_basename  = cm.basename;
                    r.vram_objs.push_back(std::move(d));
                }
            } else {
                prof.cache_misses++;
                if (!load_external_into_cold_arena(item.value, arena, out_spec.exclude_matcher,
                                                   item.whole_archive, r, &err)) {
                    fprintf(stderr, "gpucc: link error: %s\n", err.c_str());
                    return false;
                }
            }
        }
        if (item.kind == LinkInputKind::ObjectFile || item.kind == LinkInputKind::ArchiveFile) {
            prof.non_c_objs += !r.vram_objs.empty() ? (uint64_t)r.vram_objs.size()
                                                    : ((item.kind == LinkInputKind::ObjectFile) ? 1ULL : 0ULL);
        }
        out_spec.resolved_inputs.push_back(std::move(r));
    }

    // Copy arena telemetry into LinkProfile
    prof.vram_d2d_ms        = arena.vram_d2d_ms;
    prof.hybrid_reup_ms     = arena.hybrid_reup_ms;
    prof.pure_gpu_tus       = arena.pure_gpu_tus;
    prof.hybrid_tus         = arena.hybrid_tus;
    prof.pure_gpu_d2h_bytes = arena.pure_gpu_d2h_bytes;
    prof.hybrid_d2h_bytes   = arena.hybrid_d2h_bytes;
    prof.d2d_bytes          = arena.d2d_bytes;
    prof.h2d_bytes          = arena.h2d_bytes;
    prof.cache_load_ms      = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return true;
}

// ============================================================================
// Host Linker Execution & Pluggable GPU Linker Bridge
// ============================================================================

int run_host_linker_argv(const std::vector<std::string>& args) {
    if (args.empty()) return 1;
    std::vector<std::string> copy = args;
    std::vector<char*> argv_c;
    argv_c.reserve(copy.size() + 1);
    for (auto& s : copy) argv_c.push_back(&s[0]);
    argv_c.push_back(nullptr);

    pid_t pid = ::fork();
    if (pid == 0) {
        ::execvp(argv_c[0], argv_c.data());
        perror("gpucc: failed to invoke linker (cc)");
        _exit(127);
    }
    if (pid > 0) {
        int status = 0;
        ::waitpid(pid, &status, 0);
        return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    }
    perror("gpucc: fork failed");
    return 1;
}

int run_host_linker(
    const std::vector<std::string>& objs,
    const std::vector<std::string>& link_inputs,
    const std::string& exe_out,
    const std::vector<std::string>& link_flags)
{
    std::vector<std::string> args = { "cc" };
    args.reserve(objs.size() + link_inputs.size() + link_flags.size() + 4);
    for (const auto& o : objs) args.push_back(o);
    for (const auto& li : link_inputs) args.push_back(li);
    args.push_back("-o");
    args.push_back(exe_out);
    for (const auto& lf : link_flags) args.push_back(lf);
    return run_host_linker_argv(args);
}

#if GPUCC_HAS_GPU_LINKER

namespace {

bool write_output_file_0755(const std::string& path, const uint8_t* data, size_t len, std::string& err) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0755);
    if (fd < 0) {
        err = "cannot open output file '" + path + "'";
        return false;
    }
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::write(fd, data + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            err = "write failed for '" + path + "'";
            return false;
        }
        done += (size_t)n;
    }
    ::close(fd);
    return true;
}

// Persistent pinned host buffer for single-DMA bulk staging when kernel linker runs
struct PinnedArenaMirror {
    uint8_t* ptr = nullptr;
    size_t   cap = 0;
    bool     is_thp = false;
    void release() {
        if (!ptr) return;
        if (is_thp) {
            cudaHostUnregister(ptr);
            std::free(ptr);
        } else {
            cudaFreeHost(ptr);
        }
        ptr = nullptr;
        cap = 0;
        is_thp = false;
    }
    ~PinnedArenaMirror() { release(); }
    uint8_t* ensure(size_t need) {
        if (need <= cap && ptr) return ptr;
        release();
        size_t alloc_sz = (need + (4ULL << 20) - 1) & ~((4ULL << 20) - 1);
        if (gpucc::exp_i::startup_enabled() && alloc_sz >= (2ULL << 20)) {
            size_t thp_sz = (alloc_sz + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
            void* p = nullptr;
            if (::posix_memalign(&p, 2ULL << 20, thp_sz) == 0 && p) {
                ::madvise(p, thp_sz, MADV_HUGEPAGE);
                volatile char* vp = static_cast<volatile char*>(p);
                for (size_t off = 0; off < thp_sz; off += (2ULL << 20)) vp[off] = 0;
                if (cudaHostRegister(p, thp_sz, cudaHostRegisterDefault) == cudaSuccess) {
                    ptr = static_cast<uint8_t*>(p);
                    cap = thp_sz;
                    is_thp = true;
                    return ptr;
                }
                std::free(p);
            }
        }
        if (cudaMallocHost(&ptr, alloc_sz) == cudaSuccess) {
            cap = alloc_sz;
            is_thp = false;
            return ptr;
        }
        return nullptr;
    }
};

void detect_strip_flags(const LinkInvocationSpec& spec, bool& strip_all, bool& strip_debug) {
    strip_all   = false;
    strip_debug = false;
    auto check_tok = [&](const std::string& f) {
        if (f == "-s" || f == "--strip-all" || f == "-Wl,-s" || f == "-Wl,--strip-all") {
            strip_all = true;
        } else if (f == "-S" || f == "--strip-debug" || f == "-Wl,-S" || f == "-Wl,--strip-debug") {
            strip_debug = true;
        }
    };
    for (const auto& f : spec.extra_wl_flags) check_tok(f);
    if (spec.opt) {
        for (const auto& f : spec.opt->link_flags) check_tok(f);
    }
}

int run_gpu_userspace_link_impl(LinkInvocationSpec& spec, LinkProfile& /*prof*/) {
    using namespace gpu_linker;
    GpuLinkRequest req;
    req.output_path    = spec.output_path;
    if (!spec.entry_symbol.empty()) {
        req.entry_symbol   = spec.entry_symbol;
        req.entry_explicit = true;
    }
    req.library_paths  = spec.lib_dirs;
    req.is_static      = spec.is_static;
    req.nostdlib       = spec.nostdlib || spec.nolibc;
    req.nodefaultlibs  = spec.nodefaultlibs;
    req.relocatable    = spec.is_relocatable;
    req.is_shared      = spec.is_shared && !spec.is_relocatable;
    req.is_pie         = spec.is_pie && !spec.no_pie && !spec.is_static && !spec.is_shared && !spec.is_relocatable;
    req.export_dynamic = spec.is_rdynamic;
    detect_strip_flags(spec, req.strip_all, req.strip_debug);
    if (req.strip_all) req.emit_symtab = false;

    for (const auto& z : spec.z_options) {
        if (z == "defs") req.no_undefined = true;
        else if (z == "undefs") req.no_undefined = false;
    }

    if (spec.opt) {
        if (!spec.opt->soname.empty()) req.soname = spec.opt->soname;
        for (const auto& rp : spec.opt->rpaths) req.rpaths.push_back(rp);
        for (const auto& rpl : spec.opt->rpath_links) req.rpath_links.push_back(rpl);
        if (spec.opt->bsymbolic) req.bsymbolic = true;
        if (spec.opt->bsymbolic_functions) req.bsymbolic_functions = true;
        if (spec.opt->no_undefined) req.no_undefined = true;
        if (spec.opt->disable_new_dtags) req.use_dt_rpath = true;
        if (spec.opt->strip_all) { req.strip_all = true; req.emit_symtab = false; }
        if (spec.opt->strip_debug) req.strip_debug = true;
    }

    // Parse extra -Wl,... linker flags (comma-split by cli.cpp)
    bool soname_stolen_as_shared_lib = false;
    for (size_t i = 0; i < spec.extra_wl_flags.size(); i++) {
        const std::string& w = spec.extra_wl_flags[i];
        auto has_next = [&]() -> bool { return i + 1 < spec.extra_wl_flags.size(); };
        if (w == "-soname" || w == "--soname" || w == "-h") {
            if (has_next() && !spec.extra_wl_flags[i + 1].empty() && spec.extra_wl_flags[i + 1][0] != '-') {
                req.soname = spec.extra_wl_flags[++i];
            } else {
                // cli.cpp routes comma-split *.so* tokens inside -Wl,-soname,libfoo.so.1 into link_items(SharedLib).
                soname_stolen_as_shared_lib = true;
            }
        } else if (w.rfind("-soname=", 0) == 0) {
            req.soname = w.substr(8);
        } else if (w.rfind("--soname=", 0) == 0) {
            req.soname = w.substr(9);
        } else if (w.size() > 2 && w[0] == '-' && w[1] == 'h') {
            req.soname = w.substr(2);
        } else if ((w == "-rpath-link" || w == "--rpath-link") && has_next()) {
            req.rpath_links.push_back(spec.extra_wl_flags[++i]);
        } else if (w.rfind("-rpath-link=", 0) == 0) {
            req.rpath_links.push_back(w.substr(12));
        } else if (w.rfind("--rpath-link=", 0) == 0) {
            req.rpath_links.push_back(w.substr(13));
        } else if ((w == "-rpath" || w == "--rpath" || w == "-R") && has_next()) {
            req.rpaths.push_back(spec.extra_wl_flags[++i]);
        } else if (w.rfind("-rpath=", 0) == 0) {
            req.rpaths.push_back(w.substr(7));
        } else if (w.rfind("--rpath=", 0) == 0) {
            req.rpaths.push_back(w.substr(8));
        } else if (w.size() > 2 && w[0] == '-' && w[1] == 'R') {
            req.rpaths.push_back(w.substr(2));
        } else if (w == "-E" || w == "--export-dynamic" || w == "-export-dynamic") {
            req.export_dynamic = true;
        } else if (w == "-Bsymbolic") {
            req.bsymbolic = true;
        } else if (w == "-Bsymbolic-functions") {
            req.bsymbolic_functions = true;
        } else if (w == "--enable-new-dtags") {
            req.use_dt_rpath = false;
        } else if (w == "--disable-new-dtags") {
            req.use_dt_rpath = true;
        } else if (w == "--no-undefined") {
            req.no_undefined = true;
        } else if (w == "--allow-shlib-undefined") {
            req.no_undefined = false;
        } else if ((w == "-u" || w == "--undefined") && has_next()) {
            req.undef_syms.push_back(spec.extra_wl_flags[++i]);
        } else if (w.rfind("--undefined=", 0) == 0) {
            req.undef_syms.push_back(w.substr(12));
        } else if ((w == "-dynamic-linker" || w == "--dynamic-linker") && has_next()) {
            req.dynamic_linker = spec.extra_wl_flags[++i];
        } else if (w.rfind("--dynamic-linker=", 0) == 0) {
            req.dynamic_linker = w.substr(17);
        } else if (w == "--no-relax") {
            req.relax_got = false;
        }
    }

    // Reconstruct exact positional --as-needed / --no-as-needed per -l<lib> from opt->link_flags!
    std::vector<bool> lib_flag_as_needed;
    bool trailing_as_needed = false;
    if (spec.opt) {
        bool cur_as_needed = false;
        for (const auto& lf : spec.opt->link_flags) {
            if (lf == "-Wl,--as-needed" || lf == "--as-needed") {
                cur_as_needed = true;
            } else if (lf == "-Wl,--no-as-needed" || lf == "--no-as-needed") {
                cur_as_needed = false;
            } else if (lf.size() > 2 && lf[0] == '-' && lf[1] == 'l') {
                lib_flag_as_needed.push_back(cur_as_needed);
            }
        }
        trailing_as_needed = cur_as_needed;
    }

    auto add_vram_obj = [&](const VramObjDesc& d) {
        uint32_t idx = (uint32_t)req.in_mem_objs.size();
        GpuLinkInputObj mo;
        mo.name        = d.name;
        mo.d_elf_bytes = d.d_ptr;
        mo.h_elf_bytes = nullptr;
        mo.size        = d.size;
        req.in_mem_objs.push_back(std::move(mo));

        GpuLinkArg arg;
        arg.kind        = GpuLinkArg::OBJ_MEM;
        arg.mem_obj_idx = idx;
        req.args.push_back(std::move(arg));
    };

    // Recover soname if cli.cpp placed the *.so* argument of -Wl,-soname,<name> into resolved_inputs(SharedLib)
    size_t skip_soname_input_idx = SIZE_MAX;
    if (soname_stolen_as_shared_lib && req.soname.empty()) {
        for (size_t idx = 0; idx < spec.resolved_inputs.size(); idx++) {
            const auto& item = spec.resolved_inputs[idx];
            if (item.kind == LinkInputKind::SharedLib && ::access(item.path.c_str(), F_OK) != 0) {
                req.soname = item.path;
                skip_soname_input_idx = idx;
                break;
            }
        }
        if (skip_soname_input_idx == SIZE_MAX) {
            for (size_t idx = 0; idx < spec.resolved_inputs.size(); idx++) {
                const auto& item = spec.resolved_inputs[idx];
                if (item.kind == LinkInputKind::SharedLib && item.path.find('/') == std::string::npos) {
                    req.soname = item.path;
                    skip_soname_input_idx = idx;
                    break;
                }
            }
        }
    }

    size_t lib_flag_cursor = 0;
    bool emitted_as_needed = false;
    auto set_as_needed = [&](bool want) {
        if (want != emitted_as_needed) {
            req.args.push_back(GpuLinkArg{
                want ? GpuLinkArg::AS_NEEDED_ON : GpuLinkArg::AS_NEEDED_OFF, "", 0
            });
            emitted_as_needed = want;
        }
    };

    for (size_t item_idx = 0; item_idx < spec.resolved_inputs.size(); item_idx++) {
        if (item_idx == skip_soname_input_idx) continue;
        const auto& item = spec.resolved_inputs[item_idx];
        switch (item.kind) {
            case LinkInputKind::CompiledTu:
                for (const auto& d : item.vram_objs) {
                    if (d.d_ptr && d.size > 0) add_vram_obj(d);
                }
                break;
            case LinkInputKind::ObjectFile:
                if (!item.vram_objs.empty() &&
                    item.vram_objs[0].d_ptr != nullptr &&
                    item.vram_objs[0].size >= sizeof(elf64::Ehdr) &&
                    item.vram_objs[0].is_elf64) {
                    add_vram_obj(item.vram_objs[0]);
                } else {
                    req.args.push_back(GpuLinkArg{GpuLinkArg::FILE_PATH, item.path, 0});
                }
                break;
            case LinkInputKind::ArchiveFile:
                if (item.whole_archive && !item.vram_objs.empty()) {
                    for (const auto& d : item.vram_objs) {
                        if (d.d_ptr && d.size > 0 && d.is_elf64) add_vram_obj(d);
                    }
                } else {
                    req.args.push_back(GpuLinkArg{GpuLinkArg::FILE_PATH, item.path, 0});
                }
                break;
            case LinkInputKind::SharedLib:
                req.args.push_back(GpuLinkArg{GpuLinkArg::FILE_PATH, item.path, 0});
                break;
            case LinkInputKind::LibraryFlag: {
                bool want_an = (lib_flag_cursor < lib_flag_as_needed.size())
                                   ? lib_flag_as_needed[lib_flag_cursor]
                                   : false;
                lib_flag_cursor++;
                set_as_needed(want_an);
                req.args.push_back(GpuLinkArg{GpuLinkArg::LIB_NAME, item.path, 0});
                break;
            }
            case LinkInputKind::WholeArchive:
                req.args.push_back(GpuLinkArg{GpuLinkArg::WHOLE_ARCHIVE_ON, "", 0});
                break;
            case LinkInputKind::NoWholeArchive:
                req.args.push_back(GpuLinkArg{GpuLinkArg::WHOLE_ARCHIVE_OFF, "", 0});
                break;
            case LinkInputKind::StartGroup:
                req.args.push_back(GpuLinkArg{GpuLinkArg::START_GROUP, "", 0});
                break;
            case LinkInputKind::EndGroup:
                req.args.push_back(GpuLinkArg{GpuLinkArg::END_GROUP, "", 0});
                break;
        }
    }

    set_as_needed(trailing_as_needed);
    if (emitted_as_needed) set_as_needed(false);

    if (spec.is_pthread && !req.nostdlib && !req.nodefaultlibs && !req.relocatable) {
        req.args.push_back(GpuLinkArg{GpuLinkArg::LIB_NAME, "pthread", 0});
    }

    GpuLinkResult res;
    bool ok = gpu_link_elf64(req, res);
    for (const auto& dg : res.diagnostics) {
        if (dg.level == GpuLinkDiag::ERROR || dg.level == GpuLinkDiag::WARNING) {
            fprintf(stderr, "gpucc: link %s: %s\n",
                    dg.level == GpuLinkDiag::ERROR ? "error" : "warning",
                    dg.message.c_str());
        }
    }
    return ok ? 0 : 1;
}

int run_gpu_kernel_link_impl(LinkInvocationSpec& spec, LinkProfile& prof) {
    using namespace gpucc::klink;
    static PinnedArenaMirror s_pin_mirror;

    KernelLinkOptions opts;
    opts.lds_path        = spec.linker_script;
    opts.is_pie          = spec.is_pie;
    opts.build_id_sha1   = (!spec.build_id.empty() && spec.build_id != "none");
    opts.enable_kallsyms = spec.gpu_kallsyms;
    opts.enable_sorttable = spec.gpu_sorttable;
    bool is_linux_vmlinux = spec.gpu_kallsyms || !spec.emit_bzimage.empty() ||
                            (spec.linker_script.find("vmlinux.lds") != std::string::npos);
    opts.max_page_size   = is_linux_vmlinux ? 0x200000ULL : 0x1000ULL;
    opts.emit_symtab     = !is_linux_vmlinux;
    detect_strip_flags(spec, opts.strip_all, opts.strip_debug);
    if (spec.opt) {
        if (spec.opt->strip_all) opts.strip_all = true;
        if (spec.opt->strip_debug) opts.strip_debug = true;
    }
    if (opts.strip_all) opts.emit_symtab = false;
    opts.reuse_pinned_out = true;
    const bool use_gpu_bz = !spec.emit_bzimage.empty() && !gpucc::experiments::env_flag_enabled("GPUCC_NO_GPU_BZIMAGE");
    const bool want_writev = use_gpu_bz && !spec.output_path.empty() && !spec.linux_tree.empty() &&
                             gpucc_experiment_enabled("writev");
    opts.keep_vmlinux_in_vram = use_gpu_bz;
    opts.skip_host_vmlinux_d2h = want_writev;
    if (!spec.emit_bzimage.empty() && !use_gpu_bz) {
        prof.fallbacks.emplace_back("cpu_bzimage");
    }

    for (const auto& z : spec.z_options) {
        if (z.rfind("max-page-size=", 0) == 0) {
            uint64_t mps = strtoull(z.c_str() + 14, nullptr, 0);
            if (mps > 0 && (mps & (mps - 1)) == 0) opts.max_page_size = mps;
        }
    }

    auto tk0 = Clock::now();
    const bool tr_g = (getenv("GPUCC_TRACE_G") != nullptr);
    const bool views_on = gpucc_exp_views_enabled();
    const bool verify_views = gpucc_views_verify_enabled();
    const bool exp_replay = (spec.replay_cache != nullptr) && spec.opt && gpucc::replay::is_replay_enabled();
    const bool exp_patch  = gpucc::replay::is_patch_enabled();
    const bool has_debug_compile = (spec.opt != nullptr) && cf_has_debug(spec.opt->compile_flags);
    const bool direct_views_no_data = views_on && !verify_views && !exp_replay && !exp_patch && !has_debug_compile;
    // Bulk DMA any active VramLinkArena slabs once into persistent pinned host buffer.
    // Under GPUCC_EXPERIMENTS=views (non-verify, non-replay/patch), skip any slab whose objects all have
    // a direct VramObjView or host pointer — eliminating ~44 MB of redundant slab D2H!
    struct SlabMap {
        uintptr_t d_base = 0;
        size_t    used   = 0;
        uint8_t*  h_base = nullptr;
    };
    std::vector<SlabMap> slab_maps;
    std::vector<std::vector<uint8_t>> fallback_host_slabs;
    size_t slab_d2h_bytes = 0;
    size_t slab_count = 0;
    auto tslab0 = Clock::now();
    if (spec.arena && !spec.arena->slabs.empty()) {
        std::vector<uint8_t> need_slab(spec.arena->slabs.size(), direct_views_no_data ? 0u : 1u);
        if (direct_views_no_data) {
            for (const auto& item : spec.resolved_inputs) {
                for (const auto& d : item.vram_objs) {
                    if (d.view && d.view->valid) continue;
                    if (d.h_ptr || !d.d_ptr || d.size == 0) continue;
                    uintptr_t p = reinterpret_cast<uintptr_t>(d.d_ptr);
                    for (size_t si = 0; si < spec.arena->slabs.size(); ++si) {
                        const auto& s = spec.arena->slabs[si];
                        if (s.used == 0 || !s.d_base) continue;
                        uintptr_t sb = reinterpret_cast<uintptr_t>(s.d_base);
                        if (p >= sb && (p - sb) + d.size <= s.used) {
                            need_slab[si] = 1u;
                            break;
                        }
                    }
                }
            }
        }
        size_t tot_used = 0;
        for (size_t si = 0; si < spec.arena->slabs.size(); ++si) {
            if (need_slab[si]) tot_used += align_up(spec.arena->slabs[si].used, 16);
        }
        auto t_pin0 = Clock::now();
        uint8_t* pin_base = (tot_used > 0) ? s_pin_mirror.ensure(tot_used) : nullptr;
        if (gpucc::strace::enabled() && tot_used > 0) {
            gpucc::strace::log("klink.s_pin_mirror_ensure",
                std::chrono::duration<double, std::milli>(Clock::now() - t_pin0).count(),
                "mb=%.2f", tot_used / 1048576.0);
        }
        size_t cur_off = 0;
        slab_maps.reserve(spec.arena->slabs.size());
        for (size_t si = 0; si < spec.arena->slabs.size(); ++si) {
            const auto& s = spec.arena->slabs[si];
            if (!need_slab[si] || s.used == 0 || !s.d_base) continue;
            uint8_t* h_dst = nullptr;
            if (pin_base) {
                h_dst = pin_base + cur_off;
                cur_off += align_up(s.used, 16);
            } else {
                fallback_host_slabs.emplace_back(s.used);
                h_dst = fallback_host_slabs.back().data();
            }
            CUDA_CHECK(cudaMemcpy(h_dst, s.d_base, s.used, cudaMemcpyDeviceToHost));
            slab_d2h_bytes += s.used;
            slab_count++;
            slab_maps.push_back(SlabMap{reinterpret_cast<uintptr_t>(s.d_base), s.used, h_dst});
        }
    }
    auto tslab1 = Clock::now();

    std::vector<std::vector<uint8_t>> extra_owned;
    size_t extra_d2h_objs = 0, extra_d2h_bytes = 0;
    auto resolve_host_ptr = [&](const VramObjDesc& d) -> const uint8_t* {
        if (d.h_ptr) return d.h_ptr;
        if (!d.d_ptr || d.size == 0) return nullptr;
        uintptr_t p = reinterpret_cast<uintptr_t>(d.d_ptr);
        for (const auto& sm : slab_maps) {
            if (p >= sm.d_base && (p - sm.d_base) + d.size <= sm.used) {
                return sm.h_base + (p - sm.d_base);
            }
        }
        extra_owned.emplace_back(d.size);
        CUDA_CHECK(cudaMemcpy(extra_owned.back().data(), d.d_ptr, d.size, cudaMemcpyDeviceToHost));
        extra_d2h_objs++;
        extra_d2h_bytes += d.size;
        return extra_owned.back().data();
    };

    uint64_t b2_pure_n = 0, b2_pure_b = 0, b2_hyb_n = 0, b2_hyb_b = 0, b2_ext_n = 0, b2_ext_b = 0;
    uint64_t b2_has_dptr_n = 0, b2_has_dptr_b = 0, b2_host_only_n = 0, b2_host_only_b = 0, b2_view_n = 0;
    auto note_b2 = [&](const VramObjDesc& d, bool used_view) {
        if (!tr_g) return;
        if (used_view) b2_view_n++;
        if (d.origin == 0u) { b2_pure_n++; b2_pure_b += d.size; }
        else if (d.origin == 1u || d.origin == 2u) { b2_hyb_n++; b2_hyb_b += d.size; }
        else { b2_ext_n++; b2_ext_b += d.size; }
        if (d.d_ptr || used_view) { b2_has_dptr_n++; b2_has_dptr_b += d.size; }
        else { b2_host_only_n++; b2_host_only_b += d.size; }
    };

    const std::vector<gpucc::tucache::TuSlabRange> tu_slab_ranges =
        views_on ? gpucc::tucache::snapshot_slab_ranges() : std::vector<gpucc::tucache::TuSlabRange>{};

    auto push_vram_mem_obj = [&](const VramObjDesc& d, bool whole_ar, int grp_id) {
        if (direct_views_no_data && d.view && d.view->valid) {
            note_b2(d, true);
            opts.memory_objects.push_back(MemoryObject{
                d.name, nullptr, d.size, whole_ar, grp_id, nullptr, d.view, d.view->view_id, true
            });
            return;
        }
        const uint8_t* hp = resolve_host_ptr(d);
        if (!hp || d.size == 0) return;
        const VramObjView* vptr = (verify_views && d.view && d.view->valid) ? d.view : nullptr;
        uint64_t imm_id = 0;
        bool is_trans = false;
        if (views_on) {
            if (d.origin <= 2u) {
                imm_id = gpucc::tucache::lookup_immutable_id(tu_slab_ranges, hp);
                if (imm_id == 0u) is_trans = true;
            }
        }
        note_b2(d, vptr != nullptr);
        opts.memory_objects.push_back(MemoryObject{
            d.name, hp, d.size, whole_ar, grp_id, d.d_ptr, vptr, imm_id, is_trans
        });
    };

    int cur_group = -1;
    int next_group = 0;
    for (const auto& item : spec.resolved_inputs) {
        switch (item.kind) {
            case LinkInputKind::StartGroup:
                cur_group = next_group++;
                break;
            case LinkInputKind::EndGroup:
                cur_group = -1;
                break;
            case LinkInputKind::CompiledTu:
            case LinkInputKind::ObjectFile:
                for (const auto& d : item.vram_objs) {
                    // Standalone .c/.o inputs are always unconditionally included in GNU ld
                    push_vram_mem_obj(d, true, -1);
                }
                break;
            case LinkInputKind::ArchiveFile:
                for (const auto& d : item.vram_objs) {
                    push_vram_mem_obj(d, item.whole_archive, item.in_group ? cur_group : -1);
                }
                break;
            default:
                break;
        }
    }

    auto tk1 = Clock::now();
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("klink.prep_done",
            std::chrono::duration<double, std::milli>(tk1 - tk0).count(),
            "objs=%zu", opts.memory_objects.size());
    }
    if (tr_g) {
        double slab_ms = std::chrono::duration<double, std::milli>(tslab1 - tslab0).count();
        double prep_ms = std::chrono::duration<double, std::milli>(tk1 - tk0).count();
        fprintf(stderr,
            "[TRACE-G-B2] slabs=%zu slab_d2h_B=%zu slab_d2h_ms=%.3f | extra_d2h=%zu(%zuB) | prep_total_ms=%.3f | objs=%zu views=%llu [pure=%llu(%lluB) hyb=%llu(%lluB) ext=%llu(%lluB)] [has_dptr=%llu(%lluB) host_only=%llu(%lluB)]\n",
            slab_count, slab_d2h_bytes, slab_ms, extra_d2h_objs, extra_d2h_bytes, prep_ms,
            opts.memory_objects.size(), (unsigned long long)b2_view_n,
            (unsigned long long)b2_pure_n, (unsigned long long)b2_pure_b,
            (unsigned long long)b2_hyb_n, (unsigned long long)b2_hyb_b,
            (unsigned long long)b2_ext_n, (unsigned long long)b2_ext_b,
            (unsigned long long)b2_has_dptr_n, (unsigned long long)b2_has_dptr_b,
            (unsigned long long)b2_host_only_n, (unsigned long long)b2_host_only_b);
        fflush(stderr);
    }

    // Compute Post-Compile Link Identity Key when `replay` is enabled
    gpucc::replay::Digest256 post_key{};
    bool have_post_key = false;
    if (exp_replay) {
        std::string rerr;
        gpucc::replay::Sha256Hasher h;
        h.update_str("POST-COMPILE-KLINK-V1");
        if (spec.replay_cache->hash_common_link_identity(*spec.opt, spec.linux_tree, !spec.emit_bzimage.empty(), h, rerr)) {
            h.update_u64(opts.max_page_size);
            h.update_bool(opts.is_pie);
            h.update_bool(opts.build_id_sha1);
            h.update_bool(opts.enable_kallsyms);
            h.update_bool(opts.enable_sorttable);
            h.update_bool(opts.emit_symtab);
            h.update_bool(opts.strip_debug);
            h.update_bool(opts.strip_all);
            const size_t nmo = opts.memory_objects.size();
            h.update_u64((uint64_t)nmo);
            std::vector<std::pair<uint64_t, uint64_t>> mo_hashes(nmo, {0, 0});
            FastThreadPool::instance().parallel_for(nmo, opts.num_threads, [&](size_t b, size_t e, int) {
                for (size_t i = b; i < e; ++i) {
                    const auto& mo = opts.memory_objects[i];
                    if (mo.data && mo.size > 0) {
                        klink_hash_bytes_128(mo.data, mo.size, mo_hashes[i].first, mo_hashes[i].second);
                    }
                }
            });
            for (size_t i = 0; i < nmo; ++i) {
                const auto& mo = opts.memory_objects[i];
                h.update_str(mo.name);
                h.update_bool(mo.whole_archive);
                h.update_u32((uint32_t)(mo.whole_archive ? -1 : mo.group_id));
                h.update_u64((uint64_t)mo.size);
                h.update_u64(mo_hashes[i].first);
                h.update_u64(mo_hashes[i].second);
            }
            post_key = h.finish();
            have_post_key = true;

            double pub_ms = 0.0;
            uint64_t cloned = 0, copied = 0;
            int rrc = spec.replay_cache->try_post_compile_replay(
                post_key, spec.output_path, spec.emit_bzimage, pub_ms, cloned, copied, rerr);
            if (rrc == 1) {
                prof.link_mode = "replay";
                prof.link_executions = 0;
                if (spec.post_replay_key_out) *spec.post_replay_key_out = post_key;
                if (spec.post_replay_stored_out) *spec.post_replay_stored_out = true;
                if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-REPLAY] POST-COMPILE HIT pub=%.2fms cloned=%lluB copied=%lluB\n",
                            pub_ms, (unsigned long long)cloned, (unsigned long long)copied);
                    fflush(stderr);
                }
                return 0;
            }
            if (rrc < 0) {
                fprintf(stderr, "gpucc: link error: %s\n", rerr.c_str());
                return 1;
            }
        }
    }

    // Try Persistent Incremental Kernel Linker (`GPUCC_EXPERIMENTS=manifest,patch`)
    if (exp_patch) {
        IncrementalPatchReport prep{};
        std::string perr;
        PatchOutcome pout = IncrementalLinkCache::instance().try_patch_and_publish(
            opts, spec.output_path, spec.linux_tree, spec.emit_bzimage, prep, perr);
        if (pout == PatchOutcome::Patched) {
            prof.link_mode = "patch";
            prof.link_executions = 1;
            if (exp_replay && have_post_key) {
                std::string serr;
                if (spec.replay_cache->store_completed_pair(
                        post_key, nullptr, nullptr, 0,
                        spec.output_path, nullptr, 0,
                        spec.emit_bzimage, nullptr, 0,
                        spec.stat_total_tus, spec.stat_total_tokens,
                        spec.stat_total_funcs, spec.stat_total_code_bytes, serr)) {
                    if (spec.post_replay_key_out) *spec.post_replay_key_out = post_key;
                    if (spec.post_replay_stored_out) *spec.post_replay_stored_out = true;
                }
            }
            if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
                fprintf(stderr, "[TRACE-PATCH] HIT dirty_objs=%u dirty_secs=%u relocs=%u patched=%lluB crc_blks=%u cloned=%lluB copied=%lluB | detect=%.2fms patch=%.2fms pub=%.2fms total=%.2fms\n",
                        prep.dirty_objs, prep.dirty_sections, prep.relocs_applied,
                        (unsigned long long)prep.bytes_patched, prep.crc_blocks_rebuilt,
                        (unsigned long long)prep.bytes_cloned, (unsigned long long)prep.bytes_copied,
                        prep.detect_ms, prep.patch_ms, prep.publish_ms, prep.total_ms);
                fflush(stderr);
            }
            return 0;
        }
        if (pout == PatchOutcome::LinkError) {
            fprintf(stderr, "gpucc: link error: %s\n", perr.c_str());
            return 1;
        }
        if (!prep.fallback_reason.empty()) {
            prof.fallbacks.push_back(std::string("patch:") + prep.fallback_reason);
        }
        if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
            fprintf(stderr, "[TRACE-PATCH] FALLBACK reason=%s dirty_objs=%u (%.2fms)\n",
                    prep.fallback_reason.c_str(), prep.dirty_objs, prep.total_ms);
            fflush(stderr);
        }
    }

    IncrementalLinkPlan captured_plan;
    if (exp_patch) {
        opts.capture_plan_out = &captured_plan;
    }
    KernelLinkResult res;
    std::string err;
    if (!gpu_kernel_link(opts, res, err)) {
        fprintf(stderr, "gpucc: link error: %s\n", err.c_str());
        return 1;
    }
    auto tk2 = Clock::now();
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("klink.gpu_kernel_link_done",
            std::chrono::duration<double, std::milli>(tk2 - tk1).count(),
            "parse=%.2f layout=%.2f h2d=%.2f gpu=%.2f ks=%.2f sort=%.2f",
            res.timings.parse_ms, res.timings.layout_ms, res.timings.stage_h2d_ms,
            res.timings.gpu_reloc_ms, res.timings.gpu_kallsyms_ms, res.timings.gpu_sorttable_ms);
    }

    std::thread vmlinux_write_thr;
    bool vmlinux_write_ok = true;
    std::string vmlinux_write_err;
    auto start_vmlinux_write_async = [&]() {
        if (spec.output_path.empty()) return;
        const uint8_t* eptr = res.elf_ptr;
        size_t esz = res.elf_size;
        if (!eptr && esz > 0) {
            vmlinux_write_ok = false;
            vmlinux_write_err = "internal error: attempted host vmlinux write with unmaterialized elf_ptr";
            return;
        }
        std::string opath = spec.output_path;
        vmlinux_write_thr = std::thread([eptr, esz, opath, &vmlinux_write_ok, &vmlinux_write_err]() {
            vmlinux_write_ok = write_output_file_0755(opath, eptr, esz, vmlinux_write_err);
        });
    };

    uint64_t bz_d2h_bytes = 0;

    BzImagePackedLayout bz_layout;
    bool have_bz_layout = false;
    if (spec.emit_bzimage.empty()) {
        if (!spec.output_path.empty()) {
            if (res.host_elf_state != HostElfState::Ready) {
                if (!materialize_vmlinux_to_host(res, err)) {
                    fprintf(stderr, "gpucc: link error: %s\n", err.c_str());
                    return 1;
                }
            }
            if (!write_output_file_0755(spec.output_path, res.elf_ptr, res.elf_size, err)) {
                fprintf(stderr, "gpucc: link error: %s\n", err.c_str());
                return 1;
            }
        }
    } else {
        if (spec.linux_tree.empty()) {
            fprintf(stderr, "gpucc: link error: --emit-bzimage requires --linux-tree <dir> or -T <tree>/arch/x86/kernel/vmlinux.lds\n");
            return 1;
        }
        if (!spec.output_path.empty() && res.host_elf_state == HostElfState::Ready) {
            // Overlap 42 MB vmlinux disk write with in-memory bzImage build + write!
            start_vmlinux_write_async();
        }

        BzImageVmlinuxInfo vo;
        auto get_sym = [&](const char* nm) -> uint64_t {
            auto it = res.symbols.find(nm);
            return (it != res.symbols.end()) ? it->second : 0;
        };
        vo.vo_text         = get_sym("_text");
        vo.vo_start_rodata = get_sym("__start_rodata");
        vo.vo_bss_start    = get_sym("__bss_start");
        vo.vo_end          = get_sym("_end");

        BzImageTimings bzt{};
        bool bz_ok = false;
        BzImagePackedLayout* bz_layout_ptr = exp_patch ? &bz_layout : nullptr;
        if (use_gpu_bz && res.d_elf_ptr != nullptr) {
            bool gpu_fallback_recommended = false;
            if (res.host_elf_state == HostElfState::VramOnly) {
                // Single-D2H stored-DEFLATE writev path: both bzImage and vmlinux written from h_bz!
                bz_ok = build_linux_bzimage_from_vram(
                    res.d_elf_ptr, res.elf_size, vo, spec.linux_tree, spec.emit_bzimage,
                    false, std::function<void()>(), &bzt, err, 0,
                    spec.output_path, &gpu_fallback_recommended, bz_layout_ptr, exp_patch);
            } else {
                const bool async_d2h = (res.host_elf_state == HostElfState::AsyncD2hPending);
                bz_ok = build_linux_bzimage_from_vram(
                    res.d_elf_ptr, res.elf_size, vo, spec.linux_tree, spec.emit_bzimage,
                    async_d2h,
                    async_d2h ? std::function<void()>(start_vmlinux_write_async) : std::function<void()>(),
                    &bzt, err, 0, std::string(), &gpu_fallback_recommended, bz_layout_ptr, exp_patch);
            }
            if (bz_ok) {
                bz_d2h_bytes = bzt.bz_d2h_bytes;
            } else if (gpu_fallback_recommended) {
                // Safe fallback to CPU bzImage: materialize d_out_img -> host synchronously first!
                std::string mat_err;
                if (!materialize_vmlinux_to_host(res, mat_err)) {
                    if (vmlinux_write_thr.joinable()) vmlinux_write_thr.join();
                    fprintf(stderr, "gpucc: bzImage fallback error: %s\n", mat_err.c_str());
                    return 1;
                }
                if (!spec.output_path.empty() && !vmlinux_write_thr.joinable()) {
                    start_vmlinux_write_async();
                }
                err.clear();
                bz_ok = build_linux_bzimage(res.elf_ptr, res.elf_size, vo, spec.linux_tree,
                                            spec.emit_bzimage, &bzt, err, 0, bz_layout_ptr, exp_patch);
            }
        } else {
            if (res.host_elf_state != HostElfState::Ready) {
                if (!materialize_vmlinux_to_host(res, err)) {
                    fprintf(stderr, "gpucc: link error: %s\n", err.c_str());
                    return 1;
                }
                if (!spec.output_path.empty() && !vmlinux_write_thr.joinable()) {
                    start_vmlinux_write_async();
                }
            }
            bz_ok = build_linux_bzimage(res.elf_ptr, res.elf_size, vo, spec.linux_tree,
                                        spec.emit_bzimage, &bzt, err, 0, bz_layout_ptr, exp_patch);
        }
        if (!bz_ok) {
            if (vmlinux_write_thr.joinable()) vmlinux_write_thr.join();
            fprintf(stderr, "gpucc: bzImage error: %s\n", err.c_str());
            return 1;
        }
        have_bz_layout = exp_patch;
        prof.bzimage_ms = bzt.total_ms;
    }

    if (vmlinux_write_thr.joinable()) {
        vmlinux_write_thr.join();
        if (!vmlinux_write_ok) {
            fprintf(stderr, "gpucc: link error: %s\n", vmlinux_write_err.c_str());
            return 1;
        }
    }

    // Retain immutable completed artifacts / incremental link plan ONLY AFTER BOTH OUTPUTS SUCCEEDED!
    const uint8_t* h_vml_ptr = (res.host_elf_state == HostElfState::Ready) ? res.elf_ptr : nullptr;
    const size_t   h_vml_sz  = h_vml_ptr ? res.elf_size : 0;
    if (exp_patch && captured_plan.valid) {
        IncrementalLinkCache::instance().store_full_plan(
            std::move(captured_plan), spec.output_path, h_vml_ptr, h_vml_sz,
            spec.emit_bzimage, have_bz_layout ? &bz_layout : nullptr);
    }
    if (exp_replay && have_post_key) {
        std::string serr;
        if (spec.replay_cache->store_completed_pair(
                post_key, nullptr, nullptr, 0,
                spec.output_path, h_vml_ptr, h_vml_sz,
                spec.emit_bzimage,
                (have_bz_layout && !bz_layout.bz_bytes.empty()) ? bz_layout.bz_bytes.data() : nullptr,
                (have_bz_layout && !bz_layout.bz_bytes.empty()) ? bz_layout.bz_bytes.size() : 0,
                spec.stat_total_tus, spec.stat_total_tokens,
                spec.stat_total_funcs, spec.stat_total_code_bytes, serr)) {
            if (spec.post_replay_key_out) *spec.post_replay_key_out = post_key;
            if (spec.post_replay_stored_out) *spec.post_replay_stored_out = true;
        }
    }
    auto tk3 = Clock::now();
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("klink.write_and_bzimage_done",
            std::chrono::duration<double, std::milli>(tk3 - tk2).count(),
            "bz=%.2f", prof.bzimage_ms);
    }
    if (gpucc::experiments::env_flag_enabled("GPUCC_TRACE")) {
        double prep_ms = std::chrono::duration<double, std::milli>(tk1 - tk0).count();
        double kld_ms  = std::chrono::duration<double, std::milli>(tk2 - tk1).count();
        double out_ms  = std::chrono::duration<double, std::milli>(tk3 - tk2).count();
        fprintf(stderr, "[TRACE-KLINK] prep=%.2fms | klink=%.2fms(parse=%.2f layout=%.2f h2d=%.2f gpu=%.2f ks=%.2f sort=%.2f) | write+bz=%.2fms(bz=%.2fms) | d2h(vml=%lluB bz=%lluB tot=%lluB)\n",
                prep_ms, kld_ms,
                res.timings.parse_ms, res.timings.layout_ms,
                res.timings.stage_h2d_ms, res.timings.gpu_reloc_ms,
                res.timings.gpu_kallsyms_ms, res.timings.gpu_sorttable_ms,
                out_ms, prof.bzimage_ms,
                (unsigned long long)res.vmlinux_d2h_bytes,
                (unsigned long long)bz_d2h_bytes,
                (unsigned long long)(res.vmlinux_d2h_bytes + bz_d2h_bytes));
        fflush(stderr);
    }
    return 0;
}

} // namespace

#endif // GPUCC_HAS_GPU_LINKER

int run_gpu_or_fallback_link(LinkInvocationSpec& spec, LinkProfile& prof) {
    auto t0 = Clock::now();
    const bool want_gpu = spec.opt && should_use_gpu_linker(*spec.opt);

#if GPUCC_HAS_GPU_LINKER
    if (want_gpu) {
        prof.used_gpu_linker = true;
        prof.link_executions = 1;
        prof.link_mode       = "full";
        int rc = 0;
        if (!spec.linker_script.empty() || spec.gpu_kallsyms || spec.gpu_sorttable || !spec.emit_bzimage.empty()) {
            rc = run_gpu_kernel_link_impl(spec, prof);
        } else {
            rc = run_gpu_userspace_link_impl(spec, prof);
        }
        auto t1 = Clock::now();
        prof.gpu_link_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
        prof.total_link_ms = prof.vram_d2d_ms + prof.hybrid_reup_ms + prof.cache_load_ms + prof.gpu_link_ms;
        return rc;
    }
#else
    (void)want_gpu;
#endif

    // Host fallback path (also live-exercises VramLinkArena end-to-end when GPUCC_HAS_GPU_LINKER == 0):
    if (const char* strict = getenv("GPUCC_STRICT_GPU_LD")) {
        if (strict[0] && strcmp(strict, "0") != 0) {
            fprintf(stderr, "gpucc: link error: GPUCC_STRICT_GPU_LD=1 forbade fallback to host linker\n");
            return 1;
        }
    }
    // Materialize compiled TUs from VramLinkArena in ONE bulk D2H per slab into fast /dev/shm tmpfs.
    prof.used_gpu_linker = false;
    prof.link_executions = 1;
    prof.link_mode       = "host";
    prof.fallbacks.emplace_back("host_ld");
    std::string tmp_dir;
    std::vector<std::string> mat_tu_paths;

    const size_t n_compiled = spec.arena ? spec.arena->compiled_tu_objs.size() : 0;
    if (n_compiled > 0) {
        tmp_dir = make_fast_link_tmp_dir();
        std::error_code ec;
        std::filesystem::create_directories(tmp_dir, ec);
        int dir_fd = ::open(tmp_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dir_fd < 0) {
            fprintf(stderr, "gpucc: error: cannot create link staging directory '%s'\n", tmp_dir.c_str());
            return 1;
        }

        // Bulk D2H each active VRAM slab once (avoids N small cudaMemcpy calls!)
        const auto& slabs = spec.arena->slabs;
        std::vector<std::vector<uint8_t>> host_slabs(slabs.size());
        for (size_t s = 0; s < slabs.size(); s++) {
            if (slabs[s].used > 0 && slabs[s].d_base) {
                host_slabs[s].resize(slabs[s].used);
                CUDA_CHECK(cudaMemcpy(host_slabs[s].data(), slabs[s].d_base, slabs[s].used, cudaMemcpyDeviceToHost));
            }
        }

        auto locate_in_host_slabs = [&](const uint8_t* d_ptr, uint32_t sz) -> const uint8_t* {
            if (!d_ptr || sz == 0) return nullptr;
            uintptr_t p = reinterpret_cast<uintptr_t>(d_ptr);
            for (size_t s = 0; s < slabs.size(); s++) {
                uintptr_t base = reinterpret_cast<uintptr_t>(slabs[s].d_base);
                if (p >= base && (p - base) + sz <= host_slabs[s].size()) {
                    return host_slabs[s].data() + (p - base);
                }
            }
            return nullptr;
        };

        std::unordered_map<std::string, int> stem_counts;
        for (const auto& d : spec.arena->compiled_tu_objs) {
            stem_counts[fast_stem(d.name)]++;
        }

        mat_tu_paths.resize(n_compiled);
        std::vector<std::string> rel_names(n_compiled);
        for (uint32_t i = 0; i < (uint32_t)n_compiled; i++) {
            const auto& d = spec.arena->compiled_tu_objs[i];
            std::string src = d.name.empty() ? ("tu_" + std::to_string(i) + ".c") : d.name;
            bool dup = stem_counts[fast_stem(src)] > 1;
            make_obj_names(src, tmp_dir, i, dup, mat_tu_paths[i], rel_names[i]);
        }

        std::atomic<bool> write_ok{true};
        auto write_one = [&](size_t i) {
            const auto& d = spec.arena->compiled_tu_objs[i];
            const uint8_t* hptr = locate_in_host_slabs(d.d_ptr, d.size);
            if (!hptr && d.size > 0 && d.d_ptr) {
                std::vector<uint8_t> tmp(d.size);
                CUDA_CHECK(cudaMemcpy(tmp.data(), d.d_ptr, d.size, cudaMemcpyDeviceToHost));
                if (!write_bytes_fd(dir_fd, rel_names[i], tmp.data(), tmp.size())) write_ok = false;
                return;
            }
            if (!write_bytes_fd(dir_fd, rel_names[i], hptr, d.size)) write_ok = false;
        };

        if (n_compiled >= 16) {
            unsigned nthr = std::thread::hardware_concurrency();
            if (nthr < 4) nthr = 4;
            if (nthr > 16) nthr = 16;
            if (nthr > n_compiled) nthr = (unsigned)n_compiled;
            std::atomic<size_t> next{0};
            std::vector<std::thread> ths;
            ths.reserve(nthr);
            for (unsigned th = 0; th < nthr; th++) {
                ths.emplace_back([&]() {
                    while (true) {
                        size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= n_compiled) break;
                        write_one(idx);
                    }
                });
            }
            for (auto& th : ths) th.join();
        } else {
            for (size_t i = 0; i < n_compiled; i++) write_one(i);
        }
        ::close(dir_fd);

        if (!write_ok.load()) {
            std::filesystem::remove_all(tmp_dir, ec);
            fprintf(stderr, "gpucc: error: failed writing staged objects to '%s'\n", tmp_dir.c_str());
            return 1;
        }
    }

    // Build position-preserving cc command line
    std::vector<std::string> cc_args;
    cc_args.reserve(spec.resolved_inputs.size() + spec.lib_dirs.size() + 32);
    cc_args.push_back("cc");

    if (spec.nostdlib)       cc_args.push_back("-nostdlib");
    if (spec.nolibc)         cc_args.push_back("-nolibc");
    if (spec.nodefaultlibs)  cc_args.push_back("-nodefaultlibs");
    if (spec.is_static)      cc_args.push_back("-static");
    if (spec.no_pie)         cc_args.push_back("-no-pie");
    if (spec.is_pie)         cc_args.push_back("-pie");
    if (spec.is_shared)      cc_args.push_back("-shared");
    if (spec.is_relocatable) cc_args.push_back("-r");
    if (spec.is_rdynamic)    cc_args.push_back("-rdynamic");
    if (spec.is_pthread)     cc_args.push_back("-pthread");

    for (const auto& dir : spec.lib_dirs) cc_args.push_back("-L" + dir);
    if (!spec.linker_script.empty())   cc_args.push_back("-Wl,-T," + spec.linker_script);
    if (!spec.entry_symbol.empty())    cc_args.push_back("-Wl,-e," + spec.entry_symbol);
    if (!spec.build_id.empty())        cc_args.push_back("-Wl,--build-id=" + spec.build_id);
    if (!spec.orphan_handling.empty()) cc_args.push_back("-Wl,--orphan-handling=" + spec.orphan_handling);
    if (spec.no_warn_rwx_segments)     cc_args.push_back("-Wl,--no-warn-rwx-segments");
    if (spec.no_dynamic_linker)        cc_args.push_back("-Wl,--no-dynamic-linker");
    if (!spec.ld_emulation.empty())    cc_args.push_back("-Wl,-m," + spec.ld_emulation);
    for (const auto& z : spec.z_options)       cc_args.push_back("-Wl,-z," + z);
    for (const auto& w : spec.extra_wl_flags)  cc_args.push_back("-Wl," + w);

    // Emit positional inputs, archive modifiers, groups, and -l libraries in EXACT CLI order!
    for (const auto& item : spec.resolved_inputs) {
        switch (item.kind) {
            case LinkInputKind::CompiledTu:
                if (item.tu_index < mat_tu_paths.size()) cc_args.push_back(mat_tu_paths[item.tu_index]);
                break;
            case LinkInputKind::ObjectFile:
            case LinkInputKind::ArchiveFile:
            case LinkInputKind::SharedLib:
                cc_args.push_back(item.path);
                break;
            case LinkInputKind::LibraryFlag:
                cc_args.push_back("-l" + item.path);
                break;
            case LinkInputKind::WholeArchive:
                cc_args.push_back("-Wl,--whole-archive");
                break;
            case LinkInputKind::NoWholeArchive:
                cc_args.push_back("-Wl,--no-whole-archive");
                break;
            case LinkInputKind::StartGroup:
                cc_args.push_back("-Wl,--start-group");
                break;
            case LinkInputKind::EndGroup:
                cc_args.push_back("-Wl,--end-group");
                break;
        }
    }

    cc_args.push_back("-o");
    cc_args.push_back(spec.output_path);

    int rc = run_host_linker_argv(cc_args);

    if (!tmp_dir.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
    }

    auto t1 = Clock::now();
    prof.gpu_link_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
    prof.total_link_ms = prof.vram_d2d_ms + prof.hybrid_reup_ms + prof.cache_load_ms + prof.gpu_link_ms;
    return rc;
}
