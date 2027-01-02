#include "driver/tu_elf_cache.hpp"
#include "driver/vram_obj_view.hpp"
#include "core/c_types.hpp"
#include "core/dev_utils.cuh"
#include "core/experiments.hpp"
#include "host/vfs/persistent_cache.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <dirent.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <memory>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace gpucc {
namespace tucache {

namespace {

static constexpr uint32_t TUPACK_MAGIC   = 0x50555447u; // "GTUP"
static constexpr uint32_t TUPACK_VERSION = 2u;
static constexpr size_t   MAX_VRAM_CACHE_BYTES = 384ULL * 1024ULL * 1024ULL; // 384 MiB cap
static constexpr size_t   DEFAULT_SLAB_BYTES   = 64ULL  * 1024ULL * 1024ULL; // 64 MiB chunk

inline size_t align16(size_t v) { return (v + 15ULL) & ~size_t(15ULL); }
inline uint64_t align64(uint64_t v) { return (v + 63ULL) & ~uint64_t(63ULL); }

struct TuPackFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_entries;
    uint32_t pad0;
    uint64_t data_file_off;
    uint64_t data_bytes;
    uint64_t total_file_size;
};

struct TuPackRec {
    TuDigest256 digest;
    uint32_t    slab_off;
    uint32_t    elf_size;
    uint32_t    text_size;
    uint32_t    tok_count;
    uint32_t    func_count;
    uint8_t     origin;
    uint8_t     pad[3];
};

struct DualSlab {
    uint8_t*                   d_base  = nullptr;
    std::unique_ptr<uint8_t[]> h_base;
    size_t                     cap     = 0;
    size_t                     used    = 0;
    uint64_t                   slab_id = 0;

    ~DualSlab() {
        if (d_base) {
            cudaFree(d_base);
            d_base = nullptr;
        }
    }
};

static std::atomic<uint64_t> g_next_tu_slab_id{1u};

struct CompilerSaltBase {
    uint64_t exe_dev = 0;
    uint64_t exe_ino = 0;
    uint64_t exe_size = 0;
    uint64_t exe_mtime_sec = 0;
    uint64_t exe_mtime_nsec = 0;
    uint64_t abi_hash = 0;
    std::vector<uint8_t> build_id;
};

static std::vector<uint8_t> read_self_elf_build_id() {
    std::vector<uint8_t> out;
    dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t, void* data) -> int {
            if (!info || !info->dlpi_name || info->dlpi_name[0] != '\0') return 0; // Main executable only
            auto* dst = static_cast<std::vector<uint8_t>*>(data);
            for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
                const ElfW(Phdr)& ph = info->dlpi_phdr[i];
                if (ph.p_type != PT_NOTE || ph.p_memsz < sizeof(ElfW(Nhdr))) continue;
                const uint8_t* p = reinterpret_cast<const uint8_t*>(info->dlpi_addr + ph.p_vaddr);
                size_t off = 0;
                while (off + sizeof(ElfW(Nhdr)) <= ph.p_memsz) {
                    ElfW(Nhdr) nh{};
                    std::memcpy(&nh, p + off, sizeof(nh));
                    off += sizeof(nh);
                    size_t name_aligned = (nh.n_namesz + 3u) & ~size_t(3u);
                    size_t desc_aligned = (nh.n_descsz + 3u) & ~size_t(3u);
                    if (off + name_aligned + desc_aligned > ph.p_memsz) break;
                    if (nh.n_type == NT_GNU_BUILD_ID && nh.n_namesz == 4u &&
                        std::memcmp(p + off, "GNU", 4) == 0 && nh.n_descsz > 0u && nh.n_descsz <= 64u) {
                        const uint8_t* desc = p + off + name_aligned;
                        dst->assign(desc, desc + nh.n_descsz);
                        return 1;
                    }
                    off += name_aligned + desc_aligned;
                }
            }
            return 1;
        },
        &out);
    return out;
}

const CompilerSaltBase& get_salt_base() {
    static CompilerSaltBase sb = []() {
        CompilerSaltBase s{};
        s.build_id = read_self_elf_build_id();
        char exe[4096];
        ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (n > 0) {
            exe[n] = '\0';
            struct stat st{};
            if (::stat(exe, &st) == 0) {
                s.exe_dev        = (uint64_t)st.st_dev;
                s.exe_ino        = (uint64_t)st.st_ino;
                s.exe_size       = (uint64_t)st.st_size;
                s.exe_mtime_sec  = (uint64_t)st.st_mtim.tv_sec;
                s.exe_mtime_nsec = (uint64_t)st.st_mtim.tv_nsec;
            }
        }
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(sizeof(TuEnv));
        mix(sizeof(TypeRec));
        mix(sizeof(FieldRec));
        mix(sizeof(FuncParamRec));
        mix(sizeof(SymRec));
        mix(sizeof(RelocRec));
        mix(sizeof(CustomSecRec));
        mix(sizeof(CustomDataItem));
        mix(sizeof(FuncJob));
        s.abi_hash = h;
        return s;
    }();
    return sb;
}

void compute_env_salt(uint32_t compile_flags, uint64_t extra_wave_salt, uint64_t out_salt[4]) {
    const auto& sb = get_salt_base();
    gpucc::cache::Sha256 ctx;
    ctx.init();
    static const char kDom[] = "GPUCC_TU_ELF_MERKLE_V2";
    ctx.update(kDom, sizeof(kDom) - 1);
    ctx.update_u32(TUPACK_VERSION);
    // Cryptographic compiler binary identity (ELF NT_GNU_BUILD_ID + stat metadata)
    ctx.update_u32((uint32_t)sb.build_id.size());
    if (!sb.build_id.empty()) {
        ctx.update(sb.build_id.data(), sb.build_id.size());
    }
    ctx.update_u64(sb.exe_dev);
    ctx.update_u64(sb.exe_ino);
    ctx.update_u64(sb.exe_size);
    ctx.update_u64(sb.exe_mtime_sec);
    ctx.update_u64(sb.exe_mtime_nsec);
    ctx.update_u64(sb.abi_hash);
    ctx.update_u32(compile_flags);
    if (cf_has_debug(compile_flags)) {
        // DWARF v4 .debug_info embeds DW_AT_comp_dir (cwd); isolate .gtup cache by build directory!
        char cwdbuf[4096];
        const char* cwd = ::getcwd(cwdbuf, sizeof(cwdbuf));
        if (cwd) {
            static const char kDbgCwdDom[] = "DBG_CWD";
            ctx.update(kDbgCwdDom, sizeof(kDbgCwdDom) - 1);
            size_t clen = std::strlen(cwd);
            ctx.update_u32((uint32_t)clen);
            ctx.update(cwd, clen);
        }
    }
    // Isolate cache namespace by codegen-affecting flags & active experiments
    uint32_t cg_flags = 0u;
    if (gpucc::experiments::env_flag_enabled("GPUCC_NO_LEAN"))      cg_flags |= (1u << 0);
    if (gpucc::experiments::env_flag_enabled("GPUCC_DUAL_LEAN"))    cg_flags |= (1u << 1);
    if (gpucc::experiments::env_flag_enabled("GPUCC_ENABLE_LEAN"))  cg_flags |= (1u << 2);
    if (gpucc::experiments::env_flag_enabled("GPUCC_NO_ICF"))       cg_flags |= (1u << 3);
    if (gpucc::experiments::env_flag_enabled("GPUCC_NO_PAR_SPLIT")) cg_flags |= (1u << 4);
    if (gpucc::experiments::env_flag_enabled("GPUCC_NO_O3_FAST"))   cg_flags |= (1u << 5);
    ctx.update_u32(cg_flags);
    const std::string exp_str = gpucc::experiments::current_config().to_canonical_string();
    ctx.update_u32((uint32_t)exp_str.size());
    ctx.update(exp_str.data(), exp_str.size());
    if (extra_wave_salt != 0ULL) {
        static const char kWaveDom[] = "WAVE_OPT_SALT";
        ctx.update(kWaveDom, sizeof(kWaveDom) - 1);
        ctx.update_u64(extra_wave_salt);
    }
    auto dig = ctx.final();
    for (int i = 0; i < 4; i++) {
        uint64_t v = 0;
        for (int b = 0; b < 8; b++) v = (v << 8) | dig[i * 8 + b];
        out_salt[i] = v;
    }
}

std::string make_pack_hex_key(const std::vector<TuDigest256>& digests) {
    gpucc::cache::Sha256 ctx;
    ctx.init();
    static const char kDom[] = "GPUCC_TU_PACK_V1";
    ctx.update(kDom, sizeof(kDom) - 1);
    ctx.update_u32((uint32_t)digests.size());
    if (!digests.empty()) {
        ctx.update(digests.data(), digests.size() * sizeof(TuDigest256));
    }
    return gpucc::cache::to_hex(ctx.final());
}

struct TuCacheRecord {
    TuCacheEntry              entry{};
    std::shared_ptr<DualSlab> owner;
};

struct TuElfCacheState {
    std::mutex                                                                       mtx;
    uint64_t                                                                         generation = 1ULL;
    std::vector<std::shared_ptr<DualSlab>>                                           slabs;
    std::unordered_map<TuDigest256, std::unique_ptr<TuCacheRecord>, TuDigestHash>    map;
    std::unordered_set<std::string>                                                  loaded_pack_files;
    size_t                                                                           total_slab_bytes = 0;
    TuDigest256*                                                                     d_digest_buf = nullptr;
    size_t                                                                           d_digest_cap = 0;
    uint64_t*                                                                        d_pch_sigs_buf = nullptr;
    size_t                                                                           d_pch_sigs_cap = 0;

    void clear_unlocked() {
        map.clear();
        slabs.clear();
        loaded_pack_files.clear();
        total_slab_bytes = 0;
        generation++;
        if (d_digest_buf) {
            cudaFree(d_digest_buf);
            d_digest_buf = nullptr;
            d_digest_cap = 0;
        }
        if (d_pch_sigs_buf) {
            cudaFree(d_pch_sigs_buf);
            d_pch_sigs_buf = nullptr;
            d_pch_sigs_cap = 0;
        }
    }

    TuDigest256* ensure_digest_buf_unlocked(size_t n) {
        if (n > d_digest_cap) {
            if (d_digest_buf) cudaFree(d_digest_buf);
            size_t cap = std::max<size_t>(n + 64u, 2048u);
            CUDA_CHECK(cudaMalloc(&d_digest_buf, sizeof(TuDigest256) * cap));
            d_digest_cap = cap;
        }
        return d_digest_buf;
    }

    uint64_t* ensure_pch_sigs_buf_unlocked(size_t n_u64) {
        if (n_u64 > d_pch_sigs_cap) {
            if (d_pch_sigs_buf) cudaFree(d_pch_sigs_buf);
            size_t cap = std::max<size_t>(n_u64 + 32u, 256u);
            CUDA_CHECK(cudaMalloc(&d_pch_sigs_buf, sizeof(uint64_t) * cap));
            d_pch_sigs_cap = cap;
        }
        return d_pch_sigs_buf;
    }

    std::shared_ptr<DualSlab> alloc_slab_unlocked(size_t min_bytes) {
        size_t need = align16(min_bytes);
        if (!slabs.empty() && slabs.back()->used + need <= slabs.back()->cap) {
            return slabs.back();
        }
        size_t cap = std::max<size_t>(DEFAULT_SLAB_BYTES, need + (4ULL << 20));
        cap = (cap + 4095ULL) & ~size_t(4095ULL);
        if (total_slab_bytes + cap > MAX_VRAM_CACHE_BYTES) {
            // Reset cleanly when exceeding 384 MiB VRAM cache budget.
            // Any active TuCacheLease still holds shared_ptr<DualSlab> until its consumer finishes!
            map.clear();
            slabs.clear();
            loaded_pack_files.clear();
            total_slab_bytes = 0;
            generation++;
        }
        auto sl = std::make_shared<DualSlab>();
        if (cudaMalloc(&sl->d_base, cap) != cudaSuccess) {
            return nullptr;
        }
        // Default-initialize (no 64 MiB zero-fill page-fault storm on first hit/store!)
        sl->h_base.reset(new uint8_t[cap]);
        sl->cap     = cap;
        sl->used    = 0;
        sl->slab_id = g_next_tu_slab_id.fetch_add(1u, std::memory_order_relaxed);
        total_slab_bytes += cap;
        slabs.push_back(sl);
        return sl;
    }

    bool load_pack_fd_unlocked(
        int fd,
        const std::string& fname,
        bool from_l2,
        const std::string& l2_path,
        const std::unordered_set<TuDigest256, TuDigestHash>* wanted = nullptr)
    {
        struct stat st{};
        TuPackFileHeader hdr{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            (uint64_t)st.st_size < sizeof(hdr) ||
            !gpucc::cache::pread_exact(fd, &hdr, sizeof(hdr), 0) ||
            hdr.magic != TUPACK_MAGIC ||
            hdr.version != TUPACK_VERSION ||
            hdr.num_entries == 0 ||
            hdr.num_entries > 16384u ||
            hdr.total_file_size != (uint64_t)st.st_size ||
            hdr.data_bytes == 0 ||
            hdr.data_bytes > (256ULL << 20) ||
            hdr.data_file_off + hdr.data_bytes > hdr.total_file_size) {
            return false;
        }

        std::vector<TuPackRec> recs(hdr.num_entries);
        if (!gpucc::cache::pread_exact(fd, recs.data(), sizeof(TuPackRec) * hdr.num_entries, sizeof(hdr))) {
            return false;
        }

        // Validate recs and check if at least one entry is new (and matches `wanted` when scanning L1 fallback packs!)
        bool any_new = false;
        bool any_wanted = (wanted == nullptr);
        for (const auto& r : recs) {
            if ((uint64_t)r.slab_off + r.elf_size > hdr.data_bytes) return false;
            if (map.find(r.digest) == map.end()) {
                any_new = true;
                if (wanted && wanted->find(r.digest) != wanted->end()) {
                    any_wanted = true;
                }
            }
        }
        if (!any_new) {
            loaded_pack_files.insert(fname);
            return true;
        }
        if (!any_wanted) {
            // Unrelated or stale-binary pack: skip without allocating VRAM or reading payload!
            return false;
        }

        std::shared_ptr<DualSlab> sl = alloc_slab_unlocked((size_t)hdr.data_bytes);
        if (!sl) return false;
        size_t base_off = align16(sl->used);
        uint8_t* h_dst  = sl->h_base.get() + base_off;
        uint8_t* d_dst  = sl->d_base + base_off;

        // Read contiguous ELF pack into host mirror, then upload to VRAM via parallel WC-pinned DMA!
        if (!gpucc::cache::pread_exact(fd, h_dst, (size_t)hdr.data_bytes, hdr.data_file_off)) {
            return false;
        }
        if (!gpucc::cache::mem_to_vram_parallel(h_dst, d_dst, (size_t)hdr.data_bytes)) {
            return false;
        }
        sl->used = base_off + align16((size_t)hdr.data_bytes);

        for (const auto& r : recs) {
            if (map.find(r.digest) != map.end()) continue;
            auto rec = std::make_unique<TuCacheRecord>();
            rec->entry.digest     = r.digest;
            rec->entry.d_ptr      = (r.elf_size > 0u) ? (d_dst + r.slab_off) : nullptr;
            rec->entry.h_ptr      = (r.elf_size > 0u) ? (h_dst + r.slab_off) : nullptr;
            rec->entry.elf_size   = r.elf_size;
            rec->entry.text_size  = r.text_size;
            rec->entry.tok_count  = r.tok_count;
            rec->entry.func_count = r.func_count;
            rec->entry.origin     = r.origin;
            rec->owner            = sl;
            map.emplace(r.digest, std::move(rec));
        }
        loaded_pack_files.insert(fname);
        if (from_l2) {
            gpucc::cache::promote_l2_to_l1(l2_path, fname);
        }
        return true;
    }

    void try_load_persistent_packs_unlocked(const std::vector<TuDigest256>& digests) {
        if (!gpucc::cache::is_cache_enabled() || gpucc::cache::is_cold_cache()) return;

        // 1. O(1) exact wave pack check
        std::string exact_fname = "tupack_" + make_pack_hex_key(digests) + ".gtup";
        if (loaded_pack_files.find(exact_fname) == loaded_pack_files.end()) {
            bool from_l2 = false;
            std::string l2_path;
            int fd = gpucc::cache::open_two_tier_read(exact_fname, from_l2, l2_path);
            if (fd >= 0) {
                load_pack_fd_unlocked(fd, exact_fname, from_l2, l2_path);
                ::close(fd);
                // Fast check if all hit now
                bool all_hit = true;
                for (const auto& d : digests) {
                    if (map.find(d) == map.end()) { all_hit = false; break; }
                }
                if (all_hit) return;
            }
        }

        // 2. Partial/incremental fallback: scan L1 (/dev/shm/gpucc_cache) headers ONLY and load packs matching missing digests!
        std::unordered_set<TuDigest256, TuDigestHash> wanted;
        wanted.reserve(digests.size() * 2u + 8u);
        for (const auto& d : digests) {
            if (map.find(d) == map.end()) wanted.insert(d);
        }
        if (wanted.empty()) return;

        std::string l1_dir = gpucc::cache::get_l1_cache_dir();
        if (l1_dir.empty()) return;
        DIR* dir = ::opendir(l1_dir.c_str());
        if (!dir) return;
        struct dirent* de = nullptr;
        size_t scanned = 0;
        while ((de = ::readdir(dir)) != nullptr && scanned < 256u) {
            if (std::strncmp(de->d_name, "tupack_", 7) != 0) continue;
            std::string fn(de->d_name);
            if (fn.size() < 12 || fn.substr(fn.size() - 5) != ".gtup") continue;
            if (loaded_pack_files.find(fn) != loaded_pack_files.end()) continue;
            scanned++;
            int fd = ::open((l1_dir + "/" + fn).c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                bool loaded = load_pack_fd_unlocked(fd, fn, false, "", &wanted);
                ::close(fd);
                if (loaded) {
                    bool all_hit = true;
                    for (const auto& d : wanted) {
                        if (map.find(d) == map.end()) { all_hit = false; break; }
                    }
                    if (all_hit) break;
                }
            }
        }
        ::closedir(dir);
    }
};

TuElfCacheState& global_tu_cache() {
    static TuElfCacheState* s = new TuElfCacheState();
    return *s;
}

bool pwrite_bytes(int fd, const void* src, size_t len, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        ssize_t w = ::pwrite(fd, p + done, len - done, (off_t)(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

void save_persistent_pack(
    const std::vector<TuDigest256>& digests,
    const std::vector<TuPackRec>& recs,
    const uint8_t* h_data,
    size_t data_bytes)
{
    if (!gpucc::cache::is_cache_enabled() || recs.empty() || !h_data || data_bytes == 0) return;

    std::string fname  = "tupack_" + make_pack_hex_key(digests) + ".gtup";
    std::string l1_dir = gpucc::cache::get_l1_cache_dir();
    std::string l2_dir = gpucc::cache::get_l2_cache_dir();

    size_t meta_bytes     = sizeof(TuPackFileHeader) + sizeof(TuPackRec) * recs.size();
    uint64_t data_off     = align64((uint64_t)meta_bytes);
    uint64_t total_fsize  = data_off + (uint64_t)data_bytes;

    TuPackFileHeader hdr{};
    hdr.magic           = TUPACK_MAGIC;
    hdr.version         = TUPACK_VERSION;
    hdr.num_entries     = (uint32_t)recs.size();
    hdr.data_file_off   = data_off;
    hdr.data_bytes      = (uint64_t)data_bytes;
    hdr.total_file_size = total_fsize;

    static std::atomic<uint64_t> s_seq{0};
    auto write_dir = [&](const std::string& dir) {
        if (dir.empty() || !gpucc::cache::ensure_dir_exists(dir)) return;
        std::string final_p = dir + "/" + fname;
        struct stat st{};
        if (::stat(final_p.c_str(), &st) == 0 && (uint64_t)st.st_size == total_fsize) return;

        uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
        std::string tmp_p = dir + "/.tmp." + fname + "." +
                            std::to_string((long long)::getpid()) + "." +
                            std::to_string((unsigned long long)seq);
        int fd = ::open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) return;
        bool ok = pwrite_bytes(fd, &hdr, sizeof(hdr), 0) &&
                  pwrite_bytes(fd, recs.data(), sizeof(TuPackRec) * recs.size(), sizeof(hdr)) &&
                  pwrite_bytes(fd, h_data, data_bytes, data_off) &&
                  (::ftruncate(fd, (off_t)total_fsize) == 0);
        if (::close(fd) != 0) ok = false;
        if (ok) {
            if (::rename(tmp_p.c_str(), final_p.c_str()) != 0) ::unlink(tmp_p.c_str());
        } else {
            ::unlink(tmp_p.c_str());
        }
    };

    write_dir(l1_dir);
    if (!l2_dir.empty() && l2_dir != l1_dir) {
        write_dir(l2_dir);
    }
}

} // namespace

void compute_wave_tu_digests(
    const char* d_src,
    const TuDesc* d_tus,
    const int8_t* d_tu_pch_id,
    uint32_t num_tus,
    uint32_t compile_flags,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    std::vector<TuDigest256>& out_digests,
    const std::pair<uint64_t, uint64_t>* per_pch_sigs,
    uint32_t num_pch_sigs,
    uint64_t extra_wave_salt)
{
    out_digests.resize(num_tus);
    if (num_tus == 0u) return;

    uint64_t salt[4] = {};
    compute_env_salt(compile_flags, extra_wave_salt, salt);

    TuElfCacheState& st = global_tu_cache();
    TuDigest256* d_out = nullptr;
    uint64_t* d_pch_sigs = nullptr;
    {
        std::lock_guard<std::mutex> lk(st.mtx);
        d_out = st.ensure_digest_buf_unlocked(num_tus);
        if (per_pch_sigs != nullptr && num_pch_sigs > 0u) {
            d_pch_sigs = st.ensure_pch_sigs_buf_unlocked((size_t)num_pch_sigs * 2u);
        }
    }

    if (d_pch_sigs != nullptr && num_pch_sigs > 0u) {
        std::vector<uint64_t> h_sigs((size_t)num_pch_sigs * 2u);
        for (uint32_t k = 0; k < num_pch_sigs; k++) {
            h_sigs[(size_t)k * 2u + 0u] = per_pch_sigs[k].first;
            h_sigs[(size_t)k * 2u + 1u] = per_pch_sigs[k].second;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pch_sigs, h_sigs.data(), sizeof(uint64_t) * h_sigs.size(),
                                   cudaMemcpyHostToDevice, 0));
    }

    launch_merkle_sha256_pp_tus(
        d_src, d_tus, d_tu_pch_id, num_tus,
        salt[0], salt[1], salt[2], salt[3],
        pch_sig_lo, pch_sig_hi, d_out,
        d_pch_sigs, d_pch_sigs ? num_pch_sigs : 0u);
    CUDA_CHECK(cudaMemcpy(out_digests.data(), d_out, sizeof(TuDigest256) * num_tus, cudaMemcpyDeviceToHost));
}

uint64_t current_tu_cache_generation() {
    TuElfCacheState& st = global_tu_cache();
    std::lock_guard<std::mutex> lk(st.mtx);
    return st.generation;
}

uint32_t acquire_tu_cache_lease(
    const std::vector<TuDigest256>& digests,
    bool allow_persistent_load,
    TuCacheLease& out_lease,
    std::vector<uint8_t>* out_hit_mask)
{
    out_lease.reset();
    const size_t n = digests.size();
    if (out_hit_mask) out_hit_mask->assign(n, 0u);
    if (n == 0u) return 0u;

    TuElfCacheState& st = global_tu_cache();
    std::lock_guard<std::mutex> lk(st.mtx);

    uint32_t hits = 0u;
    for (size_t i = 0; i < n; i++) {
        if (st.map.find(digests[i]) != st.map.end()) hits++;
    }
    if (hits < n && allow_persistent_load) {
        st.try_load_persistent_packs_unlocked(digests);
    }

    out_lease.generation = st.generation;
    out_lease.entries.resize(n);
    std::unordered_set<const DualSlab*> seen_slabs;
    seen_slabs.reserve(8u);

    hits = 0u;
    for (size_t i = 0; i < n; i++) {
        auto it = st.map.find(digests[i]);
        if (it != st.map.end()) {
            const TuCacheRecord& rec = *it->second;
            out_lease.entries[i] = rec.entry;
            if (rec.owner && seen_slabs.insert(rec.owner.get()).second) {
                out_lease.pinned_slabs.push_back(rec.owner);
            }
            if (out_hit_mask) (*out_hit_mask)[i] = 1u;
            hits++;
        }
    }
    return hits;
}

uint32_t lookup_wave_tu_cache(
    const std::vector<TuDigest256>& digests,
    std::vector<const TuCacheEntry*>& out_hits,
    uint32_t* out_restored_disk)
{
    if (out_restored_disk) *out_restored_disk = 0u;
    const size_t n = digests.size();
    out_hits.assign(n, nullptr);
    if (n == 0u) return 0u;

    TuElfCacheState& st = global_tu_cache();
    std::lock_guard<std::mutex> lk(st.mtx);

    uint32_t mem_hits = 0u;
    for (size_t i = 0; i < n; i++) {
        auto it = st.map.find(digests[i]);
        if (it != st.map.end()) {
            out_hits[i] = &it->second->entry;
            mem_hits++;
        }
    }
    if (mem_hits == n) return mem_hits;

    // On any miss, attempt loading matching persistent two-tier pack(s) into VRAM + Host RAM
    st.try_load_persistent_packs_unlocked(digests);

    uint32_t hits = 0u;
    for (size_t i = 0; i < n; i++) {
        auto it = st.map.find(digests[i]);
        if (it != st.map.end()) {
            out_hits[i] = &it->second->entry;
            hits++;
        }
    }
    if (out_restored_disk && hits > mem_hits) {
        *out_restored_disk = hits - mem_hits;
    }
    return hits;
}

bool store_wave_tu_cache(
    const std::vector<TuStoreInput>& inputs,
    bool persist_to_disk,
    std::vector<const TuCacheEntry*>& out_entries)
{
    const size_t n = inputs.size();
    out_entries.assign(n, nullptr);
    if (n == 0u) return true;
    const bool tr_g = (std::getenv("GPUCC_TRACE_G") != nullptr);
    auto tc_t0 = std::chrono::high_resolution_clock::now();

    size_t total_packed = 0;
    for (const auto& in : inputs) {
        total_packed += align16(in.elf_size);
    }
    if (total_packed == 0u || total_packed > (256ULL << 20)) return false;

    TuElfCacheState& st = global_tu_cache();
    std::lock_guard<std::mutex> lk(st.mtx);

    std::shared_ptr<DualSlab> sl = st.alloc_slab_unlocked(total_packed);
    if (!sl) return false;

    const size_t slab_base_off = align16(sl->used);
    uint8_t* h_pack = sl->h_base.get() + slab_base_off;
    uint8_t* d_pack = sl->d_base + slab_base_off;

    std::vector<TuPackRec> recs(n);
    std::vector<TuDigest256> digests(n);
    size_t cur_rel = 0;
    bool need_h2d = false;
    size_t h_cnt = 0, h_bytes = 0, d_only_cnt = 0, d_only_bytes = 0;
    double d2h_ms_acc = 0.0;
    const bool batch_d2h = gpucc_exp_views_enabled();

    struct DevCopyItem {
        size_t         idx;
        const uint8_t* d_ptr;
        uint32_t       size;
        size_t         rel_off;
    };
    std::vector<DevCopyItem> dev_items;
    if (batch_d2h) dev_items.reserve(n);

    for (size_t i = 0; i < n; i++) {
        const auto& in = inputs[i];
        digests[i] = in.digest;
        uint8_t* h_dst = h_pack + cur_rel;
        uint8_t* d_dst = d_pack + cur_rel;
        if (in.elf_size > 0u) {
            if (in.h_ptr) {
                std::memcpy(h_dst, in.h_ptr, in.elf_size);
                need_h2d = true;
                h_cnt++; h_bytes += in.elf_size;
            } else if (in.d_ptr) {
                d_only_cnt++; d_only_bytes += in.elf_size;
                if (batch_d2h) {
                    dev_items.push_back({i, in.d_ptr, in.elf_size, cur_rel});
                } else {
                    auto td0 = tr_g ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
                    if (cudaMemcpy(h_dst, in.d_ptr, in.elf_size, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        return false;
                    }
                    if (tr_g) {
                        d2h_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
                    }
                    if (cudaMemcpyAsync(d_dst, in.d_ptr, in.elf_size, cudaMemcpyDeviceToDevice, 0) != cudaSuccess) {
                        return false;
                    }
                }
            } else {
                return false;
            }
        }
        size_t pad = align16(in.elf_size) - in.elf_size;
        if (pad > 0u) std::memset(h_dst + in.elf_size, 0, pad);

        TuPackRec& r = recs[i];
        r.digest     = in.digest;
        r.slab_off   = (uint32_t)cur_rel;
        r.elf_size   = in.elf_size;
        r.text_size  = in.text_size;
        r.tok_count  = in.tok_count;
        r.func_count = in.func_count;
        r.origin     = in.origin;
        r.pad[0] = r.pad[1] = r.pad[2] = 0;

        cur_rel += align16(in.elf_size);
    }

    if (batch_d2h && !dev_items.empty()) {
        // Group device-only entries into contiguous VRAM spans and perform 1 bulk pinned D2H per span!
        struct PinnedStage {
            uint8_t* ptr = nullptr;
            size_t   cap = 0;
            ~PinnedStage() { if (ptr) cudaFreeHost(ptr); }
            uint8_t* ensure(size_t need) {
                if (need <= cap) return ptr;
                if (ptr) { cudaFreeHost(ptr); ptr = nullptr; cap = 0; }
                size_t alloc_sz = (need + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
                if (cudaMallocHost(&ptr, alloc_sz) == cudaSuccess) { cap = alloc_sz; return ptr; }
                return nullptr;
            }
        };
        static PinnedStage s_batch_pin;

        std::sort(dev_items.begin(), dev_items.end(), [](const DevCopyItem& a, const DevCopyItem& b) {
            return reinterpret_cast<uintptr_t>(a.d_ptr) < reinterpret_cast<uintptr_t>(b.d_ptr);
        });
        auto td0 = tr_g ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
        size_t pos = 0;
        while (pos < dev_items.size()) {
            uintptr_t span_lo = reinterpret_cast<uintptr_t>(dev_items[pos].d_ptr);
            uintptr_t span_hi = span_lo + dev_items[pos].size;
            size_t end = pos + 1;
            while (end < dev_items.size()) {
                uintptr_t nxt_lo = reinterpret_cast<uintptr_t>(dev_items[end].d_ptr);
                uintptr_t nxt_hi = nxt_lo + dev_items[end].size;
                if (nxt_lo >= span_hi && (nxt_lo - span_hi) <= (64ULL << 10) &&
                    (nxt_hi - span_lo) <= (32ULL << 20)) {
                    if (nxt_hi > span_hi) span_hi = nxt_hi;
                    end++;
                } else {
                    break;
                }
            }
            size_t span_bytes = (size_t)(span_hi - span_lo);
            uint8_t* pin = s_batch_pin.ensure(span_bytes);
            if (pin) {
                if (cudaMemcpy(pin, reinterpret_cast<const uint8_t*>(span_lo), span_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return false;
                }
                for (size_t k = pos; k < end; k++) {
                    const auto& it = dev_items[k];
                    size_t off = (size_t)(reinterpret_cast<uintptr_t>(it.d_ptr) - span_lo);
                    std::memcpy(h_pack + it.rel_off, pin + off, it.size);
                    if (!need_h2d) {
                        if (cudaMemcpyAsync(d_pack + it.rel_off, it.d_ptr, it.size, cudaMemcpyDeviceToDevice, 0) != cudaSuccess) {
                            return false;
                        }
                    }
                }
            } else {
                for (size_t k = pos; k < end; k++) {
                    const auto& it = dev_items[k];
                    if (cudaMemcpy(h_pack + it.rel_off, it.d_ptr, it.size, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        return false;
                    }
                    if (!need_h2d) {
                        if (cudaMemcpyAsync(d_pack + it.rel_off, it.d_ptr, it.size, cudaMemcpyDeviceToDevice, 0) != cudaSuccess) {
                            return false;
                        }
                    }
                }
            }
            pos = end;
        }
        if (tr_g) {
            d2h_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
        }
    }

    auto tc_h2d0 = std::chrono::high_resolution_clock::now();
    if (need_h2d) {
        if (!gpucc::cache::mem_to_vram_parallel(h_pack, d_pack, cur_rel)) {
            return false;
        }
    } else {
        CUDA_CHECK(cudaStreamSynchronize(0));
    }
    auto tc_h2d1 = std::chrono::high_resolution_clock::now();

    sl->used = slab_base_off + cur_rel;

    for (size_t i = 0; i < n; i++) {
        const auto& r = recs[i];
        auto it = st.map.find(r.digest);
        if (it == st.map.end()) {
            auto rec = std::make_unique<TuCacheRecord>();
            rec->entry.digest     = r.digest;
            rec->entry.d_ptr      = (r.elf_size > 0u) ? (d_pack + r.slab_off) : nullptr;
            rec->entry.h_ptr      = (r.elf_size > 0u) ? (h_pack + r.slab_off) : nullptr;
            rec->entry.elf_size   = r.elf_size;
            rec->entry.text_size  = r.text_size;
            rec->entry.tok_count  = r.tok_count;
            rec->entry.func_count = r.func_count;
            rec->entry.origin     = r.origin;
            rec->owner            = sl;
            auto ins = st.map.emplace(r.digest, std::move(rec));
            out_entries[i] = &ins.first->second->entry;
        } else {
            out_entries[i] = &it->second->entry;
        }
    }

    auto tc_p0 = std::chrono::high_resolution_clock::now();
    const bool allow_small_persist = !gpucc::experiments::env_flag_enabled("GPUCC_NO_O3_FAST");
    if (persist_to_disk && (allow_small_persist || n >= 8u || cur_rel >= (256ULL << 10))) {
        std::string fname = "tupack_" + make_pack_hex_key(digests) + ".gtup";
        st.loaded_pack_files.insert(fname);
        save_persistent_pack(digests, recs, h_pack, cur_rel);
    }
    if (tr_g) {
        auto tc_p1 = std::chrono::high_resolution_clock::now();
        double h2d_ms = std::chrono::duration<double, std::milli>(tc_h2d1 - tc_h2d0).count();
        double persist_ms = std::chrono::duration<double, std::milli>(tc_p1 - tc_p0).count();
        double tot_ms = std::chrono::duration<double, std::milli>(tc_p1 - tc_t0).count();
        fprintf(stderr,
            "[TRACE-G-B3] store_n=%zu packed_B=%zu | h_ptr=%zu(%zuB) d_only=%zu(%zuB,sync_d2h_ms=%.3f) | h2d_ms=%.3f persist_ms=%.3f total_ms=%.3f\n",
            n, cur_rel, h_cnt, h_bytes, d_only_cnt, d_only_bytes, d2h_ms_acc, h2d_ms, persist_ms, tot_ms);
        fflush(stderr);
    }
    return true;
}

bool has_any_tu_cache_data() {
    if (!gpucc::cache::is_cache_enabled() || gpucc::cache::is_cold_cache()) return false;
    {
        TuElfCacheState& st = global_tu_cache();
        std::lock_guard<std::mutex> lk(st.mtx);
        if (!st.map.empty()) return true;
    }
    std::string l1 = gpucc::cache::get_l1_cache_dir();
    if (!l1.empty()) {
        DIR* d = ::opendir(l1.c_str());
        if (d) {
            struct dirent* de = nullptr;
            while ((de = ::readdir(d)) != nullptr) {
                if (std::strncmp(de->d_name, "tupack_", 7) == 0) {
                    ::closedir(d);
                    return true;
                }
            }
            ::closedir(d);
        }
    }
    return false;
}

void release_tu_elf_cache() {
    TuElfCacheState& st = global_tu_cache();
    std::lock_guard<std::mutex> lk(st.mtx);
    st.clear_unlocked();
}

uint64_t immutable_id_for_hptr(const uint8_t* h_ptr) {
    if (!h_ptr) return 0u;
    TuElfCacheState& st = global_tu_cache();
    std::lock_guard<std::mutex> lk(st.mtx);
    uintptr_t p = reinterpret_cast<uintptr_t>(h_ptr);
    for (const auto& sl : st.slabs) {
        if (!sl || !sl->h_base || sl->used == 0) continue;
        uintptr_t base = reinterpret_cast<uintptr_t>(sl->h_base.get());
        if (p >= base && (p - base) < sl->used) {
            return (sl->slab_id << 32) | (uint64_t)(uint32_t)(p - base);
        }
    }
    return 0u;
}

std::vector<TuSlabRange> snapshot_slab_ranges() {
    std::vector<TuSlabRange> out;
    TuElfCacheState& st = global_tu_cache();
    std::lock_guard<std::mutex> lk(st.mtx);
    out.reserve(st.slabs.size());
    for (const auto& sl : st.slabs) {
        if (!sl || !sl->h_base || sl->used == 0) continue;
        out.push_back(TuSlabRange{
            reinterpret_cast<uintptr_t>(sl->h_base.get()),
            sl->used,
            sl->slab_id
        });
    }
    return out;
}

} // namespace tucache
} // namespace gpucc
