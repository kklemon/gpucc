#include "backend/arch_d/hybrid_finalize.hpp"
#include "host/asm/inproc_asm.hpp"
#include "host/elf/ar_writer.hpp"
#include "host/elf/elf_merge.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace arch_d {

void hint_transparent_hugepage(void* ptr, size_t bytes) {
    if (ptr && bytes >= (2ULL << 20)) {
        (void)::madvise(ptr, bytes, MADV_HUGEPAGE);
    }
}

struct WorkerScratch {
    std::vector<uint8_t>  inproc_obj, gas_obj, tmp_obj, merged_obj;
    std::vector<uint32_t> all_fns, inproc_fns, gas_fns, inproc_aliases, gas_aliases;
    std::vector<uint32_t> sorted_fids, sorted_aids;
};

namespace {

struct HybridBatchJob {
    std::function<void(size_t, WorkerScratch&)> fn;
    size_t total_items = 0;
    std::atomic<size_t> next_idx{0};
    std::atomic<unsigned> active_workers{0};
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool finished = false;

    void wait() {
        std::unique_lock<std::mutex> lk(done_mu);
        done_cv.wait(lk, [&]() { return finished; });
    }
};

class HybridWorkerPool {
public:
    static HybridWorkerPool& instance() {
        static HybridWorkerPool pool;
        return pool;
    }

    std::shared_ptr<HybridBatchJob> submit_async(size_t total_items, unsigned max_threads,
                                                 std::function<void(size_t, WorkerScratch&)> fn) {
        auto job = std::make_shared<HybridBatchJob>();
        job->total_items = total_items;
        job->fn = std::move(fn);
        if (total_items == 0) {
            job->finished = true;
            return job;
        }
        unsigned use_thr = std::min<unsigned>((unsigned)workers_.size(),
                                              std::min<unsigned>(max_threads, (unsigned)total_items));
        if (use_thr <= 1) {
            WorkerScratch local_ws;
            for (size_t i = 0; i < total_items; i++) job->fn(i, local_ws);
            job->finished = true;
            return job;
        }
        job->active_workers.store(use_thr, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_job_ = job;
            cur_use_thr_ = use_thr;
            epoch_++;
        }
        cv_.notify_all();
        return job;
    }

    void run_sync(size_t total_items, unsigned max_threads,
                  std::function<void(size_t, WorkerScratch&)> fn) {
        if (total_items == 0) return;
        if (total_items == 1 || max_threads <= 1) {
            WorkerScratch local_ws;
            for (size_t i = 0; i < total_items; i++) fn(i, local_ws);
            return;
        }
        std::lock_guard<std::mutex> submit_lk(submit_serial_mu_);
        auto job = submit_async(total_items, max_threads, std::move(fn));
        job->wait();
    }

    std::mutex& submit_mutex() { return submit_serial_mu_; }

private:
    HybridWorkerPool() {
        unsigned n = std::thread::hardware_concurrency();
        if (n < 4) n = 4;
        if (n > 24) n = 24;
        workers_.reserve(n);
        for (unsigned tid = 0; tid < n; tid++) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~HybridWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            epoch_++;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void worker_loop(unsigned tid) {
        WorkerScratch ws;
        uint64_t seen_epoch = 0;
        while (true) {
            std::shared_ptr<HybridBatchJob> job;
            unsigned use_thr = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                job = cur_job_;
                use_thr = cur_use_thr_;
            }
            if (!job || tid >= use_thr) continue;
            while (true) {
                size_t k = job->next_idx.fetch_add(1, std::memory_order_relaxed);
                if (k >= job->total_items) break;
                job->fn(k, ws);
            }
            if (job->active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dlk(job->done_mu);
                job->finished = true;
                job->done_cv.notify_all();
            }
        }
    }

    std::mutex submit_serial_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
    std::shared_ptr<HybridBatchJob> cur_job_;
    unsigned cur_use_thr_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
};

} // namespace

struct CachedPreAssembledTu {
    bool need_inproc = false;
    bool need_gas = false;
    std::vector<uint8_t> inproc_obj;
    std::vector<uint8_t> gas_obj;
};

// ============================================================
// Fast 128-bit Content Hasher + Sharded RAM & /dev/shm L1 Cache
// Modeled on gpuvm's apex_jit_cache.hpp: canonical, offset- and
// warp-order-independent hashing of MiniTuSlice + Merged ELF64!
// ============================================================
struct Hash128 {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    bool operator==(const Hash128& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
};

struct Hasher128 {
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;

    static inline uint64_t mix64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    inline void u64(uint64_t v) noexcept {
        h1 ^= v;
        h1 *= 0x100000001b3ULL;
        h2 ^= v + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
        h2 *= 0x94d049bb133111ebULL;
    }

    inline void u32(uint32_t v) noexcept { u64((uint64_t)v); }

    inline void bytes(const void* data, size_t len) noexcept {
        u64((uint64_t)len);
        const uint8_t* p = static_cast<const uint8_t*>(data);
        size_t n = len;
        while (n >= 8) {
            uint64_t w;
            std::memcpy(&w, p, 8);
            u64(w);
            p += 8;
            n -= 8;
        }
        if (n > 0) {
            uint64_t tail = 0;
            std::memcpy(&tail, p, n);
            u64(tail);
        }
    }

    inline Hash128 finish() const noexcept {
        return {mix64(h1 ^ (h2 >> 17)), mix64(h2 ^ (h1 << 13))};
    }
};

struct MiniCacheKey {
    Hash128  h;
    uint32_t compile_flags;
    uint32_t func_cnt;
    uint32_t alias_cnt;
    uint32_t top_asm_len;
    bool operator==(const MiniCacheKey& o) const noexcept {
        return h == o.h && compile_flags == o.compile_flags &&
               func_cnt == o.func_cnt && alias_cnt == o.alias_cnt &&
               top_asm_len == o.top_asm_len;
    }
};

struct MiniCacheKeyHash {
    size_t operator()(const MiniCacheKey& k) const noexcept {
        return (size_t)(k.h.h1 ^ (k.h.h2 * 0x9e3779b97f4a7c15ULL));
    }
};

struct MergedCacheKey {
    Hash128  base_h;
    Hash128  pt_h;
    uint64_t base_len;
    bool operator==(const MergedCacheKey& o) const noexcept {
        return base_h == o.base_h && pt_h == o.pt_h && base_len == o.base_len;
    }
};

struct MergedCacheKeyHash {
    size_t operator()(const MergedCacheKey& k) const noexcept {
        return (size_t)(k.base_h.h1 ^ k.pt_h.h2 ^ (k.base_len * 0xbf58476d1ce4e5b9ULL));
    }
};

static bool minigas_cache_enabled() {
    static const bool enabled = (getenv("GPUCC_NO_MINIGAS_CACHE") == nullptr);
    return enabled;
}

static const std::string& minigas_shm_cache_dir() {
    static const std::string dir = []() -> std::string {
        if (const char* env = getenv("GPUCC_MINIGAS_CACHE_DIR")) return std::string(env);
        struct stat st{};
        if (::stat("/dev/shm", &st) == 0 && S_ISDIR(st.st_mode) && ::access("/dev/shm", W_OK | X_OK) == 0) {
            std::string d = "/dev/shm/gpucc_minigas_cache";
            ::mkdir(d.c_str(), 0755);
            return d;
        }
        return {};
    }();
    return dir;
}

static std::string hash128_hex(const Hash128& h) {
    static const char* kHex = "0123456789abcdef";
    std::string s(32, '0');
    uint64_t vals[2] = {h.h1, h.h2};
    for (int v = 0; v < 2; ++v) {
        for (int i = 0; i < 16; ++i) {
            s[v * 16 + i] = kHex[(vals[v] >> ((15 - i) * 4)) & 0xFu];
        }
    }
    return s;
}

struct ShmMiniHeader {
    uint32_t magic;       // 'M','G','C','1'
    uint32_t version;     // 1u
    uint8_t  need_inproc;
    uint8_t  need_gas;
    uint16_t pad;
    uint32_t inproc_sz;
    uint32_t gas_sz;
    uint64_t key_h1;
    uint64_t key_h2;
};

static constexpr uint32_t kShmMiniMagic = 0x3143474Du;
static constexpr uint32_t kShmMiniVer   = 1u;

static std::shared_ptr<CachedPreAssembledTu> shm_cache_load(const MiniCacheKey& k) {
    const std::string& dir = minigas_shm_cache_dir();
    if (dir.empty()) return nullptr;
    std::string path = dir + "/" + hash128_hex(k.h) + ".mgc";
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return nullptr;
    ShmMiniHeader hdr{};
    ssize_t r = ::read(fd, &hdr, sizeof(hdr));
    if (r != (ssize_t)sizeof(hdr) || hdr.magic != kShmMiniMagic || hdr.version != kShmMiniVer ||
        hdr.key_h1 != k.h.h1 || hdr.key_h2 != k.h.h2 ||
        hdr.inproc_sz > (32u << 20) || hdr.gas_sz > (32u << 20)) {
        ::close(fd);
        return nullptr;
    }
    auto entry = std::make_shared<CachedPreAssembledTu>();
    entry->need_inproc = (hdr.need_inproc != 0);
    entry->need_gas    = (hdr.need_gas != 0);
    auto read_exact = [&](std::vector<uint8_t>& dst, uint32_t sz) -> bool {
        dst.resize(sz);
        size_t got = 0;
        while (got < sz) {
            ssize_t n = ::read(fd, dst.data() + got, sz - got);
            if (n <= 0) return false;
            got += (size_t)n;
        }
        return true;
    };
    bool ok = read_exact(entry->inproc_obj, hdr.inproc_sz) && read_exact(entry->gas_obj, hdr.gas_sz);
    ::close(fd);
    return ok ? entry : nullptr;
}

static void shm_cache_store(const MiniCacheKey& k, const CachedPreAssembledTu& entry) {
    const std::string& dir = minigas_shm_cache_dir();
    if (dir.empty()) return;
    static std::atomic<uint64_t> seq{0};
    std::string hex = hash128_hex(k.h);
    std::string final_p = dir + "/" + hex + ".mgc";
    std::string tmp_p = dir + "/.tmp." + hex + "." + std::to_string(::getpid()) + "." +
                        std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    int fd = ::open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    ShmMiniHeader hdr{};
    hdr.magic       = kShmMiniMagic;
    hdr.version     = kShmMiniVer;
    hdr.need_inproc = entry.need_inproc ? 1u : 0u;
    hdr.need_gas    = entry.need_gas ? 1u : 0u;
    hdr.inproc_sz   = (uint32_t)entry.inproc_obj.size();
    hdr.gas_sz      = (uint32_t)entry.gas_obj.size();
    hdr.key_h1      = k.h.h1;
    hdr.key_h2      = k.h.h2;
    auto write_all = [&](const void* p, size_t n) -> bool {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        size_t done = 0;
        while (done < n) {
            ssize_t w = ::write(fd, b + done, n - done);
            if (w <= 0) return false;
            done += (size_t)w;
        }
        return true;
    };
    bool ok = write_all(&hdr, sizeof(hdr)) &&
              write_all(entry.inproc_obj.data(), entry.inproc_obj.size()) &&
              write_all(entry.gas_obj.data(), entry.gas_obj.size());
    ::close(fd);
    if (ok) {
        if (::rename(tmp_p.c_str(), final_p.c_str()) != 0) ::unlink(tmp_p.c_str());
    } else {
        ::unlink(tmp_p.c_str());
    }
}

class ShardedMiniGasCache {
public:
    static constexpr size_t kShards = 64;
    static constexpr size_t kMaxPerShard = 128; // up to 8192 TUs in RAM

    static ShardedMiniGasCache& instance() {
        static ShardedMiniGasCache c;
        return c;
    }

    std::shared_ptr<const CachedPreAssembledTu> get(const MiniCacheKey& k) {
        auto& sh = shards_[k.h.h1 & (kShards - 1)];
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.map.find(k);
        return (it != sh.map.end()) ? it->second : nullptr;
    }

    void put(const MiniCacheKey& k, std::shared_ptr<const CachedPreAssembledTu> val) {
        auto& sh = shards_[k.h.h1 & (kShards - 1)];
        std::lock_guard<std::mutex> lk(sh.mu);
        if (sh.map.size() >= kMaxPerShard) sh.map.clear();
        sh.map.emplace(k, std::move(val));
    }

private:
    struct Shard {
        std::mutex mu;
        std::unordered_map<MiniCacheKey, std::shared_ptr<const CachedPreAssembledTu>, MiniCacheKeyHash> map;
    };
    std::array<Shard, kShards> shards_;
};

class ShardedMergedElfCache {
public:
    static constexpr size_t kShards = 64;
    static constexpr size_t kMaxPerShard = 64; // up to 4096 merged TUs in RAM

    static ShardedMergedElfCache& instance() {
        static ShardedMergedElfCache c;
        return c;
    }

    std::shared_ptr<const std::vector<uint8_t>> get(const MergedCacheKey& k) {
        auto& sh = shards_[k.base_h.h1 & (kShards - 1)];
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.map.find(k);
        return (it != sh.map.end()) ? it->second : nullptr;
    }

    void put(const MergedCacheKey& k, std::shared_ptr<const std::vector<uint8_t>> val) {
        auto& sh = shards_[k.base_h.h1 & (kShards - 1)];
        std::lock_guard<std::mutex> lk(sh.mu);
        if (sh.map.size() >= kMaxPerShard) sh.map.clear();
        sh.map.emplace(k, std::move(val));
    }

private:
    struct Shard {
        std::mutex mu;
        std::unordered_map<MergedCacheKey, std::shared_ptr<const std::vector<uint8_t>>, MergedCacheKeyHash> map;
    };
    std::array<Shard, kShards> shards_;
};

class ShardedGasTextCache {
public:
    static constexpr size_t kShards = 32;
    static constexpr size_t kMaxPerShard = 128;

    static ShardedGasTextCache& instance() {
        static ShardedGasTextCache c;
        return c;
    }

    std::shared_ptr<const std::vector<uint8_t>> get(const Hash128& h) {
        auto& sh = shards_[h.h1 & (kShards - 1)];
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.map.find(h);
        return (it != sh.map.end()) ? it->second : nullptr;
    }

    void put(const Hash128& h, std::shared_ptr<const std::vector<uint8_t>> val) {
        auto& sh = shards_[h.h1 & (kShards - 1)];
        std::lock_guard<std::mutex> lk(sh.mu);
        if (sh.map.size() >= kMaxPerShard) sh.map.clear();
        sh.map.emplace(h, std::move(val));
    }

private:
    struct H128Hash {
        size_t operator()(const Hash128& h) const noexcept { return (size_t)(h.h1 ^ (h.h2 * 0x9e3779b97f4a7c15ULL)); }
    };
    struct Shard {
        std::mutex mu;
        std::unordered_map<Hash128, std::shared_ptr<const std::vector<uint8_t>>, H128Hash> map;
    };
    std::array<Shard, kShards> shards_;
};

// Compute canonical, offset-, sym_id-, and GPU-warp-order-independent 128-bit key for a MiniTuSlice!
static MiniCacheKey compute_mini_tu_key(
    const host_asm::MiniGasWavePack& pack,
    const host_asm::MiniTuSlice& sl,
    bool allow_inproc,
    std::vector<uint32_t>& sorted_fids,
    std::vector<uint32_t>& sorted_aids)
{
    const auto* funcs_p   = pack.funcs_data();
    const auto* aliases_p = pack.aliases_data();
    const auto* ops_p     = pack.ops_data();
    const char* sp        = pack.strs_data();
    const size_t ssz      = pack.strs_size();
    const char* ap        = pack.asms_data();
    const size_t asz      = pack.asms_size();

    sorted_fids.resize(sl.func_cnt);
    for (uint32_t fi = 0; fi < sl.func_cnt; ++fi) sorted_fids[fi] = fi;
    if (sl.func_cnt > 1) {
        std::sort(sorted_fids.begin(), sorted_fids.end(), [&](uint32_t a, uint32_t b) {
            const auto& fa = funcs_p[sl.func_off + a];
            const auto& fb = funcs_p[sl.func_off + b];
            std::string_view na = ((size_t)fa.name_off + fa.name_len <= ssz) ? std::string_view(sp + fa.name_off, fa.name_len) : std::string_view();
            std::string_view nb = ((size_t)fb.name_off + fb.name_len <= ssz) ? std::string_view(sp + fb.name_off, fb.name_len) : std::string_view();
            if (na != nb) return na < nb;
            if (fa.op_len != fb.op_len) return fa.op_len < fb.op_len;
            return fa.sym_id < fb.sym_id;
        });
    }

    sorted_aids.resize(sl.alias_cnt);
    for (uint32_t ai = 0; ai < sl.alias_cnt; ++ai) sorted_aids[ai] = ai;
    if (sl.alias_cnt > 1) {
        std::sort(sorted_aids.begin(), sorted_aids.end(), [&](uint32_t a, uint32_t b) {
            const auto& aa = aliases_p[sl.alias_off + a];
            const auto& ab = aliases_p[sl.alias_off + b];
            std::string_view na = ((size_t)aa.name_off + aa.name_len <= ssz) ? std::string_view(sp + aa.name_off, aa.name_len) : std::string_view();
            std::string_view nb = ((size_t)ab.name_off + ab.name_len <= ssz) ? std::string_view(sp + ab.name_off, ab.name_len) : std::string_view();
            return na < nb;
        });
    }

    Hasher128 H;
    H.u32(kShmMiniVer);
    H.u32(allow_inproc ? 1u : 0u);
    H.u32(sl.compile_flags);
    H.u32(sl.func_cnt);
    H.u32(sl.alias_cnt);
    H.u32(sl.top_asm_len);
    if (sl.top_asm_len > 0 && (size_t)sl.top_asm_off + sl.top_asm_len <= asz) {
        H.bytes(ap + sl.top_asm_off, sl.top_asm_len);
    }

    for (uint32_t fi : sorted_fids) {
        const auto& fd = funcs_p[sl.func_off + fi];
        // Note: intentionally omit fd.sym_id (only used for internal .L labels, never in ELF symtab!)
        H.u32(((uint32_t)fd.linkage) | ((uint32_t)fd.is_weak << 8) | ((uint32_t)fd.used_callee_mask << 16));
        H.u32((uint32_t)fd.callee_save_base);
        if ((size_t)fd.name_off + fd.name_len <= ssz) H.bytes(sp + fd.name_off, fd.name_len);
        else H.u32(0);
        if (fd.sec_len > 0 && (size_t)fd.sec_off + fd.sec_len <= ssz) H.bytes(sp + fd.sec_off, fd.sec_len);
        else H.u32(0);
        H.u32(fd.op_len);
        const IrOp* ops = ops_p + fd.op_off;
        for (uint32_t k = 0; k < fd.op_len; ++k) {
            const IrOp& o = ops[k];
            uint64_t hdr_w = ((uint64_t)o.op) | ((uint64_t)o.r1 << 8) | ((uint64_t)o.r2 << 16) |
                             ((uint64_t)o.flags << 24) | ((uint64_t)o.aux << 32);
            H.u64(hdr_w);
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM) || o.op == IR_CLABEL) {
                uint32_t soff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t slen = (uint32_t)(o.imm >> 32);
                if ((size_t)soff + slen <= ssz) H.bytes(sp + soff, slen);
                else H.u32(0);
            } else if (o.op == IR_INLINE_ASM) {
                uint32_t aoff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t alen = (uint32_t)(o.imm >> 32);
                if ((size_t)aoff + alen <= asz) H.bytes(ap + aoff, alen);
                else H.u32(0);
            } else {
                H.u64(o.imm);
            }
        }
    }

    for (uint32_t ai : sorted_aids) {
        const auto& ad = aliases_p[sl.alias_off + ai];
        H.u32(((uint32_t)ad.linkage) | ((uint32_t)ad.is_weak << 8));
        if ((size_t)ad.name_off + ad.name_len <= ssz) H.bytes(sp + ad.name_off, ad.name_len);
        if ((size_t)ad.tgt_off + ad.tgt_len <= ssz) H.bytes(sp + ad.tgt_off, ad.tgt_len);
    }

    return MiniCacheKey{H.finish(), sl.compile_flags, sl.func_cnt, sl.alias_cnt, sl.top_asm_len};
}

static Hash128 hash_bytes_128(const uint8_t* data, size_t len) {
    Hasher128 H;
    H.bytes(data, len);
    return H.finish();
}

struct MiniCacheStats {
    std::atomic<uint32_t> mini_ram_hits{0};
    std::atomic<uint32_t> mini_shm_hits{0};
    std::atomic<uint32_t> mini_misses{0};
    std::atomic<uint32_t> merged_hits{0};
    std::atomic<uint32_t> merged_misses{0};
};
static MiniCacheStats g_mc_stats;

struct PreAssembledTu {
    bool ok = false;
    Hash128 content_hash{};
    std::shared_ptr<const CachedPreAssembledTu> cached;
};

struct PreAssembledMiniWave {
    host_asm::MiniGasWavePack mini_pack;
    std::vector<PreAssembledTu> results;
    std::shared_ptr<HybridBatchJob> batch_job;
    std::unique_lock<std::mutex> pool_lock;
    std::atomic<bool> all_ok{true};

    void join() {
        if (batch_job) {
            batch_job->wait();
            batch_job.reset();
        }
        if (pool_lock.owns_lock()) {
            pool_lock.unlock();
        }
    }
    ~PreAssembledMiniWave() { join(); }
};

namespace {

struct WaveFinalizeState {
    uint32_t num_tus = 0;
    const uint8_t* pinned_ptr = nullptr;
    std::vector<uint8_t> owned_elf_buf;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    std::vector<uint8_t> tu_mode; // 0=pure GPU, 1=mini-GAS+merge, 2=full GAS
    host_asm::MiniGasWavePack mini_pack;
    std::shared_ptr<PreAssembledMiniWave> pre_asm;
    std::vector<host_asm::TuAsmInput> full_inputs;
    std::shared_ptr<std::vector<char>> lazy_pch_src;
};

struct HybridStats {
    std::atomic<size_t> zero_as{0};
    std::atomic<size_t> hybrid{0};
    std::atomic<size_t> tot_fns{0};
    std::atomic<size_t> as_fns{0};
    std::atomic<uint64_t> max_as_us{0};
    std::atomic<uint64_t> max_inp_us{0};
};

bool write_tu_file(const OutputSink& sink, uint32_t t, const uint8_t* data, size_t sz) {
    int fd = (sink.dir_fd >= 0 && t < sink.rel_names.size())
                 ? ::openat(sink.dir_fd, sink.rel_names[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                 : ::open(sink.paths[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t done = 0;
    while (done < sz) {
        ssize_t w = ::write(fd, data + done, sz - done);
        if (w <= 0) { ::close(fd); return false; }
        done += (size_t)w;
    }
    ::close(fd);
    return true;
}

bool assemble_one_mini_tu_only(
    const host_asm::MiniGasWavePack& mini_pack,
    const host_asm::MiniTuSlice& sl,
    bool allow_inproc,
    PreAssembledTu& out_tu,
    WorkerScratch& ws)
{
    const bool use_cache = minigas_cache_enabled();
    auto& sorted_fids = ws.sorted_fids;
    auto& sorted_aids = ws.sorted_aids;
    MiniCacheKey key{};
    if (use_cache) {
        key = compute_mini_tu_key(mini_pack, sl, allow_inproc, sorted_fids, sorted_aids);
        out_tu.content_hash = key.h;
        if (auto hit = ShardedMiniGasCache::instance().get(key)) {
            g_mc_stats.mini_ram_hits.fetch_add(1, std::memory_order_relaxed);
            out_tu.cached = std::move(hit);
            out_tu.ok = true;
            return true;
        }
        if (auto shm_hit = shm_cache_load(key)) {
            g_mc_stats.mini_shm_hits.fetch_add(1, std::memory_order_relaxed);
            std::shared_ptr<const CachedPreAssembledTu> cptr = std::move(shm_hit);
            ShardedMiniGasCache::instance().put(key, cptr);
            out_tu.cached = std::move(cptr);
            out_tu.ok = true;
            return true;
        }
        g_mc_stats.mini_misses.fetch_add(1, std::memory_order_relaxed);
    } else {
        sorted_fids.resize(sl.func_cnt);
        for (uint32_t fi = 0; fi < sl.func_cnt; ++fi) sorted_fids[fi] = fi;
        sorted_aids.resize(sl.alias_cnt);
        for (uint32_t ai = 0; ai < sl.alias_cnt; ++ai) sorted_aids[ai] = ai;
    }

    const auto* funcs_p   = mini_pack.funcs_data();
    const auto* aliases_p = mini_pack.aliases_data();
    const char* sp        = mini_pack.strs_data();
    const size_t ssz      = mini_pack.strs_size();
    bool need_inproc = false;
    bool need_gas = (sl.top_asm_len > 0);
    ws.inproc_fns.clear();
    ws.gas_fns.clear();
    ws.inproc_aliases.clear();
    ws.gas_aliases.clear();

    auto built = std::make_shared<CachedPreAssembledTu>();

    if (allow_inproc && sl.func_cnt > 0) {
        ws.all_fns = sorted_fids;
        ws.inproc_aliases = sorted_aids;
        built->inproc_obj.clear();
        if (host_asm::assemble_mini_funcs_inproc(mini_pack, sl, ws.all_fns, ws.inproc_aliases, built->inproc_obj)) {
            need_inproc = true;
        } else {
            ws.inproc_aliases.clear();
            for (uint32_t fi : sorted_fids) {
                const auto& fd = funcs_p[sl.func_off + fi];
                if (host_asm::can_assemble_mini_func_inproc(mini_pack, fd)) ws.inproc_fns.push_back(fi);
                else ws.gas_fns.push_back(fi);
            }
            need_inproc = !ws.inproc_fns.empty();
            need_gas = (!ws.gas_fns.empty() || sl.top_asm_len > 0);
            if (sl.alias_cnt > 0) {
                if (!need_inproc) {
                    ws.gas_aliases = sorted_aids;
                } else {
                    std::unordered_set<std::string_view> inp_names;
                    for (uint32_t fi : ws.inproc_fns) {
                        const auto& fd = funcs_p[sl.func_off + fi];
                        if ((size_t)fd.name_off + fd.name_len <= ssz)
                            inp_names.emplace(sp + fd.name_off, fd.name_len);
                    }
                    for (uint32_t ai : sorted_aids) {
                        const auto& ad = aliases_p[sl.alias_off + ai];
                        std::string_view tgt = ((size_t)ad.tgt_off + ad.tgt_len <= ssz)
                                                   ? std::string_view(sp + ad.tgt_off, ad.tgt_len)
                                                   : std::string_view();
                        if (inp_names.count(tgt)) ws.inproc_aliases.push_back(ai);
                        else ws.gas_aliases.push_back(ai);
                    }
                }
            }
            if (need_inproc) {
                built->inproc_obj.clear();
                if (!host_asm::assemble_mini_funcs_inproc(
                        mini_pack, sl, ws.inproc_fns, ws.inproc_aliases, built->inproc_obj)) {
                    need_inproc = false;
                    need_gas = true;
                    ws.gas_fns = sorted_fids;
                    ws.gas_aliases = sorted_aids;
                }
            }
        }
    } else {
        ws.gas_fns = sorted_fids;
        ws.gas_aliases = sorted_aids;
        need_gas = (!ws.gas_fns.empty() || sl.top_asm_len > 0);
    }

    if (need_gas) {
        std::string gas = host_asm::serialize_mini_subset_to_gas(
            mini_pack, sl, ws.gas_fns, ws.gas_aliases, sl.top_asm_len > 0);
        built->gas_obj.clear();
        // Separate content-addressed cache for serialized GAS -> ELF64 so GNU `as` fork+exec
        // is skipped even if an unrelated inproc function in the same TU changed rodata offsets!
        bool gas_hit = false;
        Hash128 gas_h{};
        if (use_cache) {
            gas_h = hash_bytes_128(reinterpret_cast<const uint8_t*>(gas.data()), gas.size());
            if (auto ghit = ShardedGasTextCache::instance().get(gas_h)) {
                built->gas_obj = *ghit;
                gas_hit = true;
            }
        }
        if (!gas_hit) {
            if (!host_asm::assemble_gas_to_obj(gas, sl.tu_id, built->gas_obj)) {
                out_tu.ok = false;
                return false;
            }
            if (use_cache) {
                auto gvec = std::make_shared<std::vector<uint8_t>>(built->gas_obj);
                ShardedGasTextCache::instance().put(gas_h, std::move(gvec));
            }
        }
    }
    built->need_inproc = need_inproc;
    built->need_gas = need_gas;

    if (use_cache) {
        // Persist GNU-as (expensive fork+exec) TUs to /dev/shm L1 cache for instant cold runs!
        if (need_gas || getenv("GPUCC_MINIGAS_SHM_ALL") != nullptr) {
            shm_cache_store(key, *built);
        }
        std::shared_ptr<const CachedPreAssembledTu> cptr = std::move(built);
        ShardedMiniGasCache::instance().put(key, cptr);
        out_tu.cached = std::move(cptr);
    } else {
        out_tu.cached = std::move(built);
    }
    out_tu.ok = true;
    return true;
}

bool merge_preassembled_tu_cached(
    const uint8_t* cur_a,
    size_t cur_a_sz,
    const PreAssembledTu& pt,
    uint32_t tu_id,
    WorkerScratch& ws,
    std::shared_ptr<const std::vector<uint8_t>>* out_shared = nullptr)
{
    if (!pt.ok || !pt.cached) return false;
    const auto& c = *pt.cached;
    const bool use_cache = minigas_cache_enabled() && (pt.content_hash.h1 != 0 || pt.content_hash.h2 != 0);
    MergedCacheKey mk{};
    if (use_cache) {
        mk = MergedCacheKey{hash_bytes_128(cur_a, cur_a_sz), pt.content_hash, (uint64_t)cur_a_sz};
        if (auto mhit = ShardedMergedElfCache::instance().get(mk)) {
            g_mc_stats.merged_hits.fetch_add(1, std::memory_order_relaxed);
            if (out_shared) {
                *out_shared = std::move(mhit);
            } else {
                ws.merged_obj = *mhit;
            }
            return true;
        }
        g_mc_stats.merged_misses.fetch_add(1, std::memory_order_relaxed);
    }

    ws.merged_obj.clear();
    bool merged_ok = false;
    if (c.need_inproc && c.need_gas) {
        ws.tmp_obj.clear();
        merged_ok = host_elf::merge_elf64_objs(cur_a, cur_a_sz, c.inproc_obj.data(), c.inproc_obj.size(), ws.tmp_obj) &&
                    host_elf::merge_elf64_objs(ws.tmp_obj.data(), ws.tmp_obj.size(), c.gas_obj.data(), c.gas_obj.size(), ws.merged_obj);
    } else if (c.need_inproc) {
        merged_ok = host_elf::merge_elf64_objs(cur_a, cur_a_sz, c.inproc_obj.data(), c.inproc_obj.size(), ws.merged_obj);
    } else {
        merged_ok = host_elf::merge_elf64_objs(cur_a, cur_a_sz, c.gas_obj.data(), c.gas_obj.size(), ws.merged_obj);
    }
    if (!merged_ok) {
        fprintf(stderr, "gpucc: ELF64 hybrid merge failed on tu=%u\n", tu_id);
        return false;
    }

    if (use_cache) {
        auto shared_vec = std::make_shared<std::vector<uint8_t>>(ws.merged_obj);
        std::shared_ptr<const std::vector<uint8_t>> cvec = std::move(shared_vec);
        ShardedMergedElfCache::instance().put(mk, cvec);
        if (out_shared) *out_shared = std::move(cvec);
    }
    return true;
}

bool finalize_one_mini_tu(
    const WaveFinalizeState& st,
    const host_asm::MiniTuSlice& sl,
    const uint8_t* base_elf,
    bool allow_inproc,
    bool do_trace,
    HybridStats& stats,
    WorkerScratch& ws)
{
    const auto* funcs_p   = st.mini_pack.funcs_data();
    const auto* aliases_p = st.mini_pack.aliases_data();
    const char* sp        = st.mini_pack.strs_data();
    const size_t ssz      = st.mini_pack.strs_size();
    auto tj0 = do_trace ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
    if (do_trace) stats.tot_fns.fetch_add(sl.func_cnt, std::memory_order_relaxed);

    bool need_inproc = false;
    bool need_gas = (sl.top_asm_len > 0);
    ws.inproc_fns.clear();
    ws.gas_fns.clear();
    ws.inproc_aliases.clear();
    ws.gas_aliases.clear();

    if (allow_inproc && sl.func_cnt > 0) {
        ws.all_fns.resize(sl.func_cnt);
        for (uint32_t fi = 0; fi < sl.func_cnt; fi++) ws.all_fns[fi] = fi;
        for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) ws.inproc_aliases.push_back(ai);
        ws.inproc_obj.clear();
        if (host_asm::assemble_mini_funcs_inproc(st.mini_pack, sl, ws.all_fns, ws.inproc_aliases, ws.inproc_obj)) {
            need_inproc = true;
            if (do_trace) {
                if (!need_gas) stats.zero_as.fetch_add(1, std::memory_order_relaxed);
                else stats.hybrid.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            ws.inproc_aliases.clear();
            for (uint32_t fi = 0; fi < sl.func_cnt; fi++) {
                const auto& fd = funcs_p[sl.func_off + fi];
                if (host_asm::can_assemble_mini_func_inproc(st.mini_pack, fd)) ws.inproc_fns.push_back(fi);
                else ws.gas_fns.push_back(fi);
            }
            need_inproc = !ws.inproc_fns.empty();
            need_gas = (!ws.gas_fns.empty() || sl.top_asm_len > 0);
            if (do_trace) {
                stats.as_fns.fetch_add(ws.gas_fns.size(), std::memory_order_relaxed);
                if (need_inproc && need_gas) stats.hybrid.fetch_add(1, std::memory_order_relaxed);
            }
            if (sl.alias_cnt > 0) {
                if (!need_inproc) {
                    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) ws.gas_aliases.push_back(ai);
                } else {
                    std::unordered_set<std::string_view> inp_names;
                    for (uint32_t fi : ws.inproc_fns) {
                        const auto& fd = funcs_p[sl.func_off + fi];
                        if ((size_t)fd.name_off + fd.name_len <= ssz)
                            inp_names.emplace(sp + fd.name_off, fd.name_len);
                    }
                    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) {
                        const auto& ad = aliases_p[sl.alias_off + ai];
                        std::string_view tgt = ((size_t)ad.tgt_off + ad.tgt_len <= ssz)
                                                   ? std::string_view(sp + ad.tgt_off, ad.tgt_len)
                                                   : std::string_view();
                        if (inp_names.count(tgt)) ws.inproc_aliases.push_back(ai);
                        else ws.gas_aliases.push_back(ai);
                    }
                }
            }
            if (need_inproc) {
                ws.inproc_obj.clear();
                if (!host_asm::assemble_mini_funcs_inproc(
                        st.mini_pack, sl, ws.inproc_fns, ws.inproc_aliases, ws.inproc_obj)) {
                    need_inproc = false;
                    need_gas = true;
                    ws.gas_fns.clear();
                    for (uint32_t fi = 0; fi < sl.func_cnt; fi++) ws.gas_fns.push_back(fi);
                    ws.gas_aliases.clear();
                    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) ws.gas_aliases.push_back(ai);
                }
            }
        }
    } else {
        for (uint32_t fi = 0; fi < sl.func_cnt; fi++) ws.gas_fns.push_back(fi);
        for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) ws.gas_aliases.push_back(ai);
        need_gas = (!ws.gas_fns.empty() || sl.top_asm_len > 0);
        if (do_trace) stats.as_fns.fetch_add(ws.gas_fns.size(), std::memory_order_relaxed);
    }

    if (need_gas) {
        std::string gas = host_asm::serialize_mini_subset_to_gas(
            st.mini_pack, sl, ws.gas_fns, ws.gas_aliases, sl.top_asm_len > 0);
        ws.gas_obj.clear();
        if (!host_asm::assemble_gas_to_obj(gas, sl.tu_id, ws.gas_obj)) return false;
    }

    ws.merged_obj.clear();
    const uint8_t* cur_a = base_elf + st.tu_off[sl.tu_id];
    size_t cur_a_sz = st.tu_size[sl.tu_id];
    bool merged_ok = false;
    if (need_inproc && need_gas) {
        ws.tmp_obj.clear();
        merged_ok = host_elf::merge_elf64_objs(cur_a, cur_a_sz, ws.inproc_obj.data(), ws.inproc_obj.size(), ws.tmp_obj) &&
                    host_elf::merge_elf64_objs(ws.tmp_obj.data(), ws.tmp_obj.size(), ws.gas_obj.data(), ws.gas_obj.size(), ws.merged_obj);
    } else if (need_inproc) {
        merged_ok = host_elf::merge_elf64_objs(cur_a, cur_a_sz, ws.inproc_obj.data(), ws.inproc_obj.size(), ws.merged_obj);
    } else {
        merged_ok = host_elf::merge_elf64_objs(cur_a, cur_a_sz, ws.gas_obj.data(), ws.gas_obj.size(), ws.merged_obj);
    }
    if (!merged_ok) {
        fprintf(stderr, "gpucc: ELF64 hybrid merge failed on tu=%u\n", sl.tu_id);
        return false;
    }
    ws.gas_obj.clear();

    if (do_trace) {
        uint64_t us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::high_resolution_clock::now() - tj0).count();
        auto& tgt = need_gas ? stats.max_as_us : stats.max_inp_us;
        uint64_t prev = tgt.load(std::memory_order_relaxed);
        while (us > prev && !tgt.compare_exchange_weak(prev, us, std::memory_order_relaxed)) {}
    }
    return true;
}

bool run_wave_finalize(const WaveFinalizeState& st, const OutputSink& sink, bool append_archive) {
    const uint8_t* base_elf = st.pinned_ptr ? st.pinned_ptr : st.owned_elf_buf.data();
    const bool to_archive = !sink.archive_path.empty();
    const bool allow_inproc = (getenv("GPUCC_NO_INPROC_ASM") == nullptr);
    const bool do_trace = (getenv("GPUCC_TRACE") != nullptr);

    std::vector<std::vector<uint8_t>> arch_owned;
    std::vector<const uint8_t*> arch_ptrs;
    std::vector<size_t> arch_sizes;
    if (to_archive) {
        arch_owned.resize(st.num_tus);
        arch_ptrs.resize(st.num_tus, nullptr);
        arch_sizes.resize(st.num_tus, 0);
    }

    auto emit_tu_bytes = [&](uint32_t t, const uint8_t* data, size_t sz, std::vector<uint8_t>* owned_move = nullptr) -> bool {
        if (to_archive) {
            if (owned_move) {
                arch_owned[t] = std::move(*owned_move);
                arch_ptrs[t] = arch_owned[t].data();
                arch_sizes[t] = arch_owned[t].size();
            } else {
                arch_ptrs[t] = data;
                arch_sizes[t] = sz;
            }
            return true;
        }
        return write_tu_file(sink, t, data, sz);
    };

    auto tg_t0 = std::chrono::high_resolution_clock::now();
    if (st.pre_asm) st.pre_asm->join();
    if (st.pre_asm && !st.pre_asm->all_ok.load()) return false;
    const host_asm::MiniGasWavePack& mp = st.pre_asm ? st.pre_asm->mini_pack : st.mini_pack;
    size_t n_mini = mp.tus.size();
    size_t n_full = st.full_inputs.size();
    std::vector<size_t> mini_order(n_mini);
    for (size_t i = 0; i < n_mini; i++) mini_order[i] = i;
    if (!st.pre_asm) {
        std::sort(mini_order.begin(), mini_order.end(), [&](size_t a, size_t b) {
            const auto& sa = mp.tus[a];
            const auto& sb = mp.tus[b];
            uint64_t wa = (sa.top_asm_len > 0 ? 1000000ULL + (uint64_t)sa.top_asm_len : 0ULL) + (uint64_t)sa.func_cnt * 16ULL;
            uint64_t wb = (sb.top_asm_len > 0 ? 1000000ULL + (uint64_t)sb.top_asm_len : 0ULL) + (uint64_t)sb.func_cnt * 16ULL;
            return wa > wb;
        });
    }

    std::vector<uint32_t> pure_tus;
    pure_tus.reserve(st.num_tus);
    for (uint32_t t = 0; t < st.num_tus; t++) {
        if (st.tu_mode[t] == 0) pure_tus.push_back(t);
    }
    size_t n_pure = pure_tus.size();
    size_t total_jobs = n_full + n_mini + n_pure;
    auto tg_t1 = std::chrono::high_resolution_clock::now();

    std::atomic<bool> ok{true};
    HybridStats stats;
    if (total_jobs > 0) {
        std::atomic<size_t> next_idx{0};
        unsigned nthr = std::thread::hardware_concurrency();
        if (nthr < 4) nthr = 4;
        unsigned max_thr = 32u;
        if (nthr > max_thr) nthr = max_thr;
        if (nthr > total_jobs) nthr = (unsigned)total_jobs;
        std::vector<std::thread> workers;
        workers.reserve(nthr);
        for (unsigned th = 0; th < nthr; th++) {
            workers.emplace_back([&]() {
                WorkerScratch ws;
                while (true) {
                    size_t idx = next_idx.fetch_add(1);
                    if (idx >= total_jobs) break;
                    if (idx < n_full) {
                        const auto& fi = st.full_inputs[idx];
                        const char* fake_src_base = fi.src_slice.data() - fi.pp_off;
                        std::string gas = host_asm::serialize_tu_to_gas(fi, fake_src_base);
                        ws.gas_obj.clear();
                        if (!host_asm::assemble_gas_to_obj(gas, fi.tu_id, ws.gas_obj)) { ok = false; continue; }
                        if (!emit_tu_bytes(fi.tu_id, ws.gas_obj.data(), ws.gas_obj.size(), &ws.gas_obj)) ok = false;
                    } else if (idx < n_full + n_mini) {
                        size_t mi = mini_order[idx - n_full];
                        const auto& sl = mp.tus[mi];
                        if (st.pre_asm) {
                            const auto& pt = st.pre_asm->results[mi];
                            const uint8_t* cur_a = base_elf + st.tu_off[sl.tu_id];
                            size_t cur_a_sz = st.tu_size[sl.tu_id];
                            if (!merge_preassembled_tu_cached(cur_a, cur_a_sz, pt, sl.tu_id, ws)) {
                                ok = false; continue;
                            }
                        } else if (!finalize_one_mini_tu(st, sl, base_elf, allow_inproc, do_trace, stats, ws)) {
                            ok = false; continue;
                        }
                        if (!emit_tu_bytes(sl.tu_id, ws.merged_obj.data(), ws.merged_obj.size(), &ws.merged_obj)) ok = false;
                    } else {
                        uint32_t t = pure_tus[idx - n_full - n_mini];
                        if (!emit_tu_bytes(t, base_elf + st.tu_off[t], st.tu_size[t])) ok = false;
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
    }
    if (!ok.load()) return false;

    auto tg_t2 = std::chrono::high_resolution_clock::now();
    bool ret = true;
    if (to_archive) {
        ret = write_gnu_ar_archive(sink.archive_path, sink.rel_names, arch_ptrs, arch_sizes, append_archive);
    }
    if (do_trace) {
        auto tg_t3 = std::chrono::high_resolution_clock::now();
        double cls_ms = std::chrono::duration<double, std::milli>(tg_t1 - tg_t0).count();
        double wrk_ms = std::chrono::duration<double, std::milli>(tg_t2 - tg_t1).count();
        double ar_ms  = std::chrono::duration<double, std::milli>(tg_t3 - tg_t2).count();
        fprintf(stderr, "[TRACE-GAS] wave tus=%u pure=%zu mini=%zu(zero_as=%zu, hybrid=%zu, as_funcs=%zu/%zu) full=%zu\n",
                st.num_tus, n_pure, n_mini, stats.zero_as.load(), stats.hybrid.load(),
                stats.as_fns.load(), stats.tot_fns.load(), n_full);
        fprintf(stderr, "[TRACE-GAS-TIME] cls=%.2fms workers=%.2fms(max_as=%.2fms, max_inp=%.2fms) ar=%.2fms\n",
                cls_ms, wrk_ms, stats.max_as_us.load() / 1000.0, stats.max_inp_us.load() / 1000.0, ar_ms);
        fflush(stderr);
    }
    return ret;
}

} // namespace

const host_asm::MiniGasWavePack& get_preassembled_mini_pack(
    const PreAssembledMiniWave& pre)
{
    return pre.mini_pack;
}

std::shared_ptr<PreAssembledMiniWave> start_preassemble_mini_pack(
    host_asm::MiniGasWavePack&& mini_pack)
{
    auto pre = std::make_shared<PreAssembledMiniWave>();
    pre->mini_pack = std::move(mini_pack);
    size_t n_mini = pre->mini_pack.tus.size();
    if (n_mini == 0) return pre;
    pre->results.resize(n_mini);

    auto order = std::make_shared<std::vector<size_t>>(n_mini);
    for (size_t i = 0; i < n_mini; i++) (*order)[i] = i;
    std::sort(order->begin(), order->end(), [&](size_t a, size_t b) {
        const auto& sa = pre->mini_pack.tus[a];
        const auto& sb = pre->mini_pack.tus[b];
        uint64_t wa = (sa.top_asm_len > 0 ? 1000000ULL + (uint64_t)sa.top_asm_len : 0ULL) + (uint64_t)sa.func_cnt * 16ULL;
        uint64_t wb = (sb.top_asm_len > 0 ? 1000000ULL + (uint64_t)sb.top_asm_len : 0ULL) + (uint64_t)sb.func_cnt * 16ULL;
        return wa > wb;
    });

    const bool allow_inproc = (getenv("GPUCC_NO_INPROC_ASM") == nullptr);
    auto& pool = HybridWorkerPool::instance();
    pre->pool_lock = std::unique_lock<std::mutex>(pool.submit_mutex());
    pre->batch_job = pool.submit_async(n_mini, 48u, [raw_pre = pre.get(), order, allow_inproc](size_t k, WorkerScratch& ws) {
        size_t mi = (*order)[k];
        const auto& sl = raw_pre->mini_pack.tus[mi];
        if (!assemble_one_mini_tu_only(raw_pre->mini_pack, sl, allow_inproc, raw_pre->results[mi], ws)) {
            raw_pre->all_ok.store(false, std::memory_order_relaxed);
        }
    });
    return pre;
}

void attach_hybrid_finalizer(
    CompiledObjResult& out,
    uint32_t num_tus,
    bool used_pinned,
    host_asm::MiniGasWavePack&& mini_pack,
    std::vector<host_asm::TuAsmInput>&& full_asm_inputs,
    std::shared_ptr<std::vector<char>> lazy_pch_src,
    std::shared_ptr<PreAssembledMiniWave> pre_asm)
{
    auto st = std::make_shared<WaveFinalizeState>();
    st->num_tus = num_tus;
    if (used_pinned) st->pinned_ptr = out.pinned_buf;
    else st->owned_elf_buf = std::move(out.elf_buf);
    st->tu_off  = out.tu_off;
    st->tu_size = out.tu_size;
    st->tu_mode.assign(num_tus, 0);
    const auto& mp_ref = pre_asm ? pre_asm->mini_pack : mini_pack;
    for (const auto& sl : mp_ref.tus) st->tu_mode[sl.tu_id] = 1;
    for (const auto& fi : full_asm_inputs) st->tu_mode[fi.tu_id] = 2;
    st->mini_pack    = std::move(mini_pack);
    st->pre_asm      = std::move(pre_asm);
    st->full_inputs  = std::move(full_asm_inputs);
    st->lazy_pch_src = std::move(lazy_pch_src);

    out.async_finalize_and_write = [st](const OutputSink& sink, bool append_archive) -> bool {
        return run_wave_finalize(*st, sink, append_archive);
    };
}

void attach_hybrid_ram_finalizer(
    CompiledObjResult& out,
    uint32_t num_tus,
    const uint8_t* pinned_mini_base,
    std::vector<uint8_t>&& mini_base_buf,
    std::vector<uint32_t>&& mini_tu_off,
    const std::vector<uint32_t>& tu_size,
    const uint32_t* wave_orig_indices,
    host_asm::MiniGasWavePack&& mini_pack,
    std::vector<host_asm::TuAsmInput>&& full_asm_inputs,
    std::shared_ptr<std::vector<char>> lazy_pch_src,
    std::shared_ptr<PreAssembledMiniWave> pre_asm)
{
    auto st = std::make_shared<WaveFinalizeState>();
    st->num_tus       = num_tus;
    st->pinned_ptr    = pinned_mini_base;
    st->owned_elf_buf = std::move(mini_base_buf);
    st->tu_off        = std::move(mini_tu_off);
    st->tu_size       = tu_size;
    st->tu_mode.assign(num_tus, 0);
    const auto& mp_ref = pre_asm ? pre_asm->mini_pack : mini_pack;
    for (const auto& sl : mp_ref.tus) st->tu_mode[sl.tu_id] = 1;
    for (const auto& fi : full_asm_inputs) st->tu_mode[fi.tu_id] = 2;
    st->mini_pack    = std::move(mini_pack);
    st->pre_asm      = std::move(pre_asm);
    st->full_inputs  = std::move(full_asm_inputs);
    st->lazy_pch_src = std::move(lazy_pch_src);

    std::vector<uint32_t> orig_map(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) {
        orig_map[i] = wave_orig_indices ? wave_orig_indices[i] : i;
    }

    out.async_finalize_hybrid_to_ram = [st, orig_map = std::move(orig_map)](
        std::vector<CompiledObjResult::HybridRamObj>& out_objs) -> bool
    {
        auto tf0 = std::chrono::high_resolution_clock::now();
        if (st->pre_asm) st->pre_asm->join();
        auto tf1 = std::chrono::high_resolution_clock::now();
        if (st->pre_asm && !st->pre_asm->all_ok.load()) return false;

        const uint8_t* base_elf = st->pinned_ptr ? st->pinned_ptr : st->owned_elf_buf.data();
        const bool allow_inproc = (getenv("GPUCC_NO_INPROC_ASM") == nullptr);
        const bool do_trace = (getenv("GPUCC_TRACE") != nullptr);
        const host_asm::MiniGasWavePack& mp = st->pre_asm ? st->pre_asm->mini_pack : st->mini_pack;

        size_t n_mini = mp.tus.size();
        size_t n_full = st->full_inputs.size();
        size_t total_jobs = n_full + n_mini;
        out_objs.clear();
        if (total_jobs == 0) return true;

        std::vector<size_t> mini_order(n_mini);
        for (size_t i = 0; i < n_mini; i++) mini_order[i] = i;
        if (!st->pre_asm) {
            std::sort(mini_order.begin(), mini_order.end(), [&](size_t a, size_t b) {
                const auto& sa = mp.tus[a];
                const auto& sb = mp.tus[b];
                uint64_t wa = (sa.top_asm_len > 0 ? 1000000ULL + (uint64_t)sa.top_asm_len : 0ULL) + (uint64_t)sa.func_cnt * 16ULL;
                uint64_t wb = (sb.top_asm_len > 0 ? 1000000ULL + (uint64_t)sb.top_asm_len : 0ULL) + (uint64_t)sb.func_cnt * 16ULL;
                return wa > wb;
            });
        }

        out_objs.resize(total_jobs);
        std::atomic<bool> ok{true};
        HybridStats stats;

        HybridWorkerPool::instance().run_sync(total_jobs, 48u, [&](size_t idx, WorkerScratch& ws) {
            if (idx < n_full) {
                const auto& fi = st->full_inputs[idx];
                const char* fake_src_base = fi.src_slice.data() - fi.pp_off;
                std::string gas = host_asm::serialize_tu_to_gas(fi, fake_src_base);
                ws.gas_obj.clear();
                if (!host_asm::assemble_gas_to_obj(gas, fi.tu_id, ws.gas_obj)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                auto& dst = out_objs[idx];
                dst.tu_id     = fi.tu_id;
                dst.orig_idx  = (fi.tu_id < orig_map.size()) ? orig_map[fi.tu_id] : fi.tu_id;
                dst.origin    = 2;
                dst.elf_bytes = ws.gas_obj;
            } else {
                size_t mi = mini_order[idx - n_full];
                const auto& sl = mp.tus[mi];
                if (st->pre_asm) {
                    const auto& pt = st->pre_asm->results[mi];
                    const uint8_t* cur_a = base_elf + st->tu_off[sl.tu_id];
                    size_t cur_a_sz = st->tu_size[sl.tu_id];
                    if (!merge_preassembled_tu_cached(cur_a, cur_a_sz, pt, sl.tu_id, ws)) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else if (!finalize_one_mini_tu(*st, sl, base_elf, allow_inproc, do_trace, stats, ws)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                auto& dst = out_objs[idx];
                dst.tu_id     = sl.tu_id;
                dst.orig_idx  = (sl.tu_id < orig_map.size()) ? orig_map[sl.tu_id] : sl.tu_id;
                dst.origin    = 1;
                dst.elf_bytes = std::move(ws.merged_obj);
            }
        });
        if (do_trace) {
            auto tf2 = std::chrono::high_resolution_clock::now();
            double join_ms  = std::chrono::duration<double, std::milli>(tf1 - tf0).count();
            double merge_ms = std::chrono::duration<double, std::milli>(tf2 - tf1).count();
            fprintf(stderr, "[TRACE-MINICACHE] join=%.2fms merge=%.2fms | mini(ram=%u shm=%u miss=%u) merged(hit=%u miss=%u)\n",
                    join_ms, merge_ms,
                    g_mc_stats.mini_ram_hits.exchange(0), g_mc_stats.mini_shm_hits.exchange(0),
                    g_mc_stats.mini_misses.exchange(0), g_mc_stats.merged_hits.exchange(0),
                    g_mc_stats.merged_misses.exchange(0));
            fflush(stderr);
        }
        return ok.load(std::memory_order_relaxed);
    };
}

} // namespace arch_d
