#include "host/vfs/persistent_cache.hpp"
#include "core/c_types.hpp"
#include "core/dev_utils.cuh"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace gpucc {
namespace cache {

namespace {

static constexpr uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static constexpr uint32_t VFS_CACHE_MAGIC   = 0x53465647u; // "GVFS"
static constexpr uint32_t VFS_CACHE_VERSION = 3u;
static constexpr uint32_t PCH_CACHE_MAGIC   = 0x48435047u; // "GPCH"
static constexpr uint32_t PCH_CACHE_VERSION = 2u;
static constexpr size_t   CACHE_MAX_ENTRIES = 128u;
static constexpr uint64_t CACHE_MAX_BYTES   = 6ULL * 1024ULL * 1024ULL * 1024ULL; // 6 GiB cap

struct CompilerBinSig {
    uint64_t exe_size = 0;
    uint64_t exe_mtime_sec = 0;
    uint64_t exe_mtime_nsec = 0;
    uint64_t abi_hash = 0;
};

const CompilerBinSig& get_compiler_bin_sig() {
    static CompilerBinSig sig = []() {
        CompilerBinSig s{};
        char exe[4096];
        ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (n > 0) {
            exe[n] = '\0';
            struct stat st{};
            if (::stat(exe, &st) == 0) {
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
        mix(sizeof(VfsFileEntry));
        mix(sizeof(VfsLookupSlot));
        mix(TU_SYM_HASH_CAP);
        mix(MAX_CUSTOM_SECS_TU);
        mix(MAX_CDATA_ITEMS_TU);
        s.abi_hash = h;
        return s;
    }();
    return sig;
}

bool pread_all(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < len) {
        ssize_t r = ::pread(fd, p + done, len - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

bool pwrite_all(int fd, const void* src, size_t len, uint64_t off) {
    const uint8_t* p = (const uint8_t*)src;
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

bool dir_under_quota(const std::string& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return false;
    size_t cnt = 0;
    uint64_t total_b = 0;
    struct dirent* de = nullptr;
    while ((de = ::readdir(d)) != nullptr) {
        if (de->d_name[0] == '.') continue;
        cnt++;
        if (cnt > CACHE_MAX_ENTRIES) { ::closedir(d); return false; }
        std::string full = dir + "/" + de->d_name;
        struct stat st{};
        if (::stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            total_b += (uint64_t)st.st_size;
            if (total_b > CACHE_MAX_BYTES) { ::closedir(d); return false; }
        }
    }
    ::closedir(d);
    return true;
}

std::string make_tmp_path(const std::string& dir, const std::string& name) {
    static std::atomic<uint64_t> s_seq{0};
    uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
    return dir + "/.tmp." + name + "." + std::to_string((long long)::getpid()) + "." + std::to_string((unsigned long long)seq);
}

void copy_file_atomic(const std::string& src_path, const std::string& dst_dir, const std::string& fname) {
    if (dst_dir.empty() || !ensure_dir_exists(dst_dir)) return;
    if (!dir_under_quota(dst_dir)) return;
    std::string final_path = dst_dir + "/" + fname;
    struct stat st_src{}, st_dst{};
    if (::stat(src_path.c_str(), &st_src) != 0 || !S_ISREG(st_src.st_mode)) return;
    if (::stat(final_path.c_str(), &st_dst) == 0 && st_dst.st_size == st_src.st_size) return;

    int sfd = ::open(src_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (sfd < 0) return;
    std::string tmp = make_tmp_path(dst_dir, fname);
    int dfd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (dfd < 0) { ::close(sfd); return; }

    std::vector<uint8_t> buf(2u * 1024u * 1024u);
    uint64_t off = 0;
    uint64_t rem = (uint64_t)st_src.st_size;
    bool ok = true;
    while (rem > 0) {
        size_t take = (rem < buf.size()) ? (size_t)rem : buf.size();
        if (!pread_all(sfd, buf.data(), take, off) || !pwrite_all(dfd, buf.data(), take, off)) {
            ok = false;
            break;
        }
        off += take;
        rem -= take;
    }
    ::close(sfd);
    if (::close(dfd) != 0) ok = false;
    if (ok) {
        if (::rename(tmp.c_str(), final_path.c_str()) != 0) ::unlink(tmp.c_str());
    } else {
        ::unlink(tmp.c_str());
    }
}

// Persistent Write-Combined Pinned Pool for H2D (4 threads x 2 x 2 MiB = 16 MiB)
struct WcH2dPool {
    static constexpr size_t N_THR   = 4u;
    static constexpr size_t CHUNK_B = 2u * 1024u * 1024u;

    std::mutex   mtx;
    uint8_t*     buf = nullptr;
    bool         pinned = false;
    cudaStream_t streams[N_THR] = {};
    cudaEvent_t  evs[N_THR][2]  = {};
    bool         inited = false;

    bool ensure_init() {
        if (inited) return true;
        const size_t total = N_THR * 2u * CHUNK_B;
        if (cudaHostAlloc(&buf, total, cudaHostAllocWriteCombined) == cudaSuccess) {
            pinned = true;
        } else {
            buf = (uint8_t*)std::malloc(total);
            pinned = false;
            if (!buf) return false;
        }
        for (size_t t = 0; t < N_THR; t++) {
            if (cudaStreamCreateWithFlags(&streams[t], cudaStreamNonBlocking) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&evs[t][0], cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&evs[t][1], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        inited = true;
        return true;
    }
};

WcH2dPool& global_wc_h2d_pool() {
    static WcH2dPool* p = new WcH2dPool();
    return *p;
}

// Persistent Cached Pinned Pool for D2H (2 threads x 2 x 2 MiB = 8 MiB)
struct CachedD2hPool {
    static constexpr size_t N_THR   = 2u;
    static constexpr size_t CHUNK_B = 2u * 1024u * 1024u;

    std::mutex   mtx;
    uint8_t*     buf = nullptr;
    bool         pinned = false;
    cudaStream_t streams[N_THR] = {};
    cudaEvent_t  evs[N_THR][2]  = {};
    bool         inited = false;

    bool ensure_init() {
        if (inited) return true;
        const size_t total = N_THR * 2u * CHUNK_B;
        if (cudaHostAlloc(&buf, total, cudaHostAllocDefault) == cudaSuccess) {
            pinned = true;
        } else {
            buf = (uint8_t*)std::malloc(total);
            pinned = false;
            if (!buf) return false;
        }
        for (size_t t = 0; t < N_THR; t++) {
            if (cudaStreamCreateWithFlags(&streams[t], cudaStreamNonBlocking) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&evs[t][0], cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&evs[t][1], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        inited = true;
        return true;
    }
};

CachedD2hPool& global_d2h_pool() {
    static CachedD2hPool* p = new CachedD2hPool();
    return *p;
}

// Simple binary serialization helpers for VFS metadata
struct BinWriter {
    std::vector<uint8_t> buf;
    template <typename T>
    void pod(const T& v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    void str(const std::string& s) {
        uint32_t n = (uint32_t)s.size();
        pod(n);
        if (n > 0) buf.insert(buf.end(), s.begin(), s.end());
    }
};

struct BinReader {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t pos = 0;

    template <typename T>
    bool pod(T& v) {
        if (pos + sizeof(T) > len) return false;
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
    bool str(std::string& s) {
        uint32_t n = 0;
        if (!pod(n) || pos + n > len) return false;
        s.assign(reinterpret_cast<const char*>(data + pos), n);
        pos += n;
        return true;
    }
};

struct VfsCacheFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t data_size;
    uint32_t paths_size;
    uint32_t num_files;
    uint32_t hash_cap;
    uint32_t num_inc_dirs;
    uint32_t predefs_len;
    uint32_t num_force_inc;
    int32_t  force_inc_fids[8];
    uint32_t pad0;
    uint64_t off_paths;
    uint64_t off_files;
    uint64_t off_hash;
    uint64_t off_inc_off;
    uint64_t off_inc_len;
    uint64_t off_predefs;
    uint64_t upload_total_bytes;
    uint64_t pch_sig_lo;
    uint64_t pch_sig_hi;
    uint64_t meta_bytes;
    uint64_t slab_file_off;
    uint64_t total_file_size;
};

struct PchSlabExtent {
    uint64_t file_off;
    uint64_t slab_off;
    uint64_t len;
};

struct PchCacheFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_pchs;
    uint32_t pch_max_jobs;
    uint32_t max_pch_syms;
    uint32_t compile_flags;
    uint32_t ts_src_size;
    uint32_t ts_total_tokens;
    uint32_t ts_has_line;
    uint32_t num_slab_extents;
    uint64_t total_slab;
    uint64_t slab_offs[16];
    uint64_t ts_file_offs[9];
    uint64_t total_file_size;
};

inline uint64_t align_up64(uint64_t v, uint64_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

std::string make_vfs_hex_key(const std::string& req_key) {
    Sha256 ctx;
    ctx.init();
    static const char kDomain[] = "GPUCC_VFS_CACHE_V1";
    ctx.update(kDomain, sizeof(kDomain) - 1);
    const auto& bs = get_compiler_bin_sig();
    ctx.update_u64(bs.exe_size);
    ctx.update_u64(bs.exe_mtime_sec);
    ctx.update_u64(bs.exe_mtime_nsec);
    ctx.update_u64(bs.abi_hash);
    ctx.update_u64((uint64_t)req_key.size());
    ctx.update(req_key.data(), req_key.size());
    return to_hex(ctx.final());
}

std::string make_pch_hex_key(
    uint32_t compile_flags, uint32_t num_pchs, uint64_t pch_sig_lo, uint64_t pch_sig_hi)
{
    Sha256 ctx;
    ctx.init();
    static const char kDomain[] = "GPUCC_MULTI_PCH_CACHE_V1";
    ctx.update(kDomain, sizeof(kDomain) - 1);
    const auto& bs = get_compiler_bin_sig();
    ctx.update_u64(bs.exe_size);
    ctx.update_u64(bs.exe_mtime_sec);
    ctx.update_u64(bs.exe_mtime_nsec);
    ctx.update_u64(bs.abi_hash);
    const auto& dev = gpu_dev_info();
    ctx.update_u32((uint32_t)dev.cc_major);
    ctx.update_u32((uint32_t)dev.cc_minor);
    ctx.update_u32(compile_flags);
    ctx.update_u32(num_pchs);
    ctx.update_u64(pch_sig_lo);
    ctx.update_u64(pch_sig_hi);
    return to_hex(ctx.final());
}

} // namespace

// ============================================================================
// Sha256 Implementation
// ============================================================================
void Sha256::init() {
    state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
    state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
    state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
    state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
    bitlen = 0;
    buflen = 0;
}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void Sha256::update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    bitlen += (uint64_t)len * 8ULL;
    if (buflen > 0) {
        size_t take = (len < (64u - buflen)) ? len : (64u - buflen);
        std::memcpy(buf + buflen, p, take);
        buflen += take; p += take; len -= take;
        if (buflen == 64u) { transform(buf); buflen = 0; }
    }
    while (len >= 64u) {
        transform(p);
        p += 64u; len -= 64u;
    }
    if (len > 0) {
        std::memcpy(buf, p, len);
        buflen = len;
    }
}

void Sha256::update_u32(uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu), (uint8_t)((v >> 24) & 0xFFu)
    };
    update(b, 4);
}

void Sha256::update_u64(uint64_t v) {
    update_u32((uint32_t)(v & 0xFFFFFFFFULL));
    update_u32((uint32_t)(v >> 32));
}

std::array<uint8_t, 32> Sha256::final() {
    buf[buflen++] = 0x80u;
    if (buflen > 56u) {
        while (buflen < 64u) buf[buflen++] = 0;
        transform(buf);
        buflen = 0;
    }
    while (buflen < 56u) buf[buflen++] = 0;
    for (int i = 0; i < 8; ++i) {
        buf[56 + i] = (uint8_t)((bitlen >> (56 - i * 8)) & 0xFFULL);
    }
    transform(buf);
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = (uint8_t)((state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(state[i] & 0xFFu);
    }
    return out;
}

std::string to_hex(const std::array<uint8_t, 32>& h) {
    static const char* kHex = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[i * 2]     = kHex[(h[i] >> 4) & 0xFu];
        s[i * 2 + 1] = kHex[h[i] & 0xFu];
    }
    return s;
}

bool is_cache_enabled() {
    const char* no = std::getenv("GPUCC_NO_CACHE");
    if (no && no[0] != '\0' && std::strcmp(no, "0") != 0 && std::strcmp(no, "false") != 0) {
        return false;
    }
    return true;
}

bool is_cold_cache() {
    const char* c = std::getenv("GPUCC_COLD_CACHE");
    if (c && c[0] != '\0' && std::strcmp(c, "0") != 0 && std::strcmp(c, "false") != 0) {
        return true;
    }
    return false;
}

std::string get_l1_cache_dir() {
    const char* d = std::getenv("GPUCC_CACHE_DIR");
    if (d && d[0] != '\0') return std::string(d);
    return "/dev/shm/gpucc_cache";
}

std::string get_l2_cache_dir() {
    const char* d = std::getenv("GPUCC_CACHE_DIR");
    if (d && d[0] != '\0') return std::string();
    if (is_cold_cache()) return std::string();
    const char* l2 = std::getenv("GPUCC_ENABLE_L2_CACHE");
    if (!l2 || l2[0] == '\0' || std::strcmp(l2, "0") == 0) return std::string();
    return "/var/tmp/gpucc_cache";
}

bool ensure_dir_exists(const std::string& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    for (size_t pos = 1; pos < path.size(); ++pos) {
        if (path[pos] == '/') {
            std::string sub = path.substr(0, pos);
            ::mkdir(sub.c_str(), 0755);
        }
    }
    if (::mkdir(path.c_str(), 0755) == 0) return true;
    return (errno == EEXIST);
}

// ============================================================================
// Parallel Write-Combined Pinned GDDR6X DMA Engine
// ============================================================================
void warm_wc_h2d_pool() {
    WcH2dPool& pool = global_wc_h2d_pool();
    std::lock_guard<std::mutex> lk(pool.mtx);
    (void)pool.ensure_init();
}

bool pread_to_vram_parallel(int fd, const std::vector<VramExtent>& extents, uint64_t file_total_size) {
    struct Chunk {
        uint64_t foff;
        uint8_t* dst;
        size_t   len;
    };
    std::vector<Chunk> chunks;
    size_t total_bytes = 0;
    for (const auto& e : extents) {
        if (e.len == 0 || !e.d_dst) continue;
        if (e.file_off > file_total_size || e.len > file_total_size - e.file_off) return false;
        total_bytes += e.len;
        for (size_t cur = 0; cur < e.len; cur += WcH2dPool::CHUNK_B) {
            size_t clen = std::min<size_t>(WcH2dPool::CHUNK_B, e.len - cur);
            chunks.push_back({e.file_off + cur, e.d_dst + cur, clen});
        }
    }
    if (chunks.empty()) return true;

    WcH2dPool& pool = global_wc_h2d_pool();
    std::lock_guard<std::mutex> lk(pool.mtx);
    if (!pool.ensure_init()) return false;

    const size_t n_threads = (total_bytes < 2u * 1024u * 1024u || chunks.size() <= 1u)
                                 ? 1u
                                 : std::min<size_t>(WcH2dPool::N_THR, chunks.size());

    std::atomic<bool> ok{true};
    std::atomic<size_t> next_idx{0};

    auto run_worker = [&](size_t t) {
        cudaSetDevice(0);
        cudaStream_t st_copy = pool.streams[t];
        uint8_t* pbuf[2] = {
            pool.buf + (t * 2u + 0u) * WcH2dPool::CHUNK_B,
            pool.buf + (t * 2u + 1u) * WcH2dPool::CHUNK_B
        };
        bool ev_pending[2] = {false, false};
        int b = 0;
        while (ok.load(std::memory_order_relaxed)) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= chunks.size()) break;
            const Chunk& ch = chunks[idx];
            if (ev_pending[b]) {
                if (cudaEventSynchronize(pool.evs[t][b]) != cudaSuccess) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
                ev_pending[b] = false;
            }
            if (!pread_all(fd, pbuf[b], ch.len, ch.foff)) {
                ok.store(false, std::memory_order_relaxed);
                break;
            }
            if (cudaMemcpyAsync(ch.dst, pbuf[b], ch.len, cudaMemcpyHostToDevice, st_copy) != cudaSuccess) {
                ok.store(false, std::memory_order_relaxed);
                break;
            }
            cudaEventRecord(pool.evs[t][b], st_copy);
            ev_pending[b] = true;
            b ^= 1;
        }
        if (cudaStreamSynchronize(st_copy) != cudaSuccess) {
            ok.store(false, std::memory_order_relaxed);
        }
    };

    if (n_threads == 1u) {
        run_worker(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t t = 0; t < n_threads; t++) {
            workers.emplace_back(run_worker, t);
        }
        for (auto& w : workers) w.join();
    }
    return ok.load(std::memory_order_relaxed);
}

bool mem_to_vram_parallel(const void* src, uint8_t* d_dst, size_t bytes) {
    if (bytes == 0 || !src || !d_dst) return true;
    WcH2dPool& pool = global_wc_h2d_pool();
    std::lock_guard<std::mutex> lk(pool.mtx);
    if (!pool.ensure_init()) return false;

    const uint8_t* sp = static_cast<const uint8_t*>(src);
    const size_t n_chunks = (bytes + WcH2dPool::CHUNK_B - 1u) / WcH2dPool::CHUNK_B;
    const size_t n_threads = (bytes < 4u * 1024u * 1024u || n_chunks <= 1u)
                                 ? 1u
                                 : std::min<size_t>(WcH2dPool::N_THR, n_chunks);

    std::atomic<bool> ok{true};
    std::atomic<size_t> next_c{0};

    auto run_worker = [&](size_t t) {
        cudaSetDevice(0);
        cudaStream_t st_copy = pool.streams[t];
        uint8_t* pbuf[2] = {
            pool.buf + (t * 2u + 0u) * WcH2dPool::CHUNK_B,
            pool.buf + (t * 2u + 1u) * WcH2dPool::CHUNK_B
        };
        bool ev_pending[2] = {false, false};
        int b = 0;
        while (ok.load(std::memory_order_relaxed)) {
            size_t ci = next_c.fetch_add(1, std::memory_order_relaxed);
            if (ci >= n_chunks) break;
            size_t off = ci * WcH2dPool::CHUNK_B;
            size_t len = std::min<size_t>(WcH2dPool::CHUNK_B, bytes - off);
            if (ev_pending[b]) {
                if (cudaEventSynchronize(pool.evs[t][b]) != cudaSuccess) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
                ev_pending[b] = false;
            }
            std::memcpy(pbuf[b], sp + off, len);
            if (cudaMemcpyAsync(d_dst + off, pbuf[b], len, cudaMemcpyHostToDevice, st_copy) != cudaSuccess) {
                ok.store(false, std::memory_order_relaxed);
                break;
            }
            cudaEventRecord(pool.evs[t][b], st_copy);
            ev_pending[b] = true;
            b ^= 1;
        }
        if (cudaStreamSynchronize(st_copy) != cudaSuccess) {
            ok.store(false, std::memory_order_relaxed);
        }
    };

    if (n_threads == 1u) {
        run_worker(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t t = 0; t < n_threads; t++) {
            workers.emplace_back(run_worker, t);
        }
        for (auto& w : workers) w.join();
    }
    return ok.load(std::memory_order_relaxed);
}

bool vram_to_file_parallel(int fd, const std::vector<VramExtent>& extents) {
    struct Chunk {
        uint64_t foff;
        const uint8_t* src;
        size_t len;
    };
    std::vector<Chunk> chunks;
    size_t total_bytes = 0;
    for (const auto& e : extents) {
        if (e.len == 0 || !e.d_dst) continue;
        total_bytes += e.len;
        for (size_t cur = 0; cur < e.len; cur += CachedD2hPool::CHUNK_B) {
            size_t clen = std::min<size_t>(CachedD2hPool::CHUNK_B, e.len - cur);
            chunks.push_back({e.file_off + cur, e.d_dst + cur, clen});
        }
    }
    if (chunks.empty()) return true;

    CachedD2hPool& pool = global_d2h_pool();
    std::lock_guard<std::mutex> lk(pool.mtx);
    if (!pool.ensure_init()) return false;

    const size_t n_threads = (total_bytes < 4u * 1024u * 1024u || chunks.size() <= 1u)
                                 ? 1u
                                 : std::min<size_t>(CachedD2hPool::N_THR, chunks.size());

    std::atomic<bool> ok{true};
    std::atomic<size_t> next_idx{0};

    auto run_worker = [&](size_t t) {
        cudaSetDevice(0);
        cudaStream_t st_copy = pool.streams[t];
        uint8_t* pbuf[2] = {
            pool.buf + (t * 2u + 0u) * CachedD2hPool::CHUNK_B,
            pool.buf + (t * 2u + 1u) * CachedD2hPool::CHUNK_B
        };
        Chunk pending_ch[2]{};
        bool has_pending[2] = {false, false};
        int cur = 0;

        while (ok.load(std::memory_order_relaxed)) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= chunks.size()) break;
            const Chunk& ch = chunks[idx];
            // Wait & flush previous chunk in this slot before reusing it
            if (has_pending[cur]) {
                if (cudaEventSynchronize(pool.evs[t][cur]) != cudaSuccess ||
                    !pwrite_all(fd, pbuf[cur], pending_ch[cur].len, pending_ch[cur].foff)) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
                has_pending[cur] = false;
            }
            if (cudaMemcpyAsync(pbuf[cur], ch.src, ch.len, cudaMemcpyDeviceToHost, st_copy) != cudaSuccess) {
                ok.store(false, std::memory_order_relaxed);
                break;
            }
            cudaEventRecord(pool.evs[t][cur], st_copy);
            pending_ch[cur] = ch;
            has_pending[cur] = true;
            cur ^= 1;
        }
        for (int s = 0; s < 2 && ok.load(std::memory_order_relaxed); s++) {
            int slot = (cur + s) & 1;
            if (has_pending[slot]) {
                if (cudaEventSynchronize(pool.evs[t][slot]) != cudaSuccess ||
                    !pwrite_all(fd, pbuf[slot], pending_ch[slot].len, pending_ch[slot].foff)) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        }
    };

    if (n_threads == 1u) {
        run_worker(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t t = 0; t < n_threads; t++) {
            workers.emplace_back(run_worker, t);
        }
        for (auto& w : workers) w.join();
    }
    return ok.load(std::memory_order_relaxed);
}

// ============================================================================
// Persistent Validated VFS Snapshot Cache
// ============================================================================
PersistentVfsHandle::~PersistentVfsHandle() {
    close_fd();
}

void PersistentVfsHandle::close_fd() {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool try_open_and_validate_persistent_vfs(
    const std::string& req_key,
    PersistentVfsHandle& out_handle)
{
    out_handle.close_fd();
    if (!is_cache_enabled() || is_cold_cache() || req_key.empty()) return false;

    std::string hex = make_vfs_hex_key(req_key);
    std::string fname = "vfs_" + hex + ".gvfs";
    std::string l1_dir = get_l1_cache_dir();
    std::string l2_dir = get_l2_cache_dir();

    int fd = -1;
    bool from_l2 = false;
    std::string l2_path;
    if (!l1_dir.empty()) {
        fd = ::open((l1_dir + "/" + fname).c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0 && !l2_dir.empty()) {
        l2_path = l2_dir + "/" + fname;
        fd = ::open(l2_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) from_l2 = true;
    }
    if (fd < 0) return false;

    struct stat st{};
    VfsCacheFileHeader hdr{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        (uint64_t)st.st_size < sizeof(hdr) ||
        !pread_all(fd, &hdr, sizeof(hdr), 0) ||
        hdr.magic != VFS_CACHE_MAGIC ||
        hdr.version != VFS_CACHE_VERSION ||
        hdr.total_file_size != (uint64_t)st.st_size ||
        hdr.upload_total_bytes == 0 ||
        hdr.slab_file_off + hdr.upload_total_bytes > hdr.total_file_size ||
        hdr.meta_bytes > (64ULL << 20) ||
        sizeof(hdr) + hdr.meta_bytes > hdr.slab_file_off) {
        ::close(fd);
        return false;
    }

    std::vector<uint8_t> meta(hdr.meta_bytes);
    if (hdr.meta_bytes > 0 && !pread_all(fd, meta.data(), meta.size(), sizeof(hdr))) {
        ::close(fd);
        return false;
    }

    BinReader br{meta.data(), meta.size(), 0};
    uint32_t nf = 0, nd = 0, ntu = 0, nw = 0, na = 0, ng = 0, ns = 0, npid = 0;
    if (!br.pod(nf) || !br.pod(nd) || !br.pod(ntu) || !br.pod(nw) ||
        !br.pod(na) || !br.pod(ng) || !br.pod(ns) || !br.pod(npid)) {
        ::close(fd);
        return false;
    }

    out_handle.tracked_files.resize(nf);
    for (uint32_t i = 0; i < nf; i++) {
        auto& tf = out_handle.tracked_files[i];
        uint8_t flags = 0;
        if (!br.str(tf.path) || !br.pod(tf.st_dev) || !br.pod(tf.st_ino) ||
            !br.pod(tf.st_size) || !br.pod(tf.mtime_sec) || !br.pod(tf.mtime_nsec) ||
            !br.pod(tf.content_hash) || !br.pod(flags)) {
            ::close(fd);
            return false;
        }
        tf.has_volatile_builtin = (flags & 1u) != 0u;
        tf.has_dynamic_include  = (flags & 2u) != 0u;
    }
    out_handle.tracked_dirs.resize(nd);
    for (uint32_t i = 0; i < nd; i++) {
        auto& td = out_handle.tracked_dirs[i];
        uint8_t ex = 0;
        if (!br.str(td.path) || !br.pod(ex) || !br.pod(td.st_dev) || !br.pod(td.st_ino) ||
            !br.pod(td.mtime_sec) || !br.pod(td.mtime_nsec)) {
            ::close(fd);
            return false;
        }
        td.exists = (ex != 0);
    }

    // Validate EVERY tracked file & directory against current disk state before accepting!
    build_tracked_validation_plan(
        out_handle.tracked_files, out_handle.tracked_dirs,
        out_handle.dir_file_order, out_handle.val_units);
    if (!validate_tracked_disk_unchanged(
            out_handle.tracked_files, out_handle.tracked_dirs,
            out_handle.dir_file_order, out_handle.val_units)) {
        ::close(fd);
        return false;
    }

    out_handle.all_tu_fids.resize(ntu);
    for (uint32_t i = 0; i < ntu; i++) {
        if (!br.pod(out_handle.all_tu_fids[i])) { ::close(fd); return false; }
    }
    out_handle.tu_tail_weights.resize(nw);
    for (uint32_t i = 0; i < nw; i++) {
        if (!br.pod(out_handle.tu_tail_weights[i])) { ::close(fd); return false; }
    }
    out_handle.pch_plan.anchor_fids.resize(na);
    for (uint32_t i = 0; i < na; i++) {
        if (!br.pod(out_handle.pch_plan.anchor_fids[i])) { ::close(fd); return false; }
    }
    out_handle.pch_plan.anchor_groups.resize(ng);
    for (uint32_t i = 0; i < ng; i++) {
        uint32_t glen = 0;
        if (!br.pod(glen)) { ::close(fd); return false; }
        out_handle.pch_plan.anchor_groups[i].resize(glen);
        for (uint32_t j = 0; j < glen; j++) {
            if (!br.pod(out_handle.pch_plan.anchor_groups[i][j])) { ::close(fd); return false; }
        }
    }
    out_handle.pch_plan.synth_fids.resize(ns);
    for (uint32_t i = 0; i < ns; i++) {
        if (!br.pod(out_handle.pch_plan.synth_fids[i])) { ::close(fd); return false; }
    }
    out_handle.pch_plan.tu_pch_id.resize(npid);
    for (uint32_t i = 0; i < npid; i++) {
        if (!br.pod(out_handle.pch_plan.tu_pch_id[i])) { ::close(fd); return false; }
    }
    uint32_t npcs = 0, ntud = 0;
    if (!br.pod(npcs) || !br.pod(ntud)) { ::close(fd); return false; }
    out_handle.pch_closure_sigs.resize(npcs);
    for (uint32_t i = 0; i < npcs; i++) {
        if (!br.pod(out_handle.pch_closure_sigs[i].lo) ||
            !br.pod(out_handle.pch_closure_sigs[i].hi)) { ::close(fd); return false; }
    }
    out_handle.tu_deps.resize(ntud);
    for (uint32_t i = 0; i < ntud; i++) {
        uint8_t dflags = 0;
        if (!br.pod(out_handle.tu_deps[i].hash_lo) ||
            !br.pod(out_handle.tu_deps[i].hash_hi) ||
            !br.pod(dflags)) { ::close(fd); return false; }
        out_handle.tu_deps[i].has_volatile_builtin = (dflags & 1u) != 0u;
        out_handle.tu_deps[i].has_dynamic_include  = (dflags & 2u) != 0u;
    }

    out_handle.fd                 = fd;
    out_handle.from_l2            = from_l2;
    out_handle.hex_key            = std::move(hex);
    out_handle.l2_path            = std::move(l2_path);
    out_handle.data_size          = hdr.data_size;
    out_handle.paths_size         = hdr.paths_size;
    out_handle.num_files          = hdr.num_files;
    out_handle.hash_cap           = hdr.hash_cap;
    out_handle.num_inc_dirs       = hdr.num_inc_dirs;
    out_handle.predefs_len        = hdr.predefs_len;
    out_handle.num_force_inc      = hdr.num_force_inc;
    for (int k = 0; k < 8; k++) out_handle.force_inc_fids[k] = hdr.force_inc_fids[k];
    out_handle.off_paths          = hdr.off_paths;
    out_handle.off_files          = hdr.off_files;
    out_handle.off_hash           = hdr.off_hash;
    out_handle.off_inc_off        = hdr.off_inc_off;
    out_handle.off_inc_len        = hdr.off_inc_len;
    out_handle.off_predefs        = hdr.off_predefs;
    out_handle.upload_total_bytes = hdr.upload_total_bytes;
    out_handle.slab_file_off      = hdr.slab_file_off;
    out_handle.total_file_size    = hdr.total_file_size;
    out_handle.pch_sig_lo         = hdr.pch_sig_lo;
    out_handle.pch_sig_hi         = hdr.pch_sig_hi;
    return true;
}

bool upload_persistent_vfs(
    PersistentVfsHandle& h,
    GpuVfs& out_vfs,
    PersistentVfsSlab* slab)
{
    if (h.fd < 0 || h.upload_total_bytes == 0) return false;

    char* d_slab = nullptr;
    if (slab) {
        d_slab = slab->ensure(h.upload_total_bytes, true);
    } else {
        if (cudaMalloc(&d_slab, h.upload_total_bytes) != cudaSuccess) {
            h.close_fd();
            return false;
        }
    }

    std::vector<VramExtent> exts;
    exts.push_back({h.slab_file_off, (uint8_t*)d_slab, (size_t)h.upload_total_bytes});
    bool ok = pread_to_vram_parallel(h.fd, exts, h.total_file_size);
    h.close_fd();

    if (!ok) {
        if (!slab && d_slab) cudaFree(d_slab);
        return false;
    }

    if (h.from_l2) {
        copy_file_atomic(h.l2_path, get_l1_cache_dir(), "vfs_" + h.hex_key + ".gvfs");
    }

    std::memset(&out_vfs, 0, sizeof(out_vfs));
    out_vfs.data_size     = h.data_size;
    out_vfs.paths_size    = h.paths_size;
    out_vfs.num_files     = h.num_files;
    out_vfs.hash_cap      = h.hash_cap;
    out_vfs.num_inc_dirs  = h.num_inc_dirs;
    out_vfs.predefs_len   = h.predefs_len;
    out_vfs.d_data        = d_slab;
    out_vfs.d_paths       = d_slab + h.off_paths;
    out_vfs.d_files       = (VfsFileEntry*)(d_slab + h.off_files);
    out_vfs.d_hash        = (VfsLookupSlot*)(d_slab + h.off_hash);
    out_vfs.d_inc_off     = (uint32_t*)(d_slab + h.off_inc_off);
    out_vfs.d_inc_len     = (uint32_t*)(d_slab + h.off_inc_len);
    out_vfs.d_predefs     = d_slab + h.off_predefs;
    out_vfs.d_keys        = out_vfs.d_paths;
    out_vfs.num_force_inc = (h.num_force_inc < 8u) ? h.num_force_inc : 8u;
    for (uint32_t k = 0; k < out_vfs.num_force_inc; k++) {
        out_vfs.force_inc_fids[k] = h.force_inc_fids[k];
    }
    return true;
}

void save_persistent_vfs(
    const std::string& req_key,
    const HostVfsBuilder& vfs_b,
    const std::vector<VfsTrackedFile>& tracked_files,
    const std::vector<VfsTrackedDir>&  tracked_dirs,
    const std::vector<int32_t>&        all_tu_fids,
    const std::vector<uint64_t>&       tu_tail_weights,
    const MultiPchPlan&                pch_plan,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    const std::vector<PchClosureSig>* pch_closure_sigs,
    const std::vector<TuDepInfo>* tu_deps)
{
    if (!is_cache_enabled() || req_key.empty() || !vfs_b.upload_ptr || vfs_b.upload_total_bytes == 0) return;
    // Only persist substantial multi-file VFS trees (>= 64 files or >= 2 MiB) so tiny single-file compiles stay lean
    if (vfs_b.files.size() < 64u && vfs_b.upload_total_bytes < (2ULL * 1024 * 1024)) return;

    std::string hex = make_vfs_hex_key(req_key);
    std::string fname = "vfs_" + hex + ".gvfs";
    std::string l1_dir = get_l1_cache_dir();
    std::string l2_dir = get_l2_cache_dir();

    BinWriter bw;
    bw.buf.reserve(tracked_files.size() * 72u + tracked_dirs.size() * 48u + 4096u);
    bw.pod((uint32_t)tracked_files.size());
    bw.pod((uint32_t)tracked_dirs.size());
    bw.pod((uint32_t)all_tu_fids.size());
    bw.pod((uint32_t)tu_tail_weights.size());
    bw.pod((uint32_t)pch_plan.anchor_fids.size());
    bw.pod((uint32_t)pch_plan.anchor_groups.size());
    bw.pod((uint32_t)pch_plan.synth_fids.size());
    bw.pod((uint32_t)pch_plan.tu_pch_id.size());

    for (const auto& tf : tracked_files) {
        bw.str(tf.path);
        bw.pod(tf.st_dev); bw.pod(tf.st_ino); bw.pod(tf.st_size);
        bw.pod(tf.mtime_sec); bw.pod(tf.mtime_nsec);
        bw.pod(tf.content_hash);
        uint8_t flags = (tf.has_volatile_builtin ? 1u : 0u) | (tf.has_dynamic_include ? 2u : 0u);
        bw.pod(flags);
    }
    for (const auto& td : tracked_dirs) {
        bw.str(td.path);
        uint8_t ex = td.exists ? 1u : 0u;
        bw.pod(ex);
        bw.pod(td.st_dev); bw.pod(td.st_ino);
        bw.pod(td.mtime_sec); bw.pod(td.mtime_nsec);
    }
    for (int32_t v : all_tu_fids) bw.pod(v);
    for (uint64_t v : tu_tail_weights) bw.pod(v);
    for (int32_t v : pch_plan.anchor_fids) bw.pod(v);
    for (const auto& grp : pch_plan.anchor_groups) {
        bw.pod((uint32_t)grp.size());
        for (int32_t v : grp) bw.pod(v);
    }
    for (int32_t v : pch_plan.synth_fids) bw.pod(v);
    for (int8_t v : pch_plan.tu_pch_id) bw.pod(v);
    uint32_t npcs = pch_closure_sigs ? (uint32_t)pch_closure_sigs->size() : 0u;
    uint32_t ntud = tu_deps ? (uint32_t)tu_deps->size() : 0u;
    bw.pod(npcs);
    bw.pod(ntud);
    for (uint32_t i = 0; i < npcs; i++) {
        bw.pod((*pch_closure_sigs)[i].lo);
        bw.pod((*pch_closure_sigs)[i].hi);
    }
    for (uint32_t i = 0; i < ntud; i++) {
        bw.pod((*tu_deps)[i].hash_lo);
        bw.pod((*tu_deps)[i].hash_hi);
        uint8_t dflags = ((*tu_deps)[i].has_volatile_builtin ? 1u : 0u) |
                         ((*tu_deps)[i].has_dynamic_include  ? 2u : 0u);
        bw.pod(dflags);
    }

    VfsCacheFileHeader hdr{};
    hdr.magic              = VFS_CACHE_MAGIC;
    hdr.version            = VFS_CACHE_VERSION;
    hdr.data_size          = vfs_b.raw_data_size;
    hdr.paths_size         = (uint32_t)vfs_b.paths_buf.size();
    hdr.num_files          = (uint32_t)vfs_b.files.size();
    hdr.hash_cap           = vfs_b.built_hash_cap;
    hdr.num_inc_dirs       = (uint32_t)vfs_b.inc_dirs.size();
    hdr.predefs_len        = (uint32_t)vfs_b.predefs.size();
    hdr.num_force_inc      = (uint32_t)(vfs_b.built_force_fids.size() < 8u ? vfs_b.built_force_fids.size() : 8u);
    for (uint32_t k = 0; k < hdr.num_force_inc; k++) hdr.force_inc_fids[k] = vfs_b.built_force_fids[k];
    hdr.off_paths          = vfs_b.off_paths;
    hdr.off_files          = vfs_b.off_files;
    hdr.off_hash           = vfs_b.off_hash;
    hdr.off_inc_off        = vfs_b.off_inc_off;
    hdr.off_inc_len        = vfs_b.off_inc_len;
    hdr.off_predefs        = vfs_b.off_predefs;
    hdr.upload_total_bytes = vfs_b.upload_total_bytes;
    hdr.pch_sig_lo         = pch_sig_lo;
    hdr.pch_sig_hi         = pch_sig_hi;
    hdr.meta_bytes         = bw.buf.size();
    hdr.slab_file_off      = align_up64(sizeof(hdr) + hdr.meta_bytes, 4096u);
    hdr.total_file_size    = hdr.slab_file_off + hdr.upload_total_bytes;

    auto write_to_dir = [&](const std::string& dir) {
        if (dir.empty() || !ensure_dir_exists(dir) || !dir_under_quota(dir)) return;
        std::string final_path = dir + "/" + fname;
        std::string tmp = make_tmp_path(dir, fname);
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) return;
        bool ok = pwrite_all(fd, &hdr, sizeof(hdr), 0) &&
                  (bw.buf.empty() || pwrite_all(fd, bw.buf.data(), bw.buf.size(), sizeof(hdr))) &&
                  pwrite_all(fd, vfs_b.upload_ptr, vfs_b.upload_total_bytes, hdr.slab_file_off);
        if (::close(fd) != 0) ok = false;
        if (ok) {
            if (::rename(tmp.c_str(), final_path.c_str()) != 0) ::unlink(tmp.c_str());
        } else {
            ::unlink(tmp.c_str());
        }
    };

    write_to_dir(l1_dir);
    if (!l2_dir.empty() && l2_dir != l1_dir) {
        write_to_dir(l2_dir);
    }
}

// ============================================================================
// Persistent Multi-PCH Cache (Sparse-Compacted d_slab + pch_ts + CPU Rebase)
// ============================================================================
PersistentPchLoadJob::~PersistentPchLoadJob() {
    cleanup();
}

void PersistentPchLoadJob::cleanup() {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
    if (memset_done_ev) {
        cudaEventDestroy(memset_done_ev);
        memset_done_ev = nullptr;
    }
}

bool prepare_persistent_pch_load(
    uint32_t compile_flags,
    uint32_t num_pchs,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    GpuPchContext& out_pch,
    PersistentPchLoadJob& out_job)
{
    out_job.cleanup();
    if (!is_cache_enabled() || is_cold_cache() || num_pchs == 0) return false;
    if (pch_sig_lo == 0 && pch_sig_hi == 0) return false;

    std::string hex = make_pch_hex_key(compile_flags, num_pchs, pch_sig_lo, pch_sig_hi);
    std::string fname = "pch_" + hex + ".gpch";
    std::string l1_dir = get_l1_cache_dir();
    std::string l2_dir = get_l2_cache_dir();

    int fd = -1;
    bool from_l2 = false;
    std::string l2_path;
    if (!l1_dir.empty()) {
        fd = ::open((l1_dir + "/" + fname).c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0 && !l2_dir.empty()) {
        l2_path = l2_dir + "/" + fname;
        fd = ::open(l2_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) from_l2 = true;
    }
    if (fd < 0) return false;

    struct stat st{};
    PchCacheFileHeader hdr{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        (uint64_t)st.st_size < sizeof(hdr) ||
        !pread_all(fd, &hdr, sizeof(hdr), 0) ||
        hdr.magic != PCH_CACHE_MAGIC ||
        hdr.version != PCH_CACHE_VERSION ||
        hdr.num_pchs != num_pchs ||
        hdr.compile_flags != compile_flags ||
        hdr.total_file_size != (uint64_t)st.st_size ||
        hdr.total_slab == 0 ||
        hdr.num_slab_extents > 4096u) {
        ::close(fd);
        return false;
    }

    const uint32_t K = hdr.num_pchs;
    std::vector<TuEnv> h_envs(K);
    std::vector<uint32_t> h_fcnt(K);
    std::vector<PchSlabExtent> slab_exts(hdr.num_slab_extents);
    uint64_t off = sizeof(hdr);
    if (!pread_all(fd, h_envs.data(), sizeof(TuEnv) * K, off)) { ::close(fd); return false; }
    off += sizeof(TuEnv) * K;
    if (!pread_all(fd, h_fcnt.data(), sizeof(uint32_t) * K, off)) { ::close(fd); return false; }
    off += sizeof(uint32_t) * K;
    if (hdr.num_slab_extents > 0 &&
        !pread_all(fd, slab_exts.data(), sizeof(PchSlabExtent) * hdr.num_slab_extents, off)) {
        ::close(fd);
        return false;
    }

    // Allocate pch_ts arrays (matching gpu_release_multi_pch individual cudaFree calls!)
    out_pch = {};
    uint32_t src_sz = hdr.ts_src_size;
    uint32_t ntok   = hdr.ts_total_tokens;
    size_t src_alloc = (size_t)src_sz + 64u;
    size_t tok_alloc = (ntok > 0u) ? (size_t)ntok : 1u;

    auto fail_alloc = [&]() -> bool {
        gpu_release_multi_pch(out_pch);
        ::close(fd);
        return false;
    };

    if (cudaMalloc(&out_pch.pch_ts.d_src, src_alloc) != cudaSuccess) return fail_alloc();
    if (cudaMalloc(&out_pch.pch_ts.d_kind,  tok_alloc * sizeof(uint8_t))  != cudaSuccess) return fail_alloc();
    if (cudaMalloc(&out_pch.pch_ts.d_off,   tok_alloc * sizeof(uint32_t)) != cudaSuccess) return fail_alloc();
    if (cudaMalloc(&out_pch.pch_ts.d_len,   tok_alloc * sizeof(uint32_t)) != cudaSuccess) return fail_alloc();
    if (cudaMalloc(&out_pch.pch_ts.d_val,   tok_alloc * sizeof(uint64_t)) != cudaSuccess) return fail_alloc();
    if (cudaMalloc(&out_pch.pch_ts.d_flags, tok_alloc * sizeof(uint16_t)) != cudaSuccess) return fail_alloc();
    if (cudaMalloc(&out_pch.pch_ts.d_match, tok_alloc * sizeof(uint32_t)) != cudaSuccess) return fail_alloc();
    if (cudaMalloc(&out_pch.pch_ts.d_depth, tok_alloc * sizeof(int32_t))  != cudaSuccess) return fail_alloc();
    if (hdr.ts_has_line) {
        if (cudaMalloc(&out_pch.pch_ts.d_line, tok_alloc * sizeof(uint32_t)) != cudaSuccess) return fail_alloc();
    } else {
        out_pch.pch_ts.d_line = nullptr;
    }
    out_pch.pch_ts.src_size     = src_sz;
    out_pch.pch_ts.src_cap      = (uint32_t)src_alloc;
    out_pch.pch_ts.total_tokens = ntok;
    out_pch.pch_ts.cap_tokens   = (uint32_t)tok_alloc;

    // Allocate single contiguous d_slab
    uint8_t* d_slab = nullptr;
    if (cudaMalloc(&d_slab, (size_t)hdr.total_slab) != cudaSuccess) return fail_alloc();

    out_pch.d_slab_types   = d_slab + hdr.slab_offs[0];
    out_pch.d_slab_fields  = d_slab + hdr.slab_offs[1];
    out_pch.d_slab_params  = d_slab + hdr.slab_offs[2];
    out_pch.d_slab_rodata  = d_slab + hdr.slab_offs[3];
    out_pch.d_slab_drelocs = d_slab + hdr.slab_offs[4];
    out_pch.d_slab_synth   = d_slab + hdr.slab_offs[5];
    out_pch.d_slab_csecs   = d_slab + hdr.slab_offs[6];
    out_pch.d_slab_cdata   = d_slab + hdr.slab_offs[7];
    out_pch.d_slab_asmtxt  = d_slab + hdr.slab_offs[8];
    out_pch.d_pch_envs     = d_slab + hdr.slab_offs[9];
    out_pch.d_pch_raw_jobs = d_slab + hdr.slab_offs[10];
    out_pch.d_slab_shash   = d_slab + hdr.slab_offs[11];
    out_pch.d_slab_thash   = d_slab + hdr.slab_offs[12];
    out_pch.d_slab_data    = d_slab + hdr.slab_offs[13];
    out_pch.d_slab_syms    = d_slab + hdr.slab_offs[14];
    out_pch.d_pch_fcnt     = (uint32_t*)(d_slab + hdr.slab_offs[15]);
    out_pch.num_pchs       = K;
    out_pch.pch_max_jobs   = hdr.pch_max_jobs;
    out_pch.max_pch_syms   = hdr.max_pch_syms;

    // Zero entire d_slab on GPU (~0.13ms on 936 GB/s GDDR6X!) so sparse tails are bit-clean
    if (cudaMemsetAsync(d_slab, 0, (size_t)hdr.total_slab, 0) != cudaSuccess) return fail_alloc();

    // Rebase all 18 pointer fields in h_envs[0..K-1] on CPU (takes ~2 microseconds!)
    for (uint32_t k = 0; k < K; k++) {
        TuEnv& e = h_envs[k];
        e.types       = (TypeRec*)out_pch.d_slab_types     + (size_t)k * e.max_types;
        e.fields      = (FieldRec*)out_pch.d_slab_fields   + (size_t)k * e.max_fields;
        e.params      = (FuncParamRec*)out_pch.d_slab_params + (size_t)k * e.max_params;
        e.syms        = (SymRec*)out_pch.d_slab_syms       + (size_t)k * e.max_syms;
        e.sym_hash    = (int32_t*)out_pch.d_slab_shash     + (size_t)k * TU_SYM_HASH_CAP;
        e.tag_hash    = (int32_t*)out_pch.d_slab_thash     + (size_t)k * TU_SYM_HASH_CAP;
        e.rodata      = (uint8_t*)out_pch.d_slab_rodata    + (size_t)k * e.rodata_cap;
        e.data        = (uint8_t*)out_pch.d_slab_data      + (size_t)k * e.data_cap;
        e.data_relocs = (RelocRec*)out_pch.d_slab_drelocs  + (size_t)k * e.max_data_relocs;
        e.synth_names = (char*)out_pch.d_slab_synth        + (size_t)k * e.synth_cap;
        e.custom_secs = (CustomSecRec*)out_pch.d_slab_csecs + (size_t)k * e.max_custom_secs;
        e.cdata_items = (CustomDataItem*)out_pch.d_slab_cdata + (size_t)k * e.max_cdata_items;
        e.asm_text    = (char*)out_pch.d_slab_asmtxt       + (size_t)k * e.asm_text_cap;
        e.hot_cache   = nullptr;
        e.wave_src    = out_pch.pch_ts.d_src;
        e.pch_src     = out_pch.pch_ts.d_src;
        e.diags       = nullptr;
        e.diag_cnt    = nullptr;
    }
    if (cudaMemcpyAsync(out_pch.d_pch_envs, h_envs.data(), sizeof(TuEnv) * K, cudaMemcpyHostToDevice, 0) != cudaSuccess ||
        cudaMemcpyAsync(out_pch.d_pch_fcnt, h_fcnt.data(), sizeof(uint32_t) * K, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        return fail_alloc();
    }
    if (cudaEventCreateWithFlags(&out_job.memset_done_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventRecord(out_job.memset_done_ev, 0) != cudaSuccess) {
        out_job.cleanup();
        return fail_alloc();
    }

    // Build VRAM extent list for parallel WC-pinned pread + H2D DMA
    out_job.extents.clear();
    out_job.extents.reserve(9u + slab_exts.size());
    if (src_sz > 0) out_job.extents.push_back({hdr.ts_file_offs[0], (uint8_t*)out_pch.pch_ts.d_src, (size_t)src_sz});
    if (ntok > 0) {
        out_job.extents.push_back({hdr.ts_file_offs[1], (uint8_t*)out_pch.pch_ts.d_kind,  (size_t)ntok * sizeof(uint8_t)});
        out_job.extents.push_back({hdr.ts_file_offs[2], (uint8_t*)out_pch.pch_ts.d_off,   (size_t)ntok * sizeof(uint32_t)});
        out_job.extents.push_back({hdr.ts_file_offs[3], (uint8_t*)out_pch.pch_ts.d_len,   (size_t)ntok * sizeof(uint32_t)});
        out_job.extents.push_back({hdr.ts_file_offs[4], (uint8_t*)out_pch.pch_ts.d_val,   (size_t)ntok * sizeof(uint64_t)});
        out_job.extents.push_back({hdr.ts_file_offs[5], (uint8_t*)out_pch.pch_ts.d_flags, (size_t)ntok * sizeof(uint16_t)});
        out_job.extents.push_back({hdr.ts_file_offs[6], (uint8_t*)out_pch.pch_ts.d_match, (size_t)ntok * sizeof(uint32_t)});
        out_job.extents.push_back({hdr.ts_file_offs[7], (uint8_t*)out_pch.pch_ts.d_depth, (size_t)ntok * sizeof(int32_t)});
        if (hdr.ts_has_line && out_pch.pch_ts.d_line) {
            out_job.extents.push_back({hdr.ts_file_offs[8], (uint8_t*)out_pch.pch_ts.d_line, (size_t)ntok * sizeof(uint32_t)});
        }
    }
    for (const auto& se : slab_exts) {
        if (se.len == 0) continue;
        if (se.slab_off > hdr.total_slab || se.len > hdr.total_slab - se.slab_off) {
            out_job.cleanup();
            return fail_alloc();
        }
        out_job.extents.push_back({se.file_off, d_slab + se.slab_off, (size_t)se.len});
    }

    out_job.fd              = fd;
    out_job.from_l2         = from_l2;
    out_job.hex_key         = std::move(hex);
    out_job.l2_path         = std::move(l2_path);
    out_job.total_file_size = hdr.total_file_size;
    return true;
}

bool execute_persistent_pch_dma(PersistentPchLoadJob& job) {
    if (job.fd < 0) return false;
    if (job.memset_done_ev) {
        if (cudaEventSynchronize(job.memset_done_ev) != cudaSuccess) {
            job.cleanup();
            return false;
        }
    }
    bool ok = pread_to_vram_parallel(job.fd, job.extents, job.total_file_size);
    bool promote = ok && job.from_l2;
    std::string l2_path = job.l2_path;
    std::string fname = "pch_" + job.hex_key + ".gpch";
    job.cleanup();
    if (promote) {
        copy_file_atomic(l2_path, get_l1_cache_dir(), fname);
    }
    return ok;
}

void save_persistent_pch(
    uint32_t compile_flags,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    const GpuPchContext& pch)
{
    if (!is_cache_enabled() || pch.num_pchs == 0 || !pch.d_slab_types || !pch.d_pch_envs) return;
    if (pch_sig_lo == 0 && pch_sig_hi == 0) return;

    const uint32_t K = pch.num_pchs;
    std::string hex = make_pch_hex_key(compile_flags, K, pch_sig_lo, pch_sig_hi);
    std::string fname = "pch_" + hex + ".gpch";
    std::string l1_dir = get_l1_cache_dir();
    std::string l2_dir = get_l2_cache_dir();

    // Fast skip if already cached in L1 (and L2 if enabled)
    auto file_exists = [&](const std::string& dir) -> bool {
        if (dir.empty()) return true;
        struct stat st{};
        return (::stat((dir + "/" + fname).c_str(), &st) == 0 && st.st_size > (off_t)sizeof(PchCacheFileHeader));
    };
    if (file_exists(l1_dir) && file_exists(l2_dir)) return;

    // Fetch small TuEnv[K] and fcnt[K] descriptors from GPU
    std::vector<TuEnv> h_envs(K);
    std::vector<uint32_t> h_fcnt(K);
    if (cudaMemcpy(h_envs.data(), pch.d_pch_envs, sizeof(TuEnv) * K, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_fcnt.data(), pch.d_pch_fcnt, sizeof(uint32_t) * K, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }

    const uint8_t* d_base = (const uint8_t*)pch.d_slab_types;
    PchCacheFileHeader hdr{};
    hdr.magic            = PCH_CACHE_MAGIC;
    hdr.version          = PCH_CACHE_VERSION;
    hdr.num_pchs         = K;
    hdr.pch_max_jobs     = pch.pch_max_jobs;
    hdr.max_pch_syms     = pch.max_pch_syms;
    hdr.compile_flags    = compile_flags;
    hdr.ts_src_size      = pch.pch_ts.src_size;
    hdr.ts_total_tokens  = pch.pch_ts.total_tokens;
    hdr.ts_has_line      = (pch.pch_ts.d_line != nullptr) ? 1u : 0u;

    hdr.slab_offs[0]  = 0u;
    hdr.slab_offs[1]  = (uint64_t)((const uint8_t*)pch.d_slab_fields  - d_base);
    hdr.slab_offs[2]  = (uint64_t)((const uint8_t*)pch.d_slab_params  - d_base);
    hdr.slab_offs[3]  = (uint64_t)((const uint8_t*)pch.d_slab_rodata  - d_base);
    hdr.slab_offs[4]  = (uint64_t)((const uint8_t*)pch.d_slab_drelocs - d_base);
    hdr.slab_offs[5]  = (uint64_t)((const uint8_t*)pch.d_slab_synth   - d_base);
    hdr.slab_offs[6]  = (uint64_t)((const uint8_t*)pch.d_slab_csecs   - d_base);
    hdr.slab_offs[7]  = (uint64_t)((const uint8_t*)pch.d_slab_cdata   - d_base);
    hdr.slab_offs[8]  = (uint64_t)((const uint8_t*)pch.d_slab_asmtxt  - d_base);
    hdr.slab_offs[9]  = (uint64_t)((const uint8_t*)pch.d_pch_envs     - d_base);
    hdr.slab_offs[10] = (uint64_t)((const uint8_t*)pch.d_pch_raw_jobs - d_base);
    hdr.slab_offs[11] = (uint64_t)((const uint8_t*)pch.d_slab_shash   - d_base);
    hdr.slab_offs[12] = (uint64_t)((const uint8_t*)pch.d_slab_thash   - d_base);
    hdr.slab_offs[13] = (uint64_t)((const uint8_t*)pch.d_slab_data    - d_base);
    hdr.slab_offs[14] = (uint64_t)((const uint8_t*)pch.d_slab_syms    - d_base);
    hdr.slab_offs[15] = (uint64_t)((const uint8_t*)pch.d_pch_fcnt     - d_base);
    hdr.total_slab    = align_up64(hdr.slab_offs[15] + sizeof(uint32_t) * K, 256u);

    // Collect ONLY used slices inside d_slab (saves ~60-70% of d_slab bytes!)
    std::vector<PchSlabExtent> slab_exts;
    slab_exts.reserve((size_t)K * 14u + 4u);
    auto add_slice = [&](const void* d_ptr, size_t nbytes) {
        if (!d_ptr || nbytes == 0) return;
        uint64_t soff = (uint64_t)((const uint8_t*)d_ptr - d_base);
        if (soff + nbytes > hdr.total_slab) return;
        slab_exts.push_back({0u, soff, (uint64_t)nbytes});
    };

    for (uint32_t k = 0; k < K; k++) {
        const TuEnv& e = h_envs[k];
        uint32_t nt  = std::min(e.num_types, e.max_types);
        uint32_t nf  = std::min(e.num_fields, e.max_fields);
        uint32_t np  = std::min(e.num_params, e.max_params);
        uint32_t ns  = std::min(e.num_syms, e.max_syms);
        uint32_t rsz = std::min(e.rodata_size, e.rodata_cap);
        uint32_t dsz = std::min(e.data_size, e.data_cap);
        uint32_t ndr = std::min(e.num_data_relocs, e.max_data_relocs);
        uint32_t ssz = std::min(e.synth_used, e.synth_cap);
        uint32_t ncs = std::min(e.num_custom_secs, e.max_custom_secs);
        uint32_t ncd = std::min(e.num_cdata_items, e.max_cdata_items);
        uint32_t asz = std::min(e.asm_text_used, e.asm_text_cap);
        uint32_t nj  = std::min(h_fcnt[k], pch.pch_max_jobs);

        add_slice((const TypeRec*)pch.d_slab_types     + (size_t)k * e.max_types,      (size_t)nt  * sizeof(TypeRec));
        add_slice((const FieldRec*)pch.d_slab_fields   + (size_t)k * e.max_fields,     (size_t)nf  * sizeof(FieldRec));
        add_slice((const FuncParamRec*)pch.d_slab_params + (size_t)k * e.max_params,   (size_t)np  * sizeof(FuncParamRec));
        add_slice((const SymRec*)pch.d_slab_syms       + (size_t)k * e.max_syms,       (size_t)ns  * sizeof(SymRec));
        add_slice((const uint8_t*)pch.d_slab_rodata    + (size_t)k * e.rodata_cap,     (size_t)rsz);
        add_slice((const uint8_t*)pch.d_slab_data      + (size_t)k * e.data_cap,       (size_t)dsz);
        add_slice((const RelocRec*)pch.d_slab_drelocs  + (size_t)k * e.max_data_relocs,(size_t)ndr * sizeof(RelocRec));
        add_slice((const char*)pch.d_slab_synth        + (size_t)k * e.synth_cap,      (size_t)ssz);
        add_slice((const CustomSecRec*)pch.d_slab_csecs + (size_t)k * e.max_custom_secs,(size_t)ncs * sizeof(CustomSecRec));
        add_slice((const CustomDataItem*)pch.d_slab_cdata + (size_t)k * e.max_cdata_items,(size_t)ncd * sizeof(CustomDataItem));
        add_slice((const char*)pch.d_slab_asmtxt       + (size_t)k * e.asm_text_cap,   (size_t)asz);
        add_slice((const FuncJob*)pch.d_pch_raw_jobs   + (size_t)k * pch.pch_max_jobs, (size_t)nj  * sizeof(FuncJob));
    }
    // sym_hash and tag_hash are contiguous across all K PCHs -> 1 extent each!
    add_slice(pch.d_slab_shash, sizeof(int32_t) * K * TU_SYM_HASH_CAP);
    add_slice(pch.d_slab_thash, sizeof(int32_t) * K * TU_SYM_HASH_CAP);

    // Sort & coalesce adjacent slab extents for fewer DMA transactions
    std::sort(slab_exts.begin(), slab_exts.end(), [](const PchSlabExtent& a, const PchSlabExtent& b) {
        return a.slab_off < b.slab_off;
    });
    std::vector<PchSlabExtent> merged_exts;
    merged_exts.reserve(slab_exts.size());
    for (const auto& se : slab_exts) {
        if (!merged_exts.empty() && merged_exts.back().slab_off + merged_exts.back().len == se.slab_off) {
            merged_exts.back().len += se.len;
        } else {
            merged_exts.push_back(se);
        }
    }
    hdr.num_slab_extents = (uint32_t)merged_exts.size();

    // Compute file layout
    uint64_t cur_off = sizeof(hdr) + sizeof(TuEnv) * K + sizeof(uint32_t) * K +
                       sizeof(PchSlabExtent) * merged_exts.size();
    cur_off = align_up64(cur_off, 4096u);

    std::vector<VramExtent> dump_exts;
    dump_exts.reserve(9u + merged_exts.size());
    auto push_ts = [&](int idx, const void* d_ptr, size_t nbytes) {
        hdr.ts_file_offs[idx] = cur_off;
        if (nbytes > 0 && d_ptr) {
            dump_exts.push_back({cur_off, (uint8_t*)d_ptr, nbytes});
            cur_off = align_up64(cur_off + nbytes, 64u);
        }
    };
    const uint32_t ntok = hdr.ts_total_tokens;
    push_ts(0, pch.pch_ts.d_src,   (size_t)hdr.ts_src_size);
    push_ts(1, pch.pch_ts.d_kind,  (size_t)ntok * sizeof(uint8_t));
    push_ts(2, pch.pch_ts.d_off,   (size_t)ntok * sizeof(uint32_t));
    push_ts(3, pch.pch_ts.d_len,   (size_t)ntok * sizeof(uint32_t));
    push_ts(4, pch.pch_ts.d_val,   (size_t)ntok * sizeof(uint64_t));
    push_ts(5, pch.pch_ts.d_flags, (size_t)ntok * sizeof(uint16_t));
    push_ts(6, pch.pch_ts.d_match, (size_t)ntok * sizeof(uint32_t));
    push_ts(7, pch.pch_ts.d_depth, (size_t)ntok * sizeof(int32_t));
    push_ts(8, hdr.ts_has_line ? pch.pch_ts.d_line : nullptr, hdr.ts_has_line ? ((size_t)ntok * sizeof(uint32_t)) : 0u);

    for (auto& se : merged_exts) {
        se.file_off = cur_off;
        dump_exts.push_back({cur_off, (uint8_t*)(d_base + se.slab_off), (size_t)se.len});
        cur_off = align_up64(cur_off + se.len, 64u);
    }
    hdr.total_file_size = cur_off;

    // Write once to L1 (preferred), then promote/copy to L2 if needed
    std::string primary_dir = !l1_dir.empty() ? l1_dir : l2_dir;
    if (primary_dir.empty() || !ensure_dir_exists(primary_dir) || !dir_under_quota(primary_dir)) return;
    std::string final_path = primary_dir + "/" + fname;
    if (!file_exists(primary_dir)) {
        std::string tmp = make_tmp_path(primary_dir, fname);
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) return;
        uint64_t hoff = 0;
        bool ok = pwrite_all(fd, &hdr, sizeof(hdr), hoff);
        hoff += sizeof(hdr);
        if (ok) { ok = pwrite_all(fd, h_envs.data(), sizeof(TuEnv) * K, hoff); hoff += sizeof(TuEnv) * K; }
        if (ok) { ok = pwrite_all(fd, h_fcnt.data(), sizeof(uint32_t) * K, hoff); hoff += sizeof(uint32_t) * K; }
        if (ok && !merged_exts.empty()) {
            ok = pwrite_all(fd, merged_exts.data(), sizeof(PchSlabExtent) * merged_exts.size(), hoff);
        }
        if (ok) ok = vram_to_file_parallel(fd, dump_exts);
        if (ok) {
            if (::ftruncate(fd, (off_t)hdr.total_file_size) != 0) ok = false;
        }
        if (::close(fd) != 0) ok = false;
        if (ok) {
            if (::rename(tmp.c_str(), final_path.c_str()) != 0) ::unlink(tmp.c_str());
        } else {
            ::unlink(tmp.c_str());
            return;
        }
    }

    if (!l2_dir.empty() && l2_dir != primary_dir && !file_exists(l2_dir)) {
        copy_file_atomic(final_path, l2_dir, fname);
    }
}

std::string make_pp0_hex_key(
    uint32_t compile_flags,
    uint32_t num_pchs,
    uint32_t num_files,
    uint32_t data_size,
    uint32_t predefs_len,
    uint64_t vfs_stat_hash,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi)
{
    Sha256 ctx;
    ctx.init();
    static const char kDomain[] = "GPUCC_PP0_PCH_STATE_CACHE_V1";
    ctx.update(kDomain, sizeof(kDomain) - 1);
    const auto& bs = get_compiler_bin_sig();
    ctx.update_u64(bs.exe_size);
    ctx.update_u64(bs.exe_mtime_sec);
    ctx.update_u64(bs.exe_mtime_nsec);
    ctx.update_u64(bs.abi_hash);
    const auto& dev = gpu_dev_info();
    ctx.update_u32((uint32_t)dev.cc_major);
    ctx.update_u32((uint32_t)dev.cc_minor);
    ctx.update_u32(compile_flags);
    ctx.update_u32(num_pchs);
    ctx.update_u32(num_files);
    ctx.update_u32(data_size);
    ctx.update_u32(predefs_len);
    ctx.update_u64(vfs_stat_hash);
    ctx.update_u64(pch_sig_lo);
    ctx.update_u64(pch_sig_hi);
    return to_hex(ctx.final());
}

int open_two_tier_read(const std::string& fname, bool& out_from_l2, std::string& out_l2_path) {
    out_from_l2 = false;
    out_l2_path.clear();
    if (!is_cache_enabled() || is_cold_cache()) return -1;
    std::string l1_dir = get_l1_cache_dir();
    std::string l2_dir = get_l2_cache_dir();
    int fd = -1;
    if (!l1_dir.empty()) {
        fd = ::open((l1_dir + "/" + fname).c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0 && !l2_dir.empty()) {
        out_l2_path = l2_dir + "/" + fname;
        fd = ::open(out_l2_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) out_from_l2 = true;
    }
    return fd;
}

void promote_l2_to_l1(const std::string& l2_path, const std::string& fname) {
    if (!l2_path.empty()) {
        copy_file_atomic(l2_path, get_l1_cache_dir(), fname);
    }
}

bool pread_exact(int fd, void* dst, size_t len, uint64_t off) {
    return pread_all(fd, dst, len, off);
}

bool write_two_tier_vram_file(
    const std::string& fname,
    const void* header_bytes,
    size_t header_len,
    const std::vector<VramExtent>& extents,
    uint64_t total_file_size)
{
    if (!is_cache_enabled()) return false;
    std::string l1_dir = get_l1_cache_dir();
    std::string l2_dir = get_l2_cache_dir();
    auto file_exists = [&](const std::string& dir) -> bool {
        if (dir.empty()) return true;
        struct stat st{};
        return (::stat((dir + "/" + fname).c_str(), &st) == 0 && (uint64_t)st.st_size == total_file_size);
    };
    if (file_exists(l1_dir) && file_exists(l2_dir)) return true;

    std::string primary_dir = !l1_dir.empty() ? l1_dir : l2_dir;
    if (primary_dir.empty() || !ensure_dir_exists(primary_dir) || !dir_under_quota(primary_dir)) return false;
    std::string final_path = primary_dir + "/" + fname;
    if (!file_exists(primary_dir)) {
        std::string tmp = make_tmp_path(primary_dir, fname);
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) return false;
        bool ok = (header_len == 0 || pwrite_all(fd, header_bytes, header_len, 0)) &&
                  vram_to_file_parallel(fd, extents) &&
                  (::ftruncate(fd, (off_t)total_file_size) == 0);
        if (::close(fd) != 0) ok = false;
        if (ok) {
            if (::rename(tmp.c_str(), final_path.c_str()) != 0) { ::unlink(tmp.c_str()); return false; }
        } else {
            ::unlink(tmp.c_str());
            return false;
        }
    }
    if (!l2_dir.empty() && l2_dir != primary_dir && !file_exists(l2_dir)) {
        copy_file_atomic(final_path, l2_dir, fname);
    }
    return true;
}

} // namespace cache
} // namespace gpucc
