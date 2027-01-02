#include "daemon/image_replay_cache.hpp"
#include "core/experiments.hpp"
#include "daemon/daemon_link_cache.hpp"
#include "host/vfs/vfs_cache.hpp"
#include "linker/kernel/fast_bzimage.hpp"

#include <errno.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <thread>

namespace gpucc::replay {

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<uint64_t> g_tmp_seq{0};

std::string parent_dir_of(const std::string& p) {
    size_t sl = p.find_last_of('/');
    if (sl == std::string::npos) return ".";
    if (sl == 0) return "/";
    return p.substr(0, sl);
}

bool write_all_fd(int fd, const uint8_t* data, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = ::write(fd, data + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

bool copy_from_fd_pread(int src_fd, size_t total_len, int dst_fd) {
    constexpr size_t kBufSz = 256ULL * 1024;
    std::vector<uint8_t> buf(std::min(kBufSz, std::max<size_t>(1, total_len)));
    size_t off = 0;
    while (off < total_len) {
        size_t want = std::min(buf.size(), total_len - off);
        ssize_t r = ::pread(src_fd, buf.data(), want, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        if (!write_all_fd(dst_fd, buf.data(), (size_t)r)) return false;
        off += (size_t)r;
    }
    return true;
}

void hash_bytes_128_fast(const uint8_t* p, size_t sz, uint64_t& lo, uint64_t& hi) {
    static constexpr uint64_t P0 = 0x9e3779b97f4a7c15ULL;
    static constexpr uint64_t P1 = 0xbf58476d1ce4e5b9ULL;
    static constexpr uint64_t P2 = 0x94d049bb133111ebULL;
    static constexpr uint64_t P3 = 0x517cc1b727220a95ULL;
    uint64_t a0 = 14695981039346656037ULL ^ sz;
    uint64_t a1 = P0 ^ (sz << 1);
    uint64_t a2 = P1 ^ (sz * P3);
    uint64_t a3 = P2 ^ (sz >> 1);
    size_t k = 0;
    for (; k + 32u <= sz; k += 32u) {
        uint64_t v0, v1, v2, v3;
        std::memcpy(&v0, p + k, 8u);
        std::memcpy(&v1, p + k + 8u, 8u);
        std::memcpy(&v2, p + k + 16u, 8u);
        std::memcpy(&v3, p + k + 24u, 8u);
        a0 = (a0 ^ v0) * P0;
        a1 = (a1 ^ v1) * P1;
        a2 = (a2 ^ v2) * P2;
        a3 = (a3 ^ v3) * P3;
    }
    uint64_t h0 = a0 ^ ((a2 << 13) | (a2 >> 51));
    uint64_t h1 = a1 ^ ((a3 << 17) | (a3 >> 47));
    for (; k < sz; k += 8u) {
        uint64_t v = 0;
        size_t rem = std::min<size_t>(8u, sz - k);
        std::memcpy(&v, p + k, rem);
        h0 = (h0 ^ v) * P0;
        h1 = (h1 ^ (v + P3)) * P1;
    }
    h0 ^= (h0 >> 33); h0 *= P1; h0 ^= (h0 >> 29);
    h1 ^= (h1 >> 33); h1 *= P2; h1 ^= (h1 >> 29);
    lo = h0 ^ h1;
    hi = h1 + (h0 * P3);
}

// Create an immediately-unlinked private regular file on the same st_dev as `target_dev`.
// Tries /tmp first if on the same mount (avoids touching user dirs), else `fallback_dir`.
int open_unlinked_same_fs_fd(dev_t target_dev, const std::string& fallback_dir) {
    auto try_dir = [&](const std::string& dir) -> int {
        if (dir.empty()) return -1;
        struct stat dst{};
        if (::stat(dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode)) return -1;
        if (target_dev != 0 && dst.st_dev != target_dev) return -1;
        uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        std::string p = dir + "/.gpucc_replay_" + std::to_string(::getpid()) + "_" + std::to_string(seq);
        int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0) {
            ::unlink(p.c_str());
        }
        return fd;
    };
    int fd = try_dir("/tmp");
    if (fd >= 0) return fd;
    return try_dir(fallback_dir);
}

static constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

} // namespace

// ============================================================
// Experiment Flags
// ============================================================
ExperimentFlags get_experiment_flags() {
    ExperimentFlags f;
    const auto cfg = gpucc::experiments::current_config();
    f.replay = cfg.has(gpucc::experiments::Experiment::Replay);
    f.patch  = cfg.has(gpucc::experiments::Experiment::Patch);
    if (f.replay && f.patch) f.effective_str = "replay,patch";
    else if (f.replay) f.effective_str = "replay";
    else if (f.patch) f.effective_str = "patch";
    else f.effective_str = "none";
    return f;
}

bool is_replay_enabled() { return get_experiment_flags().replay; }
bool is_patch_enabled()  { return get_experiment_flags().patch; }

bool is_force_no_reflink() {
    return gpucc::experiments::env_flag_enabled("GPUCC_FORCE_NO_REFLINK");
}

// ============================================================
// SHA-256 Implementation
// ============================================================
std::string Digest256::to_hex() const {
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[2 * i]     = kHex[bytes[i] >> 4];
        out[2 * i + 1] = kHex[bytes[i] & 0xFu];
    }
    return out;
}

Sha256Hasher::Sha256Hasher() {
    state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
}

void Sha256Hasher::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha256Hasher::update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        size_t take = std::min(len, 64u - buflen_);
        std::memcpy(buf_ + buflen_, p, take);
        buflen_ += take;
        p += take;
        len -= take;
        if (buflen_ == 64u) {
            transform(buf_);
            bitlen_ += 512u;
            buflen_ = 0;
        }
    }
}

void Sha256Hasher::update_u32(uint32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    update(b, 4);
}

void Sha256Hasher::update_u64(uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    update(b, 8);
}

void Sha256Hasher::update_bool(bool v) {
    uint8_t b = v ? 1u : 0u;
    update(&b, 1);
}

void Sha256Hasher::update_str(const std::string& s) {
    update_u64((uint64_t)s.size());
    if (!s.empty()) update(s.data(), s.size());
}

void Sha256Hasher::update_digest(const Digest256& d) {
    update(d.bytes.data(), d.bytes.size());
}

Digest256 Sha256Hasher::finish() {
    uint64_t total_bits = bitlen_ + (uint64_t)buflen_ * 8u;
    buf_[buflen_++] = 0x80u;
    if (buflen_ > 56u) {
        std::memset(buf_ + buflen_, 0, 64u - buflen_);
        transform(buf_);
        buflen_ = 0;
    }
    std::memset(buf_ + buflen_, 0, 56u - buflen_);
    for (int i = 0; i < 8; ++i) {
        buf_[56 + i] = (uint8_t)((total_bits >> ((7 - i) * 8)) & 0xFFu);
    }
    transform(buf_);
    Digest256 out;
    for (int i = 0; i < 8; ++i) {
        out.bytes[4 * i]     = (uint8_t)(state_[i] >> 24);
        out.bytes[4 * i + 1] = (uint8_t)(state_[i] >> 16);
        out.bytes[4 * i + 2] = (uint8_t)(state_[i] >> 8);
        out.bytes[4 * i + 3] = (uint8_t)(state_[i]);
    }
    return out;
}

// ============================================================
// RetainedFile & Atomic Publication
// ============================================================
RetainedFile::~RetainedFile() {
    release();
}

RetainedFile::RetainedFile(RetainedFile&& o) noexcept
    : byte_size(o.byte_size),
      reflink_fd(o.reflink_fd),
      reflink_dev(o.reflink_dev),
      mem_bytes(std::move(o.mem_bytes)) {
    o.byte_size = 0;
    o.reflink_fd = -1;
    o.reflink_dev = 0;
}

RetainedFile& RetainedFile::operator=(RetainedFile&& o) noexcept {
    if (this != &o) {
        release();
        byte_size = o.byte_size;
        reflink_fd = o.reflink_fd;
        reflink_dev = o.reflink_dev;
        mem_bytes = std::move(o.mem_bytes);
        o.byte_size = 0;
        o.reflink_fd = -1;
        o.reflink_dev = 0;
    }
    return *this;
}

void RetainedFile::release() {
    if (reflink_fd >= 0) {
        ::close(reflink_fd);
        reflink_fd = -1;
    }
    reflink_dev = 0;
    byte_size = 0;
    mem_bytes.clear();
    mem_bytes.shrink_to_fit();
}

bool RetainedFile::capture_from_file(
    const std::string& published_path,
    const uint8_t* opt_mem,
    size_t opt_len,
    std::string& err)
{
    release();
    int src_fd = ::open(published_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (src_fd < 0) {
        err = "Failed to open published artifact for replay capture: " + published_path;
        return false;
    }
    struct stat st{};
    if (::fstat(src_fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(src_fd);
        err = "Failed to stat published artifact: " + published_path;
        return false;
    }
    byte_size = (size_t)st.st_size;

    // Fast CoW reflink capture into an immediately-unlinked private fd on the same filesystem!
    if (!is_force_no_reflink() && byte_size > 0) {
        int cfd = open_unlinked_same_fs_fd(st.st_dev, parent_dir_of(published_path));
        if (cfd >= 0) {
            if (::ioctl(cfd, FICLONE, src_fd) == 0) {
                ::close(src_fd);
                reflink_fd = cfd;
                reflink_dev = st.st_dev;
                return true;
            }
            ::close(cfd);
        }
    }

    // Fallback: retain immutable copy in RAM
    if (opt_mem && opt_len == byte_size) {
        mem_bytes.assign(opt_mem, opt_mem + opt_len);
        ::close(src_fd);
        return true;
    }
    mem_bytes.resize(byte_size);
    size_t got = 0;
    while (got < byte_size) {
        ssize_t r = ::read(src_fd, mem_bytes.data() + got, byte_size - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(src_fd);
            release();
            err = "Failed reading published artifact into replay cache: " + published_path;
            return false;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    ::close(src_fd);
    if (got != byte_size) {
        release();
        err = "Short read capturing published artifact: " + published_path;
        return false;
    }
    return true;
}

bool RetainedFile::capture_from_memory(
    const uint8_t* data,
    size_t len,
    const std::string& hint_dir,
    std::string& err)
{
    release();
    byte_size = len;
    if (!is_force_no_reflink() && len > 0) {
        struct stat hst{};
        dev_t dev = 0;
        if (!hint_dir.empty() && ::stat(hint_dir.c_str(), &hst) == 0) dev = hst.st_dev;
        int cfd = open_unlinked_same_fs_fd(dev, hint_dir);
        if (cfd >= 0) {
            struct stat cst{};
            if (write_all_fd(cfd, data, len) && ::fstat(cfd, &cst) == 0) {
                reflink_fd = cfd;
                reflink_dev = cst.st_dev;
                return true;
            }
            ::close(cfd);
        }
    }
    if (len > 0 && !data) {
        err = "Null memory buffer for replay capture";
        return false;
    }
    if (len > 0) mem_bytes.assign(data, data + len);
    return true;
}

bool RetainedFile::stage_to_temp(
    const std::string& dst_path,
    mode_t mode,
    std::string& tmp_path_out,
    uint64_t& bytes_cloned,
    uint64_t& bytes_copied,
    std::string& err) const
{
    tmp_path_out.clear();
    if (dst_path.empty()) {
        err = "Empty destination path";
        return false;
    }
    std::string dir = parent_dir_of(dst_path);
    uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = dir + "/.gpucc_stage_" + std::to_string(::getpid()) + "_" + std::to_string(seq) + ".tmp";

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode);
    if (fd < 0) {
        err = "Failed to create staging file in '" + dir + "': " + std::strerror(errno);
        return false;
    }
    if (::fchmod(fd, mode) != 0) {
        int e = errno;
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "Failed to set permissions on '" + tmp_path + "': " + std::strerror(e);
        return false;
    }

    bool ok = false;
    bool used_clone = false;
    if (byte_size == 0) {
        ok = true;
    } else {
        if (!is_force_no_reflink() && reflink_fd >= 0) {
            struct stat dst_st{};
            if (::fstat(fd, &dst_st) == 0 && dst_st.st_dev == reflink_dev) {
                if (::ioctl(fd, FICLONE, reflink_fd) == 0) {
                    ok = true;
                    used_clone = true;
                    bytes_cloned += byte_size;
                }
            }
        }
        if (!ok) {
            if (!mem_bytes.empty()) {
                ok = write_all_fd(fd, mem_bytes.data(), mem_bytes.size());
            } else if (reflink_fd >= 0) {
                ok = copy_from_fd_pread(reflink_fd, byte_size, fd);
            }
            if (ok) bytes_copied += byte_size;
        }
    }

    int close_rc = ::close(fd);
    if (!ok || close_rc != 0) {
        int e = errno;
        ::unlink(tmp_path.c_str());
        err = std::string(used_clone ? "Reflink close failed for '" : "Write failed for '") +
              dst_path + "': " + std::strerror(e);
        return false;
    }
    tmp_path_out = std::move(tmp_path);
    return true;
}

bool publish_artifact_pair(
    const RetainedFile& vmlinux_file,
    const std::string& vmlinux_dst,
    const RetainedFile* bzimage_file,
    const std::string& bzimage_dst,
    uint64_t& bytes_cloned,
    uint64_t& bytes_copied,
    std::string& err)
{
    const bool want_vm = !vmlinux_dst.empty();
    const bool want_bz = (bzimage_file != nullptr) && !bzimage_dst.empty();
    if (!want_vm && !want_bz) return true;

    // Decide whether both files will likely use fast FICLONE (1-thread is faster per Step 0!)
    // vs buffered copy (2-thread parallel write saturates bandwidth!).
    bool fast_clone_both = !is_force_no_reflink() &&
                           (!want_vm || vmlinux_file.reflink_fd >= 0) &&
                           (!want_bz || bzimage_file->reflink_fd >= 0);

    std::string tmp_vm, tmp_bz;
    std::string err_vm, err_bz;
    uint64_t cl_vm = 0, cp_vm = 0, cl_bz = 0, cp_bz = 0;
    bool ok_vm = true, ok_bz = true;

    if (want_vm && want_bz && !fast_clone_both) {
        std::thread t0([&]() {
            ok_vm = vmlinux_file.stage_to_temp(vmlinux_dst, 0755, tmp_vm, cl_vm, cp_vm, err_vm);
        });
        ok_bz = bzimage_file->stage_to_temp(bzimage_dst, 0644, tmp_bz, cl_bz, cp_bz, err_bz);
        t0.join();
    } else {
        if (want_vm) {
            ok_vm = vmlinux_file.stage_to_temp(vmlinux_dst, 0755, tmp_vm, cl_vm, cp_vm, err_vm);
        }
        if (ok_vm && want_bz) {
            ok_bz = bzimage_file->stage_to_temp(bzimage_dst, 0644, tmp_bz, cl_bz, cp_bz, err_bz);
        }
    }

    bytes_cloned += cl_vm + cl_bz;
    bytes_copied += cp_vm + cp_bz;

    if (!ok_vm || !ok_bz) {
        if (!tmp_vm.empty()) ::unlink(tmp_vm.c_str());
        if (!tmp_bz.empty()) ::unlink(tmp_bz.c_str());
        err = !ok_vm ? err_vm : err_bz;
        return false;
    }

    // Phase 2: Atomic publication (both files are completely staged and closed on disk!)
    if (want_vm) {
        if (::rename(tmp_vm.c_str(), vmlinux_dst.c_str()) != 0) {
            int e = errno;
            ::unlink(tmp_vm.c_str());
            if (!tmp_bz.empty()) ::unlink(tmp_bz.c_str());
            err = "Failed to publish '" + vmlinux_dst + "': " + std::strerror(e);
            return false;
        }
    }
    if (want_bz) {
        if (::rename(tmp_bz.c_str(), bzimage_dst.c_str()) != 0) {
            int e = errno;
            ::unlink(tmp_bz.c_str());
            err = "Failed to publish '" + bzimage_dst + "': " + std::strerror(e);
            return false;
        }
    }
    return true;
}

// ============================================================
// ValidatedFileDigestCache
// ============================================================
bool ValidatedFileDigestCache::get_digest(const std::string& path, Digest256& out_sha256, std::string& err) {
    std::string cpath = host_elf::canonicalize_link_path(path);
    struct stat st{};
    if (::stat(cpath.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        err = "Failed to stat file: " + path;
        return false;
    }
    struct timespec now_ts{};
    ::clock_gettime(CLOCK_REALTIME, &now_ts);
    int64_t age = (int64_t)now_ts.tv_sec - (int64_t)st.st_mtim.tv_sec;
    bool racy = (age >= -2 && age <= 2);

    if (!racy) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = entries.find(cpath);
        if (it != entries.end()) {
            const auto& e = it->second;
            if (e.sig.st_dev == st.st_dev &&
                e.sig.st_ino == st.st_ino &&
                e.sig.st_size == st.st_size &&
                e.sig.mtime_sec == st.st_mtim.tv_sec &&
                e.sig.mtime_nsec == st.st_mtim.tv_nsec &&
                e.ctime_sec == st.st_ctim.tv_sec &&
                e.ctime_nsec == st.st_ctim.tv_nsec) {
                out_sha256 = e.sha256;
                return true;
            }
        }
    }

    std::vector<uint8_t> raw;
    if (!host_elf::read_whole_file(cpath, raw)) {
        err = "Failed to read file: " + path;
        return false;
    }
    Sha256Hasher h;
    if (!raw.empty()) h.update(raw.data(), raw.size());
    out_sha256 = h.finish();

    Entry ent;
    ent.canonical_path = cpath;
    ent.sig.path = cpath;
    ent.sig.st_dev = st.st_dev;
    ent.sig.st_ino = st.st_ino;
    ent.sig.st_size = st.st_size;
    ent.sig.mtime_sec = st.st_mtim.tv_sec;
    ent.sig.mtime_nsec = st.st_mtim.tv_nsec;
    ent.ctime_sec = st.st_ctim.tv_sec;
    ent.ctime_nsec = st.st_ctim.tv_nsec;
    ent.sha256 = out_sha256;

    std::lock_guard<std::mutex> lk(mu);
    if (entries.size() > 512) entries.clear();
    entries[cpath] = std::move(ent);
    return true;
}

void ValidatedFileDigestCache::clear() {
    std::lock_guard<std::mutex> lk(mu);
    entries.clear();
}

// ============================================================
// ImageReplayCache
// ============================================================
bool ImageReplayCache::hash_common_link_identity(
    const CliOpts& opt,
    const std::string& linux_tree,
    bool need_bzimage,
    Sha256Hasher& h,
    std::string& err)
{
    h.update_str("gpucc-image-replay-v1");

    // Compiler/backend/linker environment switches that can alter emitted bytes
    static const char* kSemanticEnvKeys[] = {
        "GPUCC_NO_LEAN", "GPUCC_DUAL_LEAN", "GPUCC_LEAN_LPW", "GPUCC_DUAL_LEAN_TOKS",
        "GPUCC_NO_ICF", "GPUCC_NO_PAR_SPLIT", "GPUCC_NO_INPROC_ASM",
        "GPUCC_NO_GPU_BZIMAGE", "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH",
        "GPUCC_FORCE_HOST_LD"
    };
    for (const char* k : kSemanticEnvKeys) {
        const char* v = std::getenv(k);
        h.update_bool(v != nullptr);
        if (v) h.update_str(v);
    }

    // Semantic linker options (NOT output destination paths -o / --emit-bzimage!)
    h.update_bool(!opt.linker_script.empty());
    if (!opt.linker_script.empty()) {
        Digest256 lds_sha;
        if (!file_digests_.get_digest(opt.linker_script, lds_sha, err)) return false;
        h.update_str(host_elf::canonicalize_link_path(opt.linker_script));
        h.update_digest(lds_sha);
    }

    h.update_str(opt.entry_symbol);
    h.update_str(opt.build_id);
    h.update_str(opt.orphan_handling);
    h.update_str(opt.ld_emulation);
    h.update_bool(opt.gpu_kallsyms);
    h.update_bool(opt.gpu_sorttable);
    h.update_bool(opt.nostdlib);
    h.update_bool(opt.nolibc);
    h.update_bool(opt.nodefaultlibs);
    h.update_bool(opt.is_static);
    h.update_bool(opt.no_pie);
    h.update_bool(opt.is_pie);
    h.update_bool(opt.is_shared);
    h.update_bool(opt.is_relocatable);
    h.update_bool(opt.is_rdynamic);
    h.update_bool(opt.is_pthread);
    h.update_bool(opt.no_dynamic_linker);
    h.update_bool(opt.no_warn_rwx_segments);
    h.update_bool(opt.strip_all);
    h.update_bool(opt.strip_debug);
    h.update_bool(opt.bsymbolic);
    h.update_bool(opt.bsymbolic_functions);
    h.update_bool(opt.no_undefined);
    h.update_bool(opt.disable_new_dtags);
    h.update_str(opt.soname);
    h.update_bool(opt.auto_dedup_archive_objs);
    h.update_bool(need_bzimage);

    auto hash_vec = [&](const std::vector<std::string>& v) {
        h.update_u64((uint64_t)v.size());
        for (const auto& s : v) h.update_str(s);
    };
    hash_vec(opt.lib_dirs);
    hash_vec(opt.rpaths);
    hash_vec(opt.rpath_links);
    hash_vec(opt.z_options);
    hash_vec(opt.extra_wl_flags);
    hash_vec(opt.exclude_archive_objs);

    // Boot tree validation (required whenever --emit-bzimage is requested)
    if (need_bzimage) {
        if (linux_tree.empty()) {
            err = "--emit-bzimage requires --linux-tree or -T <tree>/arch/x86/kernel/vmlinux.lds";
            return false;
        }
        gpucc::klink::BootTreeStamp bst;
        if (!gpucc::klink::validate_and_stamp_boot_tree(linux_tree, bst, err)) {
            return false;
        }
        h.update_str(bst.canonical_tree);
        h.update_u64(bst.digest_lo);
        h.update_u64(bst.digest_hi);
    }
    return true;
}

bool ImageReplayCache::compute_pre_compile_key(
    const CliOpts& opt,
    const std::string& req_key,
    const DaemonVfsSnapshot& vfs_snap,
    uint64_t vfs_gen,
    DaemonLinkCache* link_cache,
    const std::string& linux_tree,
    Digest256& out_key,
    std::string& err)
{
    Sha256Hasher h;
    h.update_str("PRE-COMPILE-V1");
    if (!hash_common_link_identity(opt, linux_tree, !opt.emit_bzimage.empty(), h, err)) {
        return false;
    }

    // Compile request & validated VFS identity
    h.update_str(req_key);
    h.update_u64(vfs_snap.vfs_stat_hash);
    h.update_u64(vfs_snap.pch_sig_lo);
    h.update_u64(vfs_snap.pch_sig_hi);
    h.update_u64(vfs_gen);

    // Ordered link items (CompiledTu positions + validated external .o/.a/.so digests + group/archive modifiers)
    h.update_u64((uint64_t)opt.link_items.size());
    for (const auto& item : opt.link_items) {
        h.update_u32((uint32_t)item.kind);
        h.update_u32(item.tu_index);
        h.update_bool(item.whole_archive);
        h.update_bool(item.in_group);
        if (item.kind == LinkInputKind::ObjectFile || item.kind == LinkInputKind::ArchiveFile) {
            if (link_cache) {
                bool hit = false;
                const CachedLinkInput* cached = link_cache->get_or_load(item.value, hit, &err);
                if (!cached) return false;
                h.update_str(cached->canonical_path);
                h.update_bool(cached->is_archive);
                h.update_bool(cached->is_thin_archive);
                h.update_u64((uint64_t)cached->file_sig.st_size);
                h.update_u64(cached->content_hash_lo);
                h.update_u64(cached->content_hash_hi);
            } else {
                Digest256 d;
                if (!file_digests_.get_digest(item.value, d, err)) return false;
                h.update_str(host_elf::canonicalize_link_path(item.value));
                h.update_digest(d);
            }
        } else if (item.kind == LinkInputKind::SharedLib) {
            Digest256 d;
            if (!file_digests_.get_digest(item.value, d, err)) return false;
            h.update_str(host_elf::canonicalize_link_path(item.value));
            h.update_digest(d);
        } else if (item.kind == LinkInputKind::LibraryFlag) {
            h.update_str(item.value);
        }
    }

    out_key = h.finish();
    return true;
}

std::vector<PreReplayRacyFile> ImageReplayCache::capture_racy_files(const DaemonVfsSnapshot* vfs_snap) const {
    std::vector<PreReplayRacyFile> out;
    if (!vfs_snap) return out;
    struct timespec now_ts{};
    ::clock_gettime(CLOCK_REALTIME, &now_ts);
    const bool track_all_small = (vfs_snap->tracked_files.size() <= 64u);
    std::vector<uint8_t> buf;
    for (const auto& tf : vfs_snap->tracked_files) {
        int64_t age = (int64_t)now_ts.tv_sec - (int64_t)tf.mtime_sec;
        if (!track_all_small && !(age >= -2 && age <= 2)) continue;
        if (!host_elf::read_whole_file(tf.path, buf)) continue;
        uint64_t lo = 0, hi = 0;
        hash_bytes_128_fast(buf.data(), buf.size(), lo, hi);
        out.push_back(PreReplayRacyFile{tf.path, (off_t)buf.size(), lo, hi});
    }
    return out;
}

bool ImageReplayCache::verify_racy_files(const std::vector<PreReplayRacyFile>& checks) const {
    std::vector<uint8_t> buf;
    for (const auto& rc : checks) {
        if (!host_elf::read_whole_file(rc.path, buf)) return false;
        if ((off_t)buf.size() != rc.size) return false;
        uint64_t lo = 0, hi = 0;
        hash_bytes_128_fast(buf.data(), buf.size(), lo, hi);
        if (lo != rc.hash_lo || hi != rc.hash_hi) return false;
    }
    return true;
}

int ImageReplayCache::try_pre_compile_replay(
    const Digest256& pre_key,
    const DaemonVfsSnapshot& /*vfs_snap*/,
    uint64_t vfs_gen,
    bool vfs_inotify_clean,
    const std::string& vmlinux_dst,
    const std::string& bzimage_dst,
    ReplayArtifactEntry* meta_out,
    double& publish_ms_out,
    uint64_t& cloned_out,
    uint64_t& copied_out,
    std::string& err)
{
    publish_ms_out = 0.0;
    cloned_out = 0;
    copied_out = 0;

    std::shared_ptr<ReplayArtifactEntry> ent;
    std::vector<PreReplayRacyFile> racy_checks;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto pit = pre_to_post_.find(pre_key);
        if (pit == pre_to_post_.end() || pit->second.vfs_gen != vfs_gen) {
            stats_.misses++;
            return 0;
        }
        auto eit = entries_.find(pit->second.post_key);
        if (eit == entries_.end()) {
            pre_to_post_.erase(pit);
            stats_.misses++;
            return 0;
        }
        if (!bzimage_dst.empty() && !eit->second->has_bzimage) {
            stats_.misses++;
            return 0;
        }
        ent = eit->second;
        if (!vfs_inotify_clean) {
            racy_checks = pit->second.racy_checks;
        }
    }

    // If inotify wasn't silent (e.g., output dir shares dir with sources), verify racy-clean files!
    if (!vfs_inotify_clean && !racy_checks.empty()) {
        if (!verify_racy_files(racy_checks)) {
            std::lock_guard<std::mutex> lk(mu_);
            pre_to_post_.erase(pre_key);
            stats_.misses++;
            return 0;
        }
    }

    auto t0 = Clock::now();
    bool ok = publish_artifact_pair(
        ent->vmlinux, vmlinux_dst,
        ent->has_bzimage ? &ent->bzimage : nullptr, bzimage_dst,
        cloned_out, copied_out, err);
    publish_ms_out = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    std::lock_guard<std::mutex> lk(mu_);
    if (!ok) {
        stats_.pub_failures++;
        return -1; // Fail request cleanly WITHOUT poisoning or evicting cache!
    }
    ent->last_used = ++lru_clock_;
    stats_.pre_hits++;
    stats_.bytes_cloned += cloned_out;
    stats_.bytes_copied += copied_out;
    if (meta_out) {
        meta_out->total_tus        = ent->total_tus;
        meta_out->total_tokens     = ent->total_tokens;
        meta_out->total_funcs      = ent->total_funcs;
        meta_out->total_code_bytes = ent->total_code_bytes;
    }
    return 1;
}

int ImageReplayCache::try_post_compile_replay(
    const Digest256& post_key,
    const std::string& vmlinux_dst,
    const std::string& bzimage_dst,
    double& publish_ms_out,
    uint64_t& cloned_out,
    uint64_t& copied_out,
    std::string& err)
{
    publish_ms_out = 0.0;
    cloned_out = 0;
    copied_out = 0;

    std::shared_ptr<ReplayArtifactEntry> ent;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto eit = entries_.find(post_key);
        if (eit == entries_.end()) {
            stats_.misses++;
            return 0;
        }
        if (!bzimage_dst.empty() && !eit->second->has_bzimage) {
            stats_.misses++;
            return 0;
        }
        ent = eit->second;
    }

    auto t0 = Clock::now();
    bool ok = publish_artifact_pair(
        ent->vmlinux, vmlinux_dst,
        ent->has_bzimage ? &ent->bzimage : nullptr, bzimage_dst,
        cloned_out, copied_out, err);
    publish_ms_out = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    std::lock_guard<std::mutex> lk(mu_);
    if (!ok) {
        stats_.pub_failures++;
        return -1;
    }
    ent->last_used = ++lru_clock_;
    stats_.post_hits++;
    stats_.bytes_cloned += cloned_out;
    stats_.bytes_copied += copied_out;
    return 1;
}

bool ImageReplayCache::store_completed_pair(
    const Digest256& post_key,
    const Digest256* opt_pre_key,
    const DaemonVfsSnapshot* opt_vfs_snap,
    uint64_t opt_vfs_gen,
    const std::string& vmlinux_published_path,
    const uint8_t* opt_vmlinux_mem,
    size_t opt_vmlinux_len,
    const std::string& bzimage_published_path,
    const uint8_t* opt_bzimage_mem,
    size_t opt_bzimage_len,
    uint32_t total_tus,
    uint64_t total_tokens,
    uint64_t total_funcs,
    uint64_t total_code_bytes,
    std::string& err)
{
    auto ent = std::make_shared<ReplayArtifactEntry>();
    ent->post_key = post_key;
    ent->total_tus = total_tus;
    ent->total_tokens = total_tokens;
    ent->total_funcs = total_funcs;
    ent->total_code_bytes = total_code_bytes;

    if (!vmlinux_published_path.empty()) {
        if (!ent->vmlinux.capture_from_file(vmlinux_published_path, opt_vmlinux_mem, opt_vmlinux_len, err)) {
            return false;
        }
    } else if (opt_vmlinux_mem && opt_vmlinux_len > 0) {
        if (!ent->vmlinux.capture_from_memory(opt_vmlinux_mem, opt_vmlinux_len, "/tmp", err)) {
            return false;
        }
    }

    if (!bzimage_published_path.empty()) {
        ent->has_bzimage = true;
        if (!ent->bzimage.capture_from_file(bzimage_published_path, opt_bzimage_mem, opt_bzimage_len, err)) {
            return false;
        }
    }

    std::vector<PreReplayRacyFile> racy;
    if (opt_pre_key && opt_vfs_snap) {
        racy = capture_racy_files(opt_vfs_snap);
    }

    std::lock_guard<std::mutex> lk(mu_);
    // Replace existing entry if present
    auto old = entries_.find(post_key);
    if (old != entries_.end()) {
        size_t oram = old->second->vmlinux.ram_bytes() + old->second->bzimage.ram_bytes();
        size_t odsk = old->second->vmlinux.disk_bytes() + old->second->bzimage.disk_bytes();
        total_ram_bytes_ = (total_ram_bytes_ >= oram) ? (total_ram_bytes_ - oram) : 0;
        total_reflink_bytes_ = (total_reflink_bytes_ >= odsk) ? (total_reflink_bytes_ - odsk) : 0;
        entries_.erase(old);
    }

    ent->last_used = ++lru_clock_;
    total_ram_bytes_     += ent->vmlinux.ram_bytes() + ent->bzimage.ram_bytes();
    total_reflink_bytes_ += ent->vmlinux.disk_bytes() + ent->bzimage.disk_bytes();
    entries_[post_key] = ent;

    if (opt_pre_key) {
        pre_to_post_[*opt_pre_key] = PreReplayAlias{post_key, opt_vfs_gen, std::move(racy)};
    }
    enforce_budget_locked();
    return true;
}

void ImageReplayCache::bind_pre_key(
    const Digest256& pre_key,
    const Digest256& post_key,
    const DaemonVfsSnapshot* vfs_snap,
    uint64_t vfs_gen)
{
    auto racy = capture_racy_files(vfs_snap);
    std::lock_guard<std::mutex> lk(mu_);
    if (entries_.find(post_key) == entries_.end()) return;
    pre_to_post_[pre_key] = PreReplayAlias{post_key, vfs_gen, std::move(racy)};
}

void ImageReplayCache::evict_one_locked() {
    if (entries_.empty()) return;
    auto victim = entries_.begin();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->second->last_used < victim->second->last_used) {
            victim = it;
        }
    }
    Digest256 vkey = victim->first;
    size_t vram = victim->second->vmlinux.ram_bytes() + victim->second->bzimage.ram_bytes();
    size_t vdsk = victim->second->vmlinux.disk_bytes() + victim->second->bzimage.disk_bytes();
    total_ram_bytes_ = (total_ram_bytes_ >= vram) ? (total_ram_bytes_ - vram) : 0;
    total_reflink_bytes_ = (total_reflink_bytes_ >= vdsk) ? (total_reflink_bytes_ - vdsk) : 0;
    entries_.erase(victim);
    stats_.evictions++;

    for (auto pit = pre_to_post_.begin(); pit != pre_to_post_.end(); ) {
        if (pit->second.post_key == vkey) pit = pre_to_post_.erase(pit);
        else ++pit;
    }
}

void ImageReplayCache::enforce_budget_locked() {
    while (entries_.size() > kMaxEntries ||
           (entries_.size() > 1 && (total_ram_bytes_ > kMaxRamBytes || total_reflink_bytes_ > kMaxReflinkBytes))) {
        evict_one_locked();
    }
}

void ImageReplayCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    entries_.clear();
    pre_to_post_.clear();
    total_ram_bytes_ = 0;
    total_reflink_bytes_ = 0;
    file_digests_.clear();
}

ReplayCacheStats ImageReplayCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

size_t ImageReplayCache::entry_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

size_t ImageReplayCache::current_ram_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_ram_bytes_;
}

size_t ImageReplayCache::current_reflink_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_reflink_bytes_;
}

} // namespace gpucc::replay
