#pragma once
#include "core/compiler_api.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

struct WriteJob {
    const uint8_t* base_ptr = nullptr;
    std::vector<uint8_t> fallback_buf;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    OutputSink sink;
    bool append_archive = false;
    bool precreated = false;
};

// Background --outdir 0-byte Pre-Creator:
// Pre-creates empty .o files on 4 CPU threads concurrently with GPU compile so final
// O_WRONLY writes scale cleanly across 16 threads with zero inode lock contention.
struct OutdirPrecreator {
    std::vector<std::thread> ths;
    std::unique_ptr<std::atomic<uint32_t>[]> wave_done;
    std::vector<uint32_t> wave_counts;
    bool active = false;

    void start(int dir_fd, const std::vector<std::string>& rel_names, uint32_t batch_size, uint32_t nwaves);
    bool wait_wave(uint32_t w);
    void join_all();
    ~OutdirPrecreator();
};

// Manages double-buffered D2H host staging buffers:
// - Daemon mode: borrows persistent cudaMallocHost buffers (0ms alloc, 24.9 GB/s D2H)
// - Cold start: background mmap + MADV_HUGEPAGE + parallel pre-fault + optional cudaHostRegister
struct PinnedBufferMgr {
    uint8_t* h_pinned[2] = {nullptr, nullptr};
    size_t   h_pinned_cap = 0;
    bool     is_daemon = false;
    bool     is_mmap = false;
    bool     is_registered = false;
    bool     pin_started = false;
    bool     reg_started = false;
    uint32_t total_tus = 0;
    uint32_t batch_size = 0;
    uint32_t num_waves = 0;
    std::thread bg_pin_thr;
    std::thread bg_reg_thr;

    void init_daemon(uint8_t* p0, uint8_t* p1, size_t cap);
    void init_cold(uint32_t tot_tus, uint32_t bsz, uint32_t nwaves);
    void launch_bg_pin();
    void launch_bg_reg();
    void join();
    void release_cold();
};

void write_all_parallel(const WriteJob& j, bool& err);

namespace gpucc {

static constexpr size_t kWritevMaxBytesPerCall = 0x7ffff000ULL;

inline size_t default_iov_max() {
    long v = ::sysconf(_SC_IOV_MAX);
    if (v <= 0) return 1024;
    return static_cast<size_t>(v);
}

// Scatter-gather writev loop handling:
//  - IOV_MAX batching (or explicit iov_limit override for testing)
//  - Linux per-syscall byte-count cap (kWritevMaxBytesPerCall)
//  - EINTR retries
//  - Partial writes spanning or splitting inside an iovec
//  - Zero-progress rejection (w == 0 -> failure)
//  - Empty iovec skipping
template <typename WritevFn>
inline bool writev_all_with_fn(
    const struct iovec* iovs,
    size_t count,
    WritevFn&& writev_fn,
    std::string& err,
    size_t iov_limit = 0,
    size_t max_bytes_per_call = kWritevMaxBytesPerCall)
{
    if (count == 0) return true;
    if (!iovs) {
        err = "writev_all: null iovec array";
        return false;
    }
    const size_t limit = (iov_limit > 0) ? iov_limit : default_iov_max();
    const size_t byte_cap = (max_bytes_per_call > 0) ? max_bytes_per_call : kWritevMaxBytesPerCall;

    std::vector<struct iovec> batch;
    batch.reserve(std::min(count, limit));

    size_t idx = 0;
    size_t off = 0;
    while (idx < count) {
        if (off >= iovs[idx].iov_len) {
            ++idx;
            off = 0;
            continue;
        }
        batch.clear();
        size_t batch_bytes = 0;
        size_t scan_idx = idx;
        size_t scan_off = off;

        while (scan_idx < count && batch.size() < limit) {
            size_t len = iovs[scan_idx].iov_len;
            if (scan_off >= len) {
                ++scan_idx;
                scan_off = 0;
                continue;
            }
            size_t rem = len - scan_off;
            size_t avail = byte_cap - batch_bytes;
            if (avail == 0) break;
            if (rem > avail) {
                if (!batch.empty()) break;
                rem = avail;
            }
            const uint8_t* base = static_cast<const uint8_t*>(iovs[scan_idx].iov_base);
            if (!base && rem > 0) {
                err = "writev_all: null iov_base with non-zero length";
                return false;
            }
            struct iovec v;
            v.iov_base = const_cast<uint8_t*>(base + scan_off);
            v.iov_len = rem;
            batch.push_back(v);
            batch_bytes += rem;
            scan_off += rem;
            if (scan_off >= len) {
                ++scan_idx;
                scan_off = 0;
            }
        }

        if (batch.empty()) break;

        size_t bi = 0;
        size_t rem_batch = batch_bytes;
        while (bi < batch.size()) {
            ssize_t w = writev_fn(batch.data() + bi, static_cast<int>(batch.size() - bi));
            if (w < 0) {
                if (errno == EINTR) continue;
                err = std::string("writev failed: ") + std::strerror(errno);
                return false;
            }
            if (w == 0) {
                err = "writev failed: zero-length write";
                return false;
            }
            size_t written = static_cast<size_t>(w);
            if (written > rem_batch) {
                err = "writev failed: wrote more bytes than submitted";
                return false;
            }
            rem_batch -= written;
            while (bi < batch.size() && written >= batch[bi].iov_len) {
                written -= batch[bi].iov_len;
                ++bi;
            }
            if (written > 0 && bi < batch.size()) {
                batch[bi].iov_base = static_cast<uint8_t*>(batch[bi].iov_base) + written;
                batch[bi].iov_len -= written;
            }
        }

        idx = scan_idx;
        off = scan_off;
    }
    return true;
}

inline bool writev_all_fd(
    int fd,
    const struct iovec* iovs,
    size_t count,
    std::string& err,
    size_t iov_limit = 0,
    size_t max_bytes_per_call = kWritevMaxBytesPerCall)
{
    if (fd < 0) {
        err = "writev_all_fd: invalid file descriptor";
        return false;
    }
    const size_t sys_max = default_iov_max();
    const size_t eff_limit = (iov_limit > 0) ? std::min(iov_limit, sys_max) : sys_max;
    return writev_all_with_fn(
        iovs, count,
        [fd](const struct iovec* v, int n) -> ssize_t {
            if (n == 1) return ::write(fd, v[0].iov_base, v[0].iov_len);
            return ::writev(fd, v, n);
        },
        err, eff_limit, max_bytes_per_call);
}

inline bool writev_file_all(
    const std::string& path,
    const struct iovec* iovs,
    size_t count,
    mode_t mode,
    std::string& err,
    size_t iov_limit = 0)
{
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, mode);
    if (fd < 0) {
        err = "cannot open output file '" + path + "': " + std::strerror(errno);
        return false;
    }
    bool ok = writev_all_fd(fd, iovs, count, err, iov_limit);
    if (::close(fd) != 0) {
        if (ok) {
            err = "close failed for '" + path + "': " + std::strerror(errno);
        }
        return false;
    }
    return ok;
}

} // namespace gpucc
