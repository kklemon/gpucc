#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

using ArchiveSymbols = std::vector<std::vector<std::string_view>>;

// Scatter/gather the object buffers directly. The caller owns fd.
inline bool write_gnu_ar_members(
    int fd, const std::vector<std::string>& names,
    const std::vector<const uint8_t*>& ptrs,
    const std::vector<size_t>& sizes,
    bool append, const ArchiveSymbols* symbols = nullptr)
{
    const size_t n = names.size();
    if (ptrs.size() != n || sizes.size() != n) return false;
    std::string ext_names;
    std::vector<size_t> ext_off(n, (size_t)-1);
    for (size_t i = 0; i < n; i++) {
        if (names[i].find_first_of("\r\n") != std::string::npos || sizes[i] > 9999999999ULL)
            return false;
        if (names[i].size() > 15 || names[i].find(' ') != std::string::npos) {
            ext_off[i] = ext_names.size();
            ext_names.append(names[i]);
            ext_names.append("/\n", 2);
        }
    }
    if (!ext_names.empty() && (ext_names.size() & 1)) ext_names.push_back('\n');

    // GNU ar's "/" contains a big-endian count, a 32-bit member header
    // offset for each definition and a NUL-terminated string per symbol.
    // Keep the CUDA append path unindexed. An index needs all members.
    std::vector<uint8_t> index;
    if (symbols) {
        if (append || symbols->size() != n) return false;
        size_t num = 0, bytes = 4;
        for (const auto& member : *symbols) {
            num += member.size();
            for (auto name : member) bytes += 4 + name.size() + 1;
        }
        bytes += bytes & 1;
        size_t offset = 8 + 60 + bytes + (ext_names.empty() ? 0 : 60 + ext_names.size());
        if (offset > UINT32_MAX) return false;
        index.resize(bytes);
        size_t cursor = 0, strings = 4 + 4 * num;
        auto put32 = [&](uint32_t value) {
            for (int shift = 24; shift >= 0; shift -= 8)
                index[cursor++] = uint8_t(value >> shift);
        };
        put32(num);
        for (size_t i = 0; i < n; ++i) {
            if (offset > UINT32_MAX) return false;
            for (auto name : (*symbols)[i]) {
                put32(offset);
                memcpy(index.data() + strings, name.data(), name.size());
                strings += name.size() + 1;
            }
            offset += 60 + sizes[i] + (sizes[i] & 1);
        }
    }

    // Pre-format all tiny 60-byte headers in one compact buffer (~110 KB for 1,891 files)
    std::vector<char> hdrs;
    hdrs.reserve((n + 3) * 60 + 8);
    auto push_hdr = [&](const char* nm, size_t sz) -> size_t {
        size_t off = hdrs.size();
        char hdr[96];
        snprintf(hdr, sizeof(hdr), "%-16.16s%-12d%-6d%-6d%-8o%-10llu`\n",
                 nm, 0, 0, 0, 0100644, (unsigned long long)sz);
        hdrs.insert(hdrs.end(), hdr, hdr + 60);
        return off;
    };

    size_t magic_off = 0;
    if (!append) {
        const char* mag = "!<arch>\n";
        hdrs.insert(hdrs.end(), mag, mag + 8);
    }
    if (symbols) push_hdr("/", index.size());
    size_t ext_hdr_off = (size_t)-1;
    if (!ext_names.empty()) ext_hdr_off = push_hdr("//", ext_names.size());
    std::vector<size_t> mem_hdr_off(n);
    for (size_t i = 0; i < n; i++) {
        char mname[32];
        if (ext_off[i] != (size_t)-1) snprintf(mname, sizeof(mname), "/%zu", ext_off[i]);
        else snprintf(mname, sizeof(mname), "%s/", names[i].c_str());
        mem_hdr_off[i] = push_hdr(mname, sizes[i]);
    }

    static const char nl_pad[1] = {'\n'};
    std::vector<struct iovec> iovs;
    iovs.reserve(n * 3 + 5);
    auto add_iov = [&](const void* p, size_t len) {
        if (len > 0) iovs.push_back(iovec{const_cast<void*>(p), len});
    };
    if (!append) add_iov(hdrs.data() + magic_off, 8);
    if (symbols) {
        add_iov(hdrs.data() + 8, 60);
        add_iov(index.data(), index.size());
    }
    if (ext_hdr_off != (size_t)-1) {
        add_iov(hdrs.data() + ext_hdr_off, 60);
        add_iov(ext_names.data(), ext_names.size());
    }
    for (size_t i = 0; i < n; i++) {
        add_iov(hdrs.data() + mem_hdr_off[i], 60);
        add_iov(ptrs[i], sizes[i]);
        if (sizes[i] & 1) add_iov(nl_pad, 1);
    }

    size_t idx = 0;
    while (idx < iovs.size()) {
        int cnt = (int)((iovs.size() - idx > 512) ? 512 : (iovs.size() - idx));
        ssize_t w = ::writev(fd, iovs.data() + idx, cnt);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        size_t rem = (size_t)w;
        while (rem > 0 && idx < iovs.size()) {
            if (rem >= iovs[idx].iov_len) {
                rem -= iovs[idx].iov_len;
                idx++;
            } else {
                iovs[idx].iov_base = (uint8_t*)iovs[idx].iov_base + rem;
                iovs[idx].iov_len -= rem;
                rem = 0;
            }
        }
    }
    return true;
}

inline bool write_gnu_ar_archive(
    const std::string& path,
    const std::vector<std::string>& names,
    const std::vector<const uint8_t*>& ptrs,
    const std::vector<size_t>& sizes,
    bool append = false)
{
    int flags = O_WRONLY | O_CREAT | (append ? O_APPEND : O_TRUNC);
    int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) {
        fprintf(stderr, "gpucc: failed to open archive %s\n", path.c_str());
        return false;
    }
    bool ok = write_gnu_ar_members(fd, names, ptrs, sizes, append);
    return ::close(fd) == 0 && ok;
}
