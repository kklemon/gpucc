#include "daemon/daemon_link_cache.hpp"
#include "core/dev_utils.cuh"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <ctime>
#include <cuda_runtime.h>
#include <thread>

namespace {

size_t align_up16(size_t v) {
    return (v + 15ULL) & ~15ULL;
}

std::string basename_of(const std::string& p) {
    size_t slash = p.find_last_of('/');
    return (slash == std::string::npos) ? p : p.substr(slash + 1);
}

void hash_bytes_128_dlc(const uint8_t* p, size_t sz, uint64_t& lo, uint64_t& hi) {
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

} // namespace

CachedLinkInput::~CachedLinkInput() {
    release_vram();
}

void CachedLinkInput::release_vram() {
    if (d_slab) {
        cudaFree(d_slab);
        d_slab = nullptr;
    }
    slab_bytes = 0;
    h_slab.clear();
    h_slab.shrink_to_fit();
    for (auto& m : members) {
        m.d_ptr = nullptr;
        m.h_ptr = nullptr;
    }
}

bool CachedLinkInput::validate_unchanged() const {
    if (!file_sig.matches_disk()) return false;
    struct timespec now_ts{};
    ::clock_gettime(CLOCK_REALTIME, &now_ts);

    // Racy-clean check for recently modified files (within 2s) to catch same-jiffy same-size overwrites
    int64_t age = (int64_t)now_ts.tv_sec - (int64_t)file_sig.mtime_sec;
    if (!is_archive && age >= -2 && age <= 2) {
        std::vector<uint8_t> tmp;
        if (!host_elf::read_whole_file(canonical_path, tmp)) return false;
        if (tmp.size() != h_slab.size()) return false;
        if (!tmp.empty() && std::memcmp(tmp.data(), h_slab.data(), tmp.size()) != 0) return false;
    } else if (is_archive && !is_thin_archive && age >= -2 && age <= 2) {
        std::vector<uint8_t> tmp;
        if (!host_elf::read_whole_file(canonical_path, tmp)) return false;
        uint64_t lo = 0, hi = 0;
        hash_bytes_128_dlc(tmp.data(), tmp.size(), lo, hi);
        if (lo != content_hash_lo || hi != content_hash_hi) return false;
    }

    if (is_thin_archive) {
        for (size_t i = 0; i < thin_member_sigs.size(); ++i) {
            const auto& msig = thin_member_sigs[i];
            if (!msig.matches_disk()) return false;
            int64_t mage = (int64_t)now_ts.tv_sec - (int64_t)msig.mtime_sec;
            if (mage >= -2 && mage <= 2 && i < members.size()) {
                std::vector<uint8_t> tmp;
                if (!host_elf::read_whole_file(msig.path, tmp)) return false;
                if (tmp.size() != members[i].size) return false;
                if (!tmp.empty() && members[i].h_ptr &&
                    std::memcmp(tmp.data(), members[i].h_ptr, tmp.size()) != 0) {
                    return false;
                }
            }
        }
    }
    return true;
}

const CachedLinkInput* DaemonLinkCache::get_or_load(
    const std::string& path,
    bool& out_hit,
    std::string* err_out)
{
    out_hit = false;
    std::string cpath = host_elf::canonicalize_link_path(path);

    auto it = entries.find(cpath);
    if (it != entries.end()) {
        if (it->second->validate_unchanged()) {
            cache_hits++;
            out_hit = true;
            return it->second.get();
        }
        // Invalidated on disk: reclaim old VRAM before reloading
        if (total_vram_bytes >= it->second->slab_bytes) {
            total_vram_bytes -= it->second->slab_bytes;
        } else {
            total_vram_bytes = 0;
        }
        it->second->release_vram();
        entries.erase(it);
    }

    cache_misses++;
    auto entry = std::make_unique<CachedLinkInput>();
    entry->canonical_path = cpath;

    if (!entry->file_sig.capture(cpath)) {
        if (err_out) *err_out = "cannot stat link input '" + path + "'";
        return nullptr;
    }

    std::vector<uint8_t> raw;
    if (!host_elf::read_whole_file(cpath, raw)) {
        if (err_out) *err_out = "cannot read link input '" + path + "'";
        return nullptr;
    }
    disk_reads++;

    if (host_elf::is_gnu_archive_magic(raw.data(), raw.size())) {
        host_elf::ParsedArchive parsed;
        if (!host_elf::parse_gnu_archive(raw.data(), raw.size(), cpath, parsed, err_out)) {
            return nullptr;
        }
        entry->is_archive      = true;
        entry->is_thin_archive = parsed.is_thin;
        entry->ar_symtab       = std::move(parsed.symtab);

        const size_t nm = parsed.members.size();
        entry->members.resize(nm);

        if (parsed.is_thin) {
            // Thin archive: read all external .o member files (parallel when large)
            std::vector<std::vector<uint8_t>> mbytes(nm);
            entry->thin_member_sigs.resize(nm);
            std::atomic<bool> read_ok{true};
            std::atomic<uint64_t> reads_done{0};

            auto load_one = [&](size_t idx) {
                const std::string& mp = parsed.members[idx].resolved_path;
                if (!entry->thin_member_sigs[idx].capture(mp) ||
                    !host_elf::read_whole_file(mp, mbytes[idx])) {
                    read_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                reads_done.fetch_add(1, std::memory_order_relaxed);
            };

            if (nm >= 8) {
                unsigned nthr = std::thread::hardware_concurrency();
                if (nthr < 4) nthr = 4;
                if (nthr > 16) nthr = 16;
                if (nthr > nm) nthr = (unsigned)nm;
                std::atomic<size_t> next{0};
                std::vector<std::thread> ths;
                ths.reserve(nthr);
                for (unsigned t = 0; t < nthr; t++) {
                    ths.emplace_back([&]() {
                        while (true) {
                            size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= nm) break;
                            load_one(idx);
                        }
                    });
                }
                for (auto& th : ths) th.join();
            } else {
                for (size_t i = 0; i < nm; i++) load_one(i);
            }
            disk_reads += reads_done.load(std::memory_order_relaxed);
            if (!read_ok.load(std::memory_order_relaxed)) {
                if (err_out) *err_out = "failed to read member(s) of thin archive '" + path + "'";
                return nullptr;
            }

            // Pack all thin members contiguously (16-byte aligned) for 1 single H2D upload
            size_t total_packed = 0;
            std::vector<size_t> offs(nm, 0);
            for (size_t i = 0; i < nm; i++) {
                offs[i] = total_packed;
                total_packed += align_up16(mbytes[i].size());
            }

            if (total_packed > 0) {
                std::vector<uint8_t> packed(total_packed, 0);
                for (size_t i = 0; i < nm; i++) {
                    if (!mbytes[i].empty()) {
                        memcpy(packed.data() + offs[i], mbytes[i].data(), mbytes[i].size());
                    }
                }
                CUDA_CHECK(cudaMalloc(&entry->d_slab, total_packed));
                CUDA_CHECK(cudaMemcpy(entry->d_slab, packed.data(), total_packed, cudaMemcpyHostToDevice));
                entry->slab_bytes = total_packed;
                entry->h_slab     = std::move(packed);
                total_h2d_bytes  += total_packed;
                total_vram_bytes += total_packed;
            }
            {
                uint64_t rlo = 0, rhi = 0, slo = 0, shi = 0;
                hash_bytes_128_dlc(raw.data(), raw.size(), rlo, rhi);
                hash_bytes_128_dlc(entry->h_slab.data(), entry->h_slab.size(), slo, shi);
                entry->content_hash_lo = rlo ^ (slo * 0x9e3779b97f4a7c15ULL);
                entry->content_hash_hi = rhi ^ (shi * 0xbf58476d1ce4e5b9ULL);
            }

            for (size_t i = 0; i < nm; i++) {
                auto& cm = entry->members[i];
                cm.name     = parsed.members[i].name;
                cm.basename = parsed.members[i].basename;
                cm.size     = (uint32_t)mbytes[i].size();
                cm.d_ptr    = (cm.size > 0 && entry->d_slab) ? (entry->d_slab + offs[i]) : nullptr;
                cm.h_ptr    = (cm.size > 0 && !entry->h_slab.empty()) ? (entry->h_slab.data() + offs[i]) : nullptr;
                cm.is_elf64 = host_elf::is_elf64_magic(mbytes[i].data(), mbytes[i].size());
            }
        } else {
            // Normal archive: pack all members contiguously (16-byte aligned) into 1 H2D upload
            size_t total_packed = 0;
            std::vector<size_t> offs(nm, 0);
            for (size_t i = 0; i < nm; i++) {
                offs[i] = total_packed;
                total_packed += align_up16(parsed.members[i].size);
            }

            if (total_packed > 0) {
                std::vector<uint8_t> packed(total_packed, 0);
                for (size_t i = 0; i < nm; i++) {
                    if (parsed.members[i].size > 0) {
                        memcpy(packed.data() + offs[i],
                               raw.data() + parsed.members[i].data_offset,
                               parsed.members[i].size);
                    }
                }
                CUDA_CHECK(cudaMalloc(&entry->d_slab, total_packed));
                CUDA_CHECK(cudaMemcpy(entry->d_slab, packed.data(), total_packed, cudaMemcpyHostToDevice));
                entry->slab_bytes = total_packed;
                entry->h_slab     = std::move(packed);
                total_h2d_bytes  += total_packed;
                total_vram_bytes += total_packed;
            }
            hash_bytes_128_dlc(raw.data(), raw.size(), entry->content_hash_lo, entry->content_hash_hi);

            for (size_t i = 0; i < nm; i++) {
                auto& cm = entry->members[i];
                const auto& pm = parsed.members[i];
                cm.name     = pm.name;
                cm.basename = pm.basename;
                cm.size     = (uint32_t)pm.size;
                cm.d_ptr    = (cm.size > 0 && entry->d_slab) ? (entry->d_slab + offs[i]) : nullptr;
                cm.h_ptr    = (cm.size > 0 && !entry->h_slab.empty()) ? (entry->h_slab.data() + offs[i]) : nullptr;
                cm.is_elf64 = host_elf::is_elf64_magic(raw.data() + pm.data_offset, pm.size);
            }
        }
    } else {
        // Standalone .o, .so, or linker script
        entry->is_archive      = false;
        entry->is_thin_archive = false;
        entry->is_elf64        = host_elf::is_elf64_magic(raw.data(), raw.size());

        uint32_t raw_sz = (uint32_t)raw.size();
        hash_bytes_128_dlc(raw.data(), raw.size(), entry->content_hash_lo, entry->content_hash_hi);
        if (!raw.empty()) {
            size_t alloc_sz = align_up16(raw.size());
            CUDA_CHECK(cudaMalloc(&entry->d_slab, alloc_sz));
            CUDA_CHECK(cudaMemcpy(entry->d_slab, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            entry->slab_bytes = alloc_sz;
            entry->h_slab     = std::move(raw);
            total_h2d_bytes  += raw_sz;
            total_vram_bytes += alloc_sz;
        }
        CachedLinkMember cm;
        cm.name     = cpath;
        cm.basename = basename_of(cpath);
        cm.d_ptr    = entry->d_slab;
        cm.h_ptr    = entry->h_slab.empty() ? nullptr : entry->h_slab.data();
        cm.size     = raw_sz;
        cm.is_elf64 = entry->is_elf64;
        entry->members.push_back(std::move(cm));
    }

    const CachedLinkInput* ret = entry.get();
    entries.emplace(std::move(cpath), std::move(entry));
    return ret;
}

void DaemonLinkCache::invalidate_path(const std::string& path) {
    std::string cpath = host_elf::canonicalize_link_path(path);
    auto it = entries.find(cpath);
    if (it != entries.end()) {
        if (total_vram_bytes >= it->second->slab_bytes) {
            total_vram_bytes -= it->second->slab_bytes;
        } else {
            total_vram_bytes = 0;
        }
        it->second->release_vram();
        entries.erase(it);
    }
}

void DaemonLinkCache::release_all() {
    for (auto& kv : entries) {
        if (kv.second) kv.second->release_vram();
    }
    entries.clear();
    total_vram_bytes = 0;
}
