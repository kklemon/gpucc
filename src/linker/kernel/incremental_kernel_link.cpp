#include "linker/kernel/incremental_kernel_link.hpp"
#include "core/elf_format.hpp"
#include "linker/kernel/gpu_kallsyms.hpp"
#include "linker/kernel/gpu_klink_pool.hpp"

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
#include <string_view>
#include <thread>
#include <vector>

namespace gpucc::klink {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::atomic<uint64_t> g_inc_tmp_seq{0};

bool force_no_reflink() {
    const char* env = std::getenv("GPUCC_FORCE_NO_REFLINK");
    return env && env[0] && std::strcmp(env, "0") != 0;
}

std::string parent_dir_of(const std::string& p) {
    size_t sl = p.find_last_of('/');
    if (sl == std::string::npos) return ".";
    if (sl == 0) return "/";
    return p.substr(0, sl);
}

inline void put_le16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

inline void put_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

inline void put_le64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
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

bool pwrite_all_fd(int fd, const uint8_t* data, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = ::pwrite(fd, data + done, len - done, off + (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

bool copy_fd_pread(int src_fd, size_t total_len, int dst_fd) {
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

int open_unlinked_same_fs_fd(dev_t target_dev, const std::string& fallback_dir) {
    auto try_dir = [&](const std::string& dir) -> int {
        if (dir.empty()) return -1;
        struct stat dst{};
        if (::stat(dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode)) return -1;
        if (target_dev != 0 && dst.st_dev != target_dev) return -1;
        uint64_t seq = g_inc_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        std::string p = dir + "/.gpucc_inc_" + std::to_string(::getpid()) + "_" + std::to_string(seq);
        int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0) ::unlink(p.c_str());
        return fd;
    };
    int fd = try_dir("/tmp");
    if (fd >= 0) return fd;
    return try_dir(fallback_dir);
}

int capture_cow_fd_from_file(const std::string& path, dev_t& out_dev) {
    out_dev = 0;
    if (force_no_reflink() || path.empty()) return -1;
    int sfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (sfd < 0) return -1;
    struct stat st{};
    if (::fstat(sfd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        ::close(sfd);
        return -1;
    }
    int cfd = open_unlinked_same_fs_fd(st.st_dev, parent_dir_of(path));
    if (cfd < 0) {
        ::close(sfd);
        return -1;
    }
    if (::ioctl(cfd, FICLONE, sfd) != 0) {
        ::close(cfd);
        ::close(sfd);
        return -1;
    }
    ::close(sfd);
    out_dev = st.st_dev;
    return cfd;
}

// Local slice-by-8 CRC32 + GF(2) 65535/65540 shift matrices (matches fast_bzimage.cpp bit-for-bit!)
struct IncCrcTables {
    uint32_t t[8][256];
    uint32_t m_65535[32];
    uint32_t m_65540[32];

    static uint32_t gf2_mul(const uint32_t* mat, uint32_t vec) {
        uint32_t sum = 0;
        while (vec) {
            if (vec & 1u) sum ^= *mat;
            vec >>= 1;
            ++mat;
        }
        return sum;
    }
    static void gf2_sq(uint32_t* sq, const uint32_t* mat) {
        for (int n = 0; n < 32; ++n) sq[n] = gf2_mul(mat, mat[n]);
    }
    static void build_shift(uint32_t out[32], size_t nbytes) {
        uint32_t even[32], odd[32];
        odd[0] = 0xEDB88320u;
        uint32_t row = 1u;
        for (int n = 1; n < 32; ++n) { odd[n] = row; row <<= 1; }
        gf2_sq(even, odd);
        gf2_sq(odd, even);
        for (int n = 0; n < 32; ++n) out[n] = 1u << n;
        uint32_t cur[32], tmp[32];
        gf2_sq(cur, odd);
        size_t rem = nbytes;
        while (rem) {
            if (rem & 1u) {
                for (int n = 0; n < 32; ++n) tmp[n] = gf2_mul(cur, out[n]);
                std::memcpy(out, tmp, sizeof(tmp));
            }
            rem >>= 1;
            if (!rem) break;
            gf2_sq(tmp, cur);
            std::memcpy(cur, tmp, sizeof(tmp));
        }
    }

    IncCrcTables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[0][i] = c;
        }
        for (int s = 1; s < 8; ++s) {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t prev = t[s - 1][i];
                t[s][i] = t[0][prev & 0xFFu] ^ (prev >> 8);
            }
        }
        build_shift(m_65535, 65535);
        build_shift(m_65540, 65540);
    }
};

const IncCrcTables& inc_crc_tables() {
    static const IncCrcTables tbl;
    return tbl;
}

uint32_t crc32_slice8_local(const uint8_t* data, size_t len) {
    const auto& tbl = inc_crc_tables().t;
    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
    while (i + 8 <= len) {
        uint32_t lo, hi;
        std::memcpy(&lo, data + i, 4);
        std::memcpy(&hi, data + i + 4, 4);
        lo ^= crc;
        crc = tbl[7][lo & 0xFFu] ^
              tbl[6][(lo >> 8) & 0xFFu] ^
              tbl[5][(lo >> 16) & 0xFFu] ^
              tbl[4][(lo >> 24) & 0xFFu] ^
              tbl[3][hi & 0xFFu] ^
              tbl[2][(hi >> 8) & 0xFFu] ^
              tbl[1][(hi >> 16) & 0xFFu] ^
              tbl[0][(hi >> 24) & 0xFFu];
        i += 8;
    }
    while (i < len) {
        crc = tbl[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        ++i;
    }
    return crc ^ 0xFFFFFFFFu;
}

// Constants matching gpu_kernel_link.cu
static constexpr uint16_t SHN_ABS_V = 0xfff1;
static constexpr uint8_t  STT_FILE_V = 4;

static constexpr uint32_t R_X86_64_NONE_V  = 0;
static constexpr uint32_t R_X86_64_64_V    = 1;
static constexpr uint32_t R_X86_64_PC32_V  = 2;
static constexpr uint32_t R_X86_64_PLT32_V = 4;
static constexpr uint32_t R_X86_64_32_V    = 10;
static constexpr uint32_t R_X86_64_32S_V   = 11;
static constexpr uint32_t R_X86_64_16_V    = 12;
static constexpr uint32_t R_X86_64_PC16_V  = 13;
static constexpr uint32_t R_X86_64_8_V     = 14;
static constexpr uint32_t R_X86_64_PC8_V   = 15;
static constexpr uint32_t R_X86_64_PC64_V  = 24;

// Rolling 128-bit tuple hasher matching capture in gpu_kernel_link.cu
struct TupleHash128 {
    uint64_t lo = 14695981039346656037ULL;
    uint64_t hi = 0x9e3779b97f4a7c15ULL;

    void mix_u64(uint64_t v) {
        lo = (lo ^ v) * 0x9e3779b97f4a7c15ULL;
        lo ^= (lo >> 31);
        hi = (hi ^ (v + 0x517cc1b727220a95ULL)) * 0xbf58476d1ce4e5b9ULL;
        hi ^= (hi >> 29);
    }
    void mix_sv(std::string_view sv) {
        mix_u64((uint64_t)sv.size());
        uint64_t slo = 0, shi = 0;
        klink_hash_bytes_128(reinterpret_cast<const uint8_t*>(sv.data()), sv.size(), slo, shi);
        mix_u64(slo);
        mix_u64(shi);
    }
};

struct PatchSpan {
    uint64_t file_off = 0;
    std::vector<uint8_t> bytes;
};

struct ParsedDirtyObj {
    const elf64::Shdr* shdrs = nullptr;
    uint32_t shnum = 0;
    const char* shstrtab = nullptr;
    size_t shstrtab_sz = 0;
    const elf64::Sym* syms = nullptr;
    uint32_t nsyms = 0;
    uint32_t sym_sh_info = 0;
    const char* strtab = nullptr;
    size_t strtab_sz = 0;

    bool has_input_build_id = false;
    uint32_t global_defs_count = 0;
    uint64_t global_defs_hash_lo = 0;
    uint64_t global_defs_hash_hi = 0;
    uint32_t ksym_cands_count = 0;
    uint64_t ksym_cands_hash_lo = 0;
    uint64_t ksym_cands_hash_hi = 0;

    struct DirtyRela {
        uint32_t target_sec = 0;
        uint32_t sym_idx = 0;
        uint32_t r_type = 0;
        uint64_t r_offset = 0;
        int64_t  r_addend = 0;
    };
    std::vector<DirtyRela> relas;
};

bool parse_dirty_elf(
    const MemoryObject& mo,
    bool collect_ksym,
    ParsedDirtyObj& out,
    std::string& err)
{
    if (!mo.data || mo.size < sizeof(elf64::Ehdr)) {
        err = "Truncated ELF: " + mo.name;
        return false;
    }
    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(mo.data);
    if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' || eh->e_ident[2] != 'L' || eh->e_ident[3] != 'F') {
        err = "Not an ELF file: " + mo.name;
        return false;
    }
    if (eh->e_shoff == 0 || eh->e_shoff >= mo.size) return true;
    out.shdrs = reinterpret_cast<const elf64::Shdr*>(mo.data + eh->e_shoff);
    out.shnum = eh->e_shnum ? eh->e_shnum : (uint32_t)out.shdrs[0].sh_size;
    uint32_t shstrndx = (eh->e_shstrndx == 0xffffu) ? out.shdrs[0].sh_link : eh->e_shstrndx;
    if (shstrndx < out.shnum) {
        out.shstrtab = reinterpret_cast<const char*>(mo.data + out.shdrs[shstrndx].sh_offset);
        out.shstrtab_sz = out.shdrs[shstrndx].sh_size;
    }

    for (uint32_t i = 0; i < out.shnum; ++i) {
        if (out.shdrs[i].sh_type == elf64::SHT_SYMTAB) {
            out.syms = reinterpret_cast<const elf64::Sym*>(mo.data + out.shdrs[i].sh_offset);
            out.nsyms = (uint32_t)(out.shdrs[i].sh_size / sizeof(elf64::Sym));
            out.sym_sh_info = out.shdrs[i].sh_info;
            uint32_t lk = out.shdrs[i].sh_link;
            if (lk < out.shnum) {
                out.strtab = reinterpret_cast<const char*>(mo.data + out.shdrs[lk].sh_offset);
                out.strtab_sz = out.shdrs[lk].sh_size;
            }
            break;
        }
    }

    for (uint32_t si = 1; si < out.shnum; ++si) {
        const auto& sh = out.shdrs[si];
        if (!(sh.sh_flags & elf64::SHF_ALLOC)) continue;
        if (out.shstrtab && sh.sh_name < out.shstrtab_sz &&
            std::strcmp(out.shstrtab + sh.sh_name, ".note.gnu.build-id") == 0) {
            out.has_input_build_id = true;
            break;
        }
    }

    TupleHash128 gdh, kch;
    if (out.syms && out.strtab) {
        for (uint32_t j = out.sym_sh_info; j < out.nsyms; ++j) {
            uint16_t shndx = out.syms[j].st_shndx;
            if (shndx == 0) continue;
            uint32_t soff = out.syms[j].st_name;
            if (soff == 0 || soff >= out.strtab_sz) continue;
            const char* nm = out.strtab + soff;
            size_t nlen = std::strlen(nm);
            if (nlen == 0) continue;
            uint8_t bind = out.syms[j].st_info >> 4;
            uint8_t type = out.syms[j].st_info & 0xf;

            out.global_defs_count++;
            gdh.mix_sv(std::string_view(nm, nlen));
            gdh.mix_u64(((uint64_t)shndx << 16) | ((uint64_t)bind << 8) | type);
            gdh.mix_u64(out.syms[j].st_value);
            gdh.mix_u64(out.syms[j].st_size);

            if (collect_ksym && shndx < elf64::SHN_LORESERVE &&
                type != elf64::STT_SECTION && type != STT_FILE_V &&
                (out.shdrs[shndx].sh_flags & elf64::SHF_ALLOC) &&
                !kallsyms_is_ignored_name(nm, nlen)) {
                out.ksym_cands_count++;
                kch.mix_sv(std::string_view(nm, nlen));
                kch.mix_u64(((uint64_t)shndx << 16) | ((uint64_t)bind << 8) | type);
                kch.mix_u64(out.syms[j].st_value);
            }
        }
        if (collect_ksym) {
            uint32_t loc_end = std::min(out.sym_sh_info, out.nsyms);
            for (uint32_t j = 1; j < loc_end; ++j) {
                uint16_t shndx = out.syms[j].st_shndx;
                if (shndx == 0 || shndx >= elf64::SHN_LORESERVE) continue;
                uint8_t type = out.syms[j].st_info & 0xf;
                if (type == elf64::STT_SECTION || type == STT_FILE_V) continue;
                if (!(out.shdrs[shndx].sh_flags & elf64::SHF_ALLOC)) continue;
                uint32_t soff = out.syms[j].st_name;
                if (soff == 0 || soff >= out.strtab_sz) continue;
                const char* nm = out.strtab + soff;
                size_t nlen = std::strlen(nm);
                if (nlen == 0 || kallsyms_is_ignored_name(nm, nlen)) continue;
                uint8_t bind = out.syms[j].st_info >> 4;
                out.ksym_cands_count++;
                kch.mix_sv(std::string_view(nm, nlen));
                kch.mix_u64(((uint64_t)shndx << 16) | ((uint64_t)bind << 8) | type);
                kch.mix_u64(out.syms[j].st_value);
            }
        }
    }
    out.global_defs_hash_lo = gdh.lo;
    out.global_defs_hash_hi = gdh.hi;
    out.ksym_cands_hash_lo = kch.lo;
    out.ksym_cands_hash_hi = kch.hi;

    for (uint32_t i = 0; i < out.shnum; ++i) {
        if (out.shdrs[i].sh_type != elf64::SHT_RELA) continue;
        uint32_t tsec = out.shdrs[i].sh_info;
        if (tsec >= out.shnum || !(out.shdrs[tsec].sh_flags & elf64::SHF_ALLOC)) continue;
        uint32_t nr = (uint32_t)(out.shdrs[i].sh_size / sizeof(elf64::Rela));
        const auto* ra = reinterpret_cast<const elf64::Rela*>(mo.data + out.shdrs[i].sh_offset);
        for (uint32_t k = 0; k < nr; ++k) {
            uint32_t rsym = (uint32_t)(ra[k].r_info >> 32);
            uint32_t rtype = (uint32_t)(ra[k].r_info & 0xffffffffu);
            if (rtype == R_X86_64_NONE_V) continue;
            out.relas.push_back({tsec, rsym, rtype, ra[k].r_offset, ra[k].r_addend});
        }
    }
    return true;
}

bool apply_one_reloc_cpu(
    uint8_t* loc,
    size_t max_avail,
    uint64_t P,
    uint64_t S_plus_A,
    uint32_t r_type,
    std::string& err)
{
    auto need = [&](size_t n) -> bool {
        if (n > max_avail) {
            err = "Relocation out of section bounds";
            return false;
        }
        return true;
    };
    switch (r_type) {
        case R_X86_64_64_V:
            if (!need(8)) return false;
            put_le64(loc, S_plus_A);
            return true;
        case R_X86_64_PC32_V:
        case R_X86_64_PLT32_V: {
            if (!need(4)) return false;
            int64_t diff = (int64_t)S_plus_A - (int64_t)P;
            if (diff < -2147483648LL || diff > 2147483647LL) {
                err = "Incremental relocation PC32/PLT32 overflow";
                return false;
            }
            put_le32(loc, (uint32_t)(int32_t)diff);
            return true;
        }
        case R_X86_64_32_V:
            if (!need(4)) return false;
            if (S_plus_A > 0xFFFFFFFFULL) {
                err = "Incremental relocation R_X86_64_32 overflow";
                return false;
            }
            put_le32(loc, (uint32_t)S_plus_A);
            return true;
        case R_X86_64_32S_V: {
            if (!need(4)) return false;
            int64_t sv = (int64_t)S_plus_A;
            if (sv < -2147483648LL || sv > 2147483647LL) {
                err = "Incremental relocation R_X86_64_32S overflow";
                return false;
            }
            put_le32(loc, (uint32_t)(int32_t)sv);
            return true;
        }
        case R_X86_64_16_V:
            if (!need(2)) return false;
            put_le16(loc, (uint16_t)S_plus_A);
            return true;
        case R_X86_64_PC16_V:
            if (!need(2)) return false;
            put_le16(loc, (uint16_t)(int16_t)((int64_t)S_plus_A - (int64_t)P));
            return true;
        case R_X86_64_8_V:
            if (!need(1)) return false;
            loc[0] = (uint8_t)S_plus_A;
            return true;
        case R_X86_64_PC8_V:
            if (!need(1)) return false;
            loc[0] = (uint8_t)(int8_t)((int64_t)S_plus_A - (int64_t)P);
            return true;
        case R_X86_64_PC64_V:
            if (!need(8)) return false;
            put_le64(loc, (uint64_t)((int64_t)S_plus_A - (int64_t)P));
            return true;
        default:
            err = "Unsupported relocation type " + std::to_string(r_type);
            return false;
    }
}

// Stage an output file from (base_fd, base_dev, base_mem) + sorted/disjoint PatchSpans into a unique temp file.
bool stage_patched_file(
    const std::string& dst_path,
    mode_t mode,
    int base_fd,
    dev_t base_dev,
    const std::vector<uint8_t>& base_mem,
    size_t total_sz,
    const std::vector<PatchSpan>& spans,
    std::string& tmp_path_out,
    uint64_t& bytes_cloned,
    uint64_t& bytes_copied,
    std::string& err)
{
    tmp_path_out.clear();
    std::string dir = parent_dir_of(dst_path);
    uint64_t seq = g_inc_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = dir + "/.gpucc_patch_" + std::to_string(::getpid()) + "_" + std::to_string(seq) + ".tmp";

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode);
    if (fd < 0) {
        err = "Failed to open patch staging file in '" + dir + "': " + std::strerror(errno);
        return false;
    }
    if (::fchmod(fd, mode) != 0) {
        int e = errno;
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "Failed to chmod staging file: " + std::string(std::strerror(e));
        return false;
    }

    bool ok = false;
    bool used_clone = false;
    if (!force_no_reflink() && base_fd >= 0 && total_sz > 0) {
        struct stat dst_st{};
        if (::fstat(fd, &dst_st) == 0 && dst_st.st_dev == base_dev) {
            if (::ioctl(fd, FICLONE, base_fd) == 0) {
                used_clone = true;
                bytes_cloned += total_sz;
                ok = true;
                for (const auto& sp : spans) {
                    if (sp.bytes.empty()) continue;
                    if (!pwrite_all_fd(fd, sp.bytes.data(), sp.bytes.size(), (off_t)sp.file_off)) {
                        ok = false;
                        break;
                    }
                    bytes_copied += sp.bytes.size();
                }
            }
        }
    }

    if (!used_clone) {
        if (!base_mem.empty() && base_mem.size() == total_sz) {
            // Write base_mem cleanly with spans overlaid via pwrite (zero full-buffer mutation!)
            ok = write_all_fd(fd, base_mem.data(), base_mem.size());
            if (ok) {
                bytes_copied += base_mem.size();
                for (const auto& sp : spans) {
                    if (sp.bytes.empty()) continue;
                    if (!pwrite_all_fd(fd, sp.bytes.data(), sp.bytes.size(), (off_t)sp.file_off)) {
                        ok = false;
                        break;
                    }
                }
            }
        } else if (base_fd >= 0) {
            ok = copy_fd_pread(base_fd, total_sz, fd);
            if (ok) {
                bytes_copied += total_sz;
                for (const auto& sp : spans) {
                    if (sp.bytes.empty()) continue;
                    if (!pwrite_all_fd(fd, sp.bytes.data(), sp.bytes.size(), (off_t)sp.file_off)) {
                        ok = false;
                        break;
                    }
                }
            }
        } else if (total_sz == 0) {
            ok = true;
        }
    }

    int close_rc = ::close(fd);
    if (!ok || close_rc != 0) {
        int e = errno;
        ::unlink(tmp_path.c_str());
        err = "Failed writing patched output '" + dst_path + "': " + std::strerror(e);
        return false;
    }
    tmp_path_out = std::move(tmp_path);
    return true;
}

} // namespace

// ============================================================
// Shared Helpers
// ============================================================
void klink_hash_bytes_128(const uint8_t* p, size_t sz, uint64_t& lo, uint64_t& hi) {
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

void klink_hash_lds_128(const KernelLinkOptions& opts, uint64_t& lo, uint64_t& hi, bool& ok) {
    lo = 0; hi = 0; ok = false;
    if (!opts.lds_text.empty()) {
        klink_hash_bytes_128(reinterpret_cast<const uint8_t*>(opts.lds_text.data()), opts.lds_text.size(), lo, hi);
        ok = true;
        return;
    }
    if (opts.lds_path.empty()) return;
    int fd = ::open(opts.lds_path.c_str(), O_RDONLY);
    if (fd < 0) return;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return;
    }
    std::vector<uint8_t> buf((size_t)st.st_size);
    size_t got = 0;
    while (got < buf.size()) {
        ssize_t r = ::read(fd, buf.data() + got, buf.size() - got);
        if (r < 0) { if (errno == EINTR) continue; ::close(fd); return; }
        if (r == 0) break;
        got += (size_t)r;
    }
    ::close(fd);
    klink_hash_bytes_128(buf.data(), got, lo, hi);
    ok = true;
}

std::vector<uint8_t> klink_make_build_id_note(size_t num_objs, size_t num_relas, uint64_t seed) {
    std::vector<uint8_t> note(36, 0);
    uint32_t hdr[3] = {4u, 20u, 3u};
    std::memcpy(note.data(), hdr, 12);
    note[12] = 'G'; note[13] = 'N'; note[14] = 'U'; note[15] = '\0';
    uint64_t h1 = 0xcbf29ce484222325ULL ^ seed ^ (num_objs * 0x9e3779b97f4a7c15ULL);
    uint64_t h2 = 0x84222325cbf29ce4ULL ^ (num_relas * 0xbf58476d1ce4e5b9ULL);
    for (int i = 0; i < 20; ++i) {
        h1 ^= (uint64_t)i * 0x100000001b3ULL;
        h1 *= 0x100000001b3ULL;
        h2 = (h2 ^ (h1 >> 32)) * 0x94d049bb133111ebULL;
        note[16 + i] = (uint8_t)((h1 ^ h2) & 0xFFu);
    }
    return note;
}

// ============================================================
// IncrementalLinkPlan Lifetime
// ============================================================
IncrementalLinkPlan::~IncrementalLinkPlan() {
    release_fds();
}

IncrementalLinkPlan::IncrementalLinkPlan(IncrementalLinkPlan&& o) noexcept
    : valid(o.valid),
      generation(o.generation),
      lds_hash_lo(o.lds_hash_lo),
      lds_hash_hi(o.lds_hash_hi),
      max_page_size(o.max_page_size),
      is_pie(o.is_pie),
      build_id_sha1(o.build_id_sha1),
      enable_kallsyms(o.enable_kallsyms),
      kallsyms_all_symbols(o.kallsyms_all_symbols),
      kallsyms_absolute_percpu(o.kallsyms_absolute_percpu),
      enable_sorttable(o.enable_sorttable),
      emit_symtab(o.emit_symtab),
      strip_debug(o.strip_debug),
      strip_all(o.strip_all),
      do_kallsyms(o.do_kallsyms),
      has_lazy_archives(o.has_lazy_archives),
      included_obj_count(o.included_obj_count),
      total_r_hint(o.total_r_hint),
      has_synthesized_build_id(o.has_synthesized_build_id),
      build_id_file_off(o.build_id_file_off),
      entry_vaddr(o.entry_vaddr),
      load_img_end(o.load_img_end),
      total_elf_size(o.total_elf_size),
      objs(std::move(o.objs)),
      global_sym_vma(std::move(o.global_sym_vma)),
      out_sections(std::move(o.out_sections)),
      exported_symbols(std::move(o.exported_symbols)),
      base_vmlinux(std::move(o.base_vmlinux)),
      base_vmlinux_fd(o.base_vmlinux_fd),
      base_vmlinux_dev(o.base_vmlinux_dev),
      has_bzimage(o.has_bzimage),
      bz_layout(std::move(o.bz_layout)),
      base_bzimage_fd(o.base_bzimage_fd),
      base_bzimage_dev(o.base_bzimage_dev)
{
    o.valid = false;
    o.base_vmlinux_fd = -1;
    o.base_vmlinux_dev = 0;
    o.base_bzimage_fd = -1;
    o.base_bzimage_dev = 0;
}

IncrementalLinkPlan& IncrementalLinkPlan::operator=(IncrementalLinkPlan&& o) noexcept {
    if (this != &o) {
        release_fds();
        valid = o.valid;
        generation = o.generation;
        lds_hash_lo = o.lds_hash_lo;
        lds_hash_hi = o.lds_hash_hi;
        max_page_size = o.max_page_size;
        is_pie = o.is_pie;
        build_id_sha1 = o.build_id_sha1;
        enable_kallsyms = o.enable_kallsyms;
        kallsyms_all_symbols = o.kallsyms_all_symbols;
        kallsyms_absolute_percpu = o.kallsyms_absolute_percpu;
        enable_sorttable = o.enable_sorttable;
        emit_symtab = o.emit_symtab;
        strip_debug = o.strip_debug;
        strip_all = o.strip_all;
        do_kallsyms = o.do_kallsyms;
        has_lazy_archives = o.has_lazy_archives;
        included_obj_count = o.included_obj_count;
        total_r_hint = o.total_r_hint;
        has_synthesized_build_id = o.has_synthesized_build_id;
        build_id_file_off = o.build_id_file_off;
        entry_vaddr = o.entry_vaddr;
        load_img_end = o.load_img_end;
        total_elf_size = o.total_elf_size;
        objs = std::move(o.objs);
        global_sym_vma = std::move(o.global_sym_vma);
        out_sections = std::move(o.out_sections);
        exported_symbols = std::move(o.exported_symbols);
        base_vmlinux = std::move(o.base_vmlinux);
        base_vmlinux_fd = o.base_vmlinux_fd;
        base_vmlinux_dev = o.base_vmlinux_dev;
        has_bzimage = o.has_bzimage;
        bz_layout = std::move(o.bz_layout);
        base_bzimage_fd = o.base_bzimage_fd;
        base_bzimage_dev = o.base_bzimage_dev;
        o.valid = false;
        o.base_vmlinux_fd = -1;
        o.base_vmlinux_dev = 0;
        o.base_bzimage_fd = -1;
        o.base_bzimage_dev = 0;
    }
    return *this;
}

void IncrementalLinkPlan::release_fds() {
    if (base_vmlinux_fd >= 0) {
        ::close(base_vmlinux_fd);
        base_vmlinux_fd = -1;
    }
    base_vmlinux_dev = 0;
    if (base_bzimage_fd >= 0) {
        ::close(base_bzimage_fd);
        base_bzimage_fd = -1;
    }
    base_bzimage_dev = 0;
}

void IncrementalLinkPlan::clear() {
    release_fds();
    valid = false;
    objs.clear();
    global_sym_vma.clear();
    out_sections.clear();
    exported_symbols.clear();
    base_vmlinux.clear();
    has_bzimage = false;
    bz_layout = BzImagePackedLayout{};
}

// ============================================================
// IncrementalLinkCache
// ============================================================
IncrementalLinkCache& IncrementalLinkCache::instance() {
    static IncrementalLinkCache inst;
    return inst;
}

void IncrementalLinkCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    plan_.clear();
}

IncrementalLinkStats IncrementalLinkCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

bool IncrementalLinkCache::has_plan() const {
    std::lock_guard<std::mutex> lk(mu_);
    return plan_.valid;
}

void IncrementalLinkCache::store_full_plan(
    IncrementalLinkPlan&& plan,
    const std::string& vmlinux_published_path,
    const uint8_t* vmlinux_mem,
    size_t vmlinux_sz,
    const std::string& bzimage_published_path,
    const BzImagePackedLayout* bz_layout)
{
    if (!plan.valid || plan.total_elf_size == 0) return;

    if (vmlinux_mem && vmlinux_sz == plan.total_elf_size) {
        plan.base_vmlinux.assign(vmlinux_mem, vmlinux_mem + vmlinux_sz);
    } else if (!vmlinux_published_path.empty()) {
        int rfd = ::open(vmlinux_published_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (rfd < 0) return;
        struct stat st{};
        bool ok = (::fstat(rfd, &st) == 0 && (size_t)st.st_size == plan.total_elf_size);
        if (ok) {
            plan.base_vmlinux.resize(plan.total_elf_size);
            size_t done = 0;
            while (done < plan.total_elf_size) {
                ssize_t r = ::pread(rfd, plan.base_vmlinux.data() + done, plan.total_elf_size - done, (off_t)done);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (r == 0) { ok = false; break; }
                done += (size_t)r;
            }
        }
        ::close(rfd);
        if (!ok) {
            plan.base_vmlinux.clear();
            return;
        }
    } else {
        return;
    }

    plan.base_vmlinux_fd = capture_cow_fd_from_file(vmlinux_published_path, plan.base_vmlinux_dev);

    if (bz_layout && !bzimage_published_path.empty() && bz_layout->total_bz_sz > 0) {
        plan.has_bzimage = true;
        plan.bz_layout = *bz_layout;
        plan.base_bzimage_fd = capture_cow_fd_from_file(bzimage_published_path, plan.base_bzimage_dev);
        if (plan.base_bzimage_fd >= 0) {
            // Free in-memory 46MB bz_bytes when backed by zero-cost CoW fd!
            plan.bz_layout.bz_bytes.clear();
            plan.bz_layout.bz_bytes.shrink_to_fit();
        }
    } else {
        plan.has_bzimage = false;
        plan.bz_layout = BzImagePackedLayout{};
    }

    std::lock_guard<std::mutex> lk(mu_);
    plan.generation = plan_.generation + 1;
    plan_ = std::move(plan);
}

PatchOutcome IncrementalLinkCache::try_patch_and_publish(
    const KernelLinkOptions& opts,
    const std::string& vmlinux_dst,
    const std::string& linux_tree,
    const std::string& bzimage_dst,
    IncrementalPatchReport& report,
    std::string& err)
{
    auto t_all = Clock::now();
    auto t0 = t_all;
    report = IncrementalPatchReport{};

    std::lock_guard<std::mutex> lk(mu_);
    auto do_fallback = [&](const char* reason) -> PatchOutcome {
        report.outcome = PatchOutcome::Fallback;
        report.fallback_reason = reason;
        report.total_ms = ms_since(t_all);
        stats_.full_fallbacks++;
        stats_.fallbacks_by_reason[reason]++;
        return PatchOutcome::Fallback;
    };
    auto do_link_error = [&](const std::string& msg) -> PatchOutcome {
        report.outcome = PatchOutcome::LinkError;
        report.total_ms = ms_since(t_all);
        err = msg;
        stats_.link_errors++;
        return PatchOutcome::LinkError;
    };

    if (!plan_.valid) return do_fallback("no_retained_plan");
    if (!opts.input_files.empty()) return do_fallback("has_raw_input_files");
    if (!opts.compact_skip_section.empty()) return do_fallback("compact_skip_mode");

    // 1. Verify link options & linker script digest match retained plan
    if (opts.max_page_size != plan_.max_page_size ||
        opts.is_pie != plan_.is_pie ||
        opts.build_id_sha1 != plan_.build_id_sha1 ||
        opts.enable_kallsyms != plan_.enable_kallsyms ||
        opts.kallsyms_all_symbols != plan_.kallsyms_all_symbols ||
        opts.kallsyms_absolute_percpu != plan_.kallsyms_absolute_percpu ||
        opts.enable_sorttable != plan_.enable_sorttable ||
        opts.emit_symtab != plan_.emit_symtab ||
        opts.strip_debug != plan_.strip_debug ||
        opts.strip_all != plan_.strip_all) {
        return do_fallback("options_changed");
    }

    uint64_t lds_lo = 0, lds_hi = 0;
    bool lds_ok = false;
    klink_hash_lds_128(opts, lds_lo, lds_hi, lds_ok);
    if (!lds_ok || lds_lo != plan_.lds_hash_lo || lds_hi != plan_.lds_hash_hi) {
        return do_fallback("lds_changed");
    }

    const size_t n_objs = opts.memory_objects.size();
    if (n_objs != plan_.objs.size()) {
        return do_fallback("object_count_changed");
    }

    // 2. Parallel dirty-object detection across all inputs
    std::vector<uint64_t> cur_lo(n_objs, 0);
    std::vector<uint64_t> cur_hi(n_objs, 0);
    std::vector<uint8_t> is_dirty(n_objs, 0);
    std::atomic<bool> meta_mismatch{false};

    FastThreadPool::instance().parallel_for(n_objs, opts.num_threads, [&](size_t b, size_t e, int) {
        for (size_t i = b; i < e; ++i) {
            if (meta_mismatch.load(std::memory_order_relaxed)) return;
            const auto& mo = opts.memory_objects[i];
            const auto& po = plan_.objs[i];
            int eff_grp = mo.whole_archive ? -1 : mo.group_id;
            if (mo.name != po.name || mo.whole_archive != po.whole_archive || eff_grp != po.group_id) {
                meta_mismatch.store(true, std::memory_order_relaxed);
                return;
            }
            if (!mo.data || mo.size == 0) {
                if (po.obj_size != 0) is_dirty[i] = 1;
                continue;
            }
            uint64_t lo = 0, hi = 0;
            klink_hash_bytes_128(mo.data, mo.size, lo, hi);
            cur_lo[i] = lo;
            cur_hi[i] = hi;
            if (mo.size != po.obj_size || lo != po.obj_hash_lo || hi != po.obj_hash_hi) {
                is_dirty[i] = 1;
            }
        }
    });

    if (meta_mismatch.load()) return do_fallback("input_order_or_flags_changed");

    std::vector<size_t> dirty_indices;
    for (size_t i = 0; i < n_objs; ++i) {
        if (is_dirty[i]) dirty_indices.push_back(i);
    }
    report.dirty_objs = (uint32_t)dirty_indices.size();
    report.detect_ms = ms_since(t0);
    t0 = Clock::now();

    if (dirty_indices.size() > 64 && dirty_indices.size() * 4 > std::max<size_t>(1, plan_.included_obj_count)) {
        return do_fallback("too_many_dirty_objects");
    }

    // 3. Parse every dirty object and verify ALL fixed-layout invariants BEFORE touching any output!
    std::vector<ParsedDirtyObj> parsed_dirty(dirty_indices.size());
    std::vector<PatchSpan> vm_spans;
    int64_t total_r_delta = 0;

    for (size_t di = 0; di < dirty_indices.size(); ++di) {
        size_t oi = dirty_indices[di];
        const auto& mo = opts.memory_objects[oi];
        const auto& po = plan_.objs[oi];
        if (!po.included) return do_fallback("unextracted_archive_member_changed");
        if (po.touches_sorttable && opts.enable_sorttable) {
            return do_fallback("sorttable_section_changed");
        }

        auto& pdo = parsed_dirty[di];
        std::string perr;
        if (!parse_dirty_elf(mo, plan_.do_kallsyms, pdo, perr)) {
            return do_link_error(perr);
        }
        if (pdo.has_input_build_id != po.has_input_build_id) {
            return do_fallback("build_id_section_changed");
        }

        // Verify global symbol definitions are 100% identical (names, sections, offsets, bindings, sizes)
        if (pdo.global_defs_count != po.global_defs_count ||
            pdo.global_defs_hash_lo != po.global_defs_hash_lo ||
            pdo.global_defs_hash_hi != po.global_defs_hash_hi) {
            return do_fallback("global_symbols_changed");
        }

        // Verify kallsyms candidates (including local function/symbol offsets!) are 100% identical
        if (plan_.do_kallsyms) {
            if (pdo.ksym_cands_count != po.ksym_cands_count ||
                pdo.ksym_cands_hash_lo != po.ksym_cands_hash_lo ||
                pdo.ksym_cands_hash_hi != po.ksym_cands_hash_hi) {
                return do_fallback("kallsyms_changed");
            }
        }

        // Verify SHF_ALLOC sections match retained geometry (count, sec_idx, name, type, flags, size, align)
        // Also cleanly fall back if DWARF .debug_* sections are present and not stripped!
        const bool collect_debug = !opts.strip_debug && !opts.strip_all && opts.compact_skip_section.empty();
        std::vector<uint32_t> cur_alloc_secs;
        cur_alloc_secs.reserve(po.alloc_secs.size());
        for (uint32_t si = 1; si < pdo.shnum; ++si) {
            const auto& sh = pdo.shdrs[si];
            if (sh.sh_flags & elf64::SHF_ALLOC) {
                cur_alloc_secs.push_back(si);
            } else if (collect_debug &&
                       !(sh.sh_flags & 0x800ULL /*SHF_COMPRESSED*/) &&
                       (sh.sh_type == elf64::SHT_PROGBITS || sh.sh_type == 0x70000001u) &&
                       pdo.shstrtab && (uint64_t)sh.sh_name + 7 <= pdo.shstrtab_sz &&
                       std::memcmp(pdo.shstrtab + sh.sh_name, ".debug_", 7) == 0) {
                return do_fallback("debug_sections_present");
            }
        }
        if (cur_alloc_secs.size() != po.alloc_secs.size()) {
            return do_fallback("section_count_changed");
        }

        std::vector<int32_t> sec_to_rec(pdo.shnum, -1);
        for (size_t k = 0; k < cur_alloc_secs.size(); ++k) {
            uint32_t si = cur_alloc_secs[k];
            const auto& sh = pdo.shdrs[si];
            const auto& pr = po.alloc_secs[k];
            const char* sn = (pdo.shstrtab && sh.sh_name < pdo.shstrtab_sz) ? (pdo.shstrtab + sh.sh_name) : "";
            uint64_t al = sh.sh_addralign ? sh.sh_addralign : 1;
            if (si != pr.sec_idx ||
                pr.name != sn ||
                sh.sh_type != pr.sh_type ||
                sh.sh_flags != pr.sh_flags ||
                sh.sh_size != pr.size ||
                al != pr.align) {
                return do_fallback("section_layout_changed");
            }
            sec_to_rec[si] = (int32_t)k;
        }

        // Prepare fresh patched section buffers for every non-discarded, non-NOBITS PROGBITS section of this dirty obj
        std::vector<std::vector<uint8_t>> sec_bufs(po.alloc_secs.size());
        std::vector<bool> sec_active(po.alloc_secs.size(), false);
        for (size_t k = 0; k < po.alloc_secs.size(); ++k) {
            const auto& pr = po.alloc_secs[k];
            if (pr.discarded || pr.out_sec_idx < 0 || pr.out_is_nobits || pr.out_is_skipped || pr.size == 0) {
                continue;
            }
            if (pr.sh_type == elf64::SHT_NOBITS) continue;
            const auto& sh = pdo.shdrs[pr.sec_idx];
            if (sh.sh_offset + sh.sh_size > mo.size) {
                return do_link_error("Section data out of bounds in " + mo.name);
            }
            if (pr.out_file_off + pr.size > plan_.load_img_end ||
                pr.out_file_off + pr.size > plan_.base_vmlinux.size()) {
                return do_fallback("section_offset_out_of_bounds");
            }
            sec_bufs[k].assign(mo.data + sh.sh_offset, mo.data + sh.sh_offset + sh.sh_size);
            sec_active[k] = true;
        }

        // Apply all relocations of this dirty object cleanly into its fresh scratch buffers
        for (const auto& r : pdo.relas) {
            if (r.target_sec >= sec_to_rec.size()) continue;
            int32_t rec_idx = sec_to_rec[r.target_sec];
            if (rec_idx < 0 || !sec_active[(size_t)rec_idx]) continue;
            const auto& tpr = po.alloc_secs[(size_t)rec_idx];

            uint64_t S = 0;
            if (r.sym_idx < pdo.sym_sh_info) {
                const auto& sym = pdo.syms[r.sym_idx];
                if (sym.st_shndx == SHN_ABS_V) {
                    S = sym.st_value;
                } else if (sym.st_shndx < sec_to_rec.size() && sec_to_rec[sym.st_shndx] >= 0) {
                    const auto& spr = po.alloc_secs[(size_t)sec_to_rec[sym.st_shndx]];
                    if (!spr.discarded && spr.out_sec_idx >= 0) {
                        S = spr.out_vma + sym.st_value;
                    }
                }
            } else if (r.sym_idx < pdo.nsyms) {
                const auto& sym = pdo.syms[r.sym_idx];
                uint32_t soff = sym.st_name;
                if (soff < pdo.strtab_sz && pdo.strtab[soff] != '\0') {
                    std::string sname(pdo.strtab + soff);
                    auto git = plan_.global_sym_vma.find(sname);
                    if (git != plan_.global_sym_vma.end()) {
                        S = git->second;
                    } else if ((sym.st_info >> 4) == elf64::STB_WEAK) {
                        S = 0;
                    } else if (sym.st_shndx != 0 && sym.st_shndx < sec_to_rec.size() && sec_to_rec[sym.st_shndx] >= 0) {
                        S = po.alloc_secs[(size_t)sec_to_rec[sym.st_shndx]].out_vma + sym.st_value;
                    } else {
                        if (plan_.has_lazy_archives) {
                            return do_fallback("new_undef_with_lazy_archives");
                        }
                        return do_link_error("Undefined symbol '" + sname + "' referenced from " + mo.name);
                    }
                }
            }

            if (r.r_offset >= sec_bufs[(size_t)rec_idx].size()) {
                return do_link_error("Relocation offset out of bounds in " + mo.name);
            }
            std::string rerr;
            if (!apply_one_reloc_cpu(
                    sec_bufs[(size_t)rec_idx].data() + r.r_offset,
                    sec_bufs[(size_t)rec_idx].size() - (size_t)r.r_offset,
                    tpr.out_vma + r.r_offset,
                    (uint64_t)((int64_t)S + r.r_addend),
                    r.r_type,
                    rerr)) {
                return do_link_error(rerr + " in " + mo.name);
            }
            report.relocs_applied++;
        }

        // Emit PatchSpans only for sections whose final bytes actually differ from base_vmlinux!
        for (size_t k = 0; k < po.alloc_secs.size(); ++k) {
            if (!sec_active[k]) continue;
            const auto& pr = po.alloc_secs[k];
            if (std::memcmp(plan_.base_vmlinux.data() + pr.out_file_off, sec_bufs[k].data(), sec_bufs[k].size()) == 0) {
                continue;
            }
            report.dirty_sections++;
            report.bytes_patched += sec_bufs[k].size();
            vm_spans.push_back(PatchSpan{pr.out_file_off, std::move(sec_bufs[k])});
        }

        total_r_delta += (int64_t)pdo.relas.size() - (int64_t)po.rela_count;
    }

    // Recompute synthesized .note.gnu.build-id if total_r_hint changed!
    size_t new_total_r_hint = (size_t)((int64_t)plan_.total_r_hint + total_r_delta);
    if (plan_.has_synthesized_build_id && new_total_r_hint != plan_.total_r_hint) {
        std::vector<uint8_t> note = klink_make_build_id_note(plan_.included_obj_count, new_total_r_hint, 0x6126ULL);
        if (plan_.build_id_file_off + note.size() <= plan_.load_img_end) {
            if (std::memcmp(plan_.base_vmlinux.data() + plan_.build_id_file_off, note.data(), note.size()) != 0) {
                report.bytes_patched += note.size();
                vm_spans.push_back(PatchSpan{plan_.build_id_file_off, std::move(note)});
            }
        }
    }

    // Sort vm_spans by file_off for clean deterministic block mapping
    std::sort(vm_spans.begin(), vm_spans.end(), [](const PatchSpan& a, const PatchSpan& b) {
        return a.file_off < b.file_off;
    });

    // 4. Incremental Stored-DEFLATE bzImage Patching (if --emit-bzimage requested)
    const bool want_bz = !bzimage_dst.empty();
    bool can_patch_bz = false;
    std::vector<PatchSpan> bz_spans;
    std::vector<std::pair<size_t, GpuBzBlockCrc>> updated_blk_crcs;

    if (want_bz) {
        if (linux_tree.empty()) {
            return do_link_error("--emit-bzimage requires --linux-tree or -T <tree>/arch/x86/kernel/vmlinux.lds");
        }
        BootTreeStamp bst;
        std::string berr;
        if (!validate_and_stamp_boot_tree(linux_tree, bst, berr)) {
            return do_link_error(berr);
        }
        if (!plan_.has_bzimage ||
            plan_.bz_layout.vmlinux_sz != plan_.total_elf_size ||
            plan_.bz_layout.boot_stamp.canonical_tree != bst.canonical_tree ||
            plan_.bz_layout.boot_stamp.digest_lo != bst.digest_lo ||
            plan_.bz_layout.boot_stamp.digest_hi != bst.digest_hi ||
            (plan_.base_bzimage_fd < 0 && plan_.bz_layout.bz_bytes.size() != plan_.bz_layout.total_bz_sz)) {
            return do_fallback("bzimage_boot_inputs_changed");
        }
        can_patch_bz = true;

        static constexpr size_t kBlockMax = 65535;
        const auto& bzl = plan_.bz_layout;
        const size_t num_blocks = bzl.num_blocks;

        // Collect sorted unique dirty stored-DEFLATE block indices overlapped by vm_spans
        std::vector<size_t> dirty_blocks;
        for (const auto& sp : vm_spans) {
            if (sp.bytes.empty()) continue;
            size_t b0 = (size_t)(sp.file_off / kBlockMax);
            size_t b1 = (size_t)((sp.file_off + sp.bytes.size() - 1) / kBlockMax);
            for (size_t b = b0; b <= b1 && b < num_blocks; ++b) {
                if (dirty_blocks.empty() || dirty_blocks.back() != b) {
                    dirty_blocks.push_back(b);
                }
            }
        }
        std::sort(dirty_blocks.begin(), dirty_blocks.end());
        dirty_blocks.erase(std::unique(dirty_blocks.begin(), dirty_blocks.end()), dirty_blocks.end());

        // Recompute ONLY dirty 65,535-byte stored blocks & their CRCs!
        const auto& tbl = inc_crc_tables();
        std::vector<uint8_t> blk_buf;
        blk_buf.reserve(kBlockMax);

        for (size_t b : dirty_blocks) {
            size_t blk_start = b * kBlockMax;
            size_t blen = (bzl.vmlinux_sz > blk_start) ? std::min(kBlockMax, bzl.vmlinux_sz - blk_start) : 0;
            size_t blk_end = blk_start + blen;
            blk_buf.assign(plan_.base_vmlinux.data() + blk_start, plan_.base_vmlinux.data() + blk_end);

            // Overlay all vm_spans intersecting [blk_start, blk_end) and emit corresponding bz_spans
            for (const auto& sp : vm_spans) {
                uint64_t s0 = sp.file_off;
                uint64_t s1 = sp.file_off + sp.bytes.size();
                if (s1 <= blk_start || s0 >= blk_end) continue;
                uint64_t ov0 = std::max<uint64_t>(s0, blk_start);
                uint64_t ov1 = std::min<uint64_t>(s1, blk_end);
                size_t len = (size_t)(ov1 - ov0);
                size_t rel_blk = (size_t)(ov0 - blk_start);
                size_t rel_sp  = (size_t)(ov0 - s0);
                std::memcpy(blk_buf.data() + rel_blk, sp.bytes.data() + rel_sp, len);

                uint64_t bz_off = bzl.body_start + b * (5 + kBlockMax) + 5 + rel_blk;
                PatchSpan bsp;
                bsp.file_off = bz_off;
                bsp.bytes.assign(sp.bytes.data() + rel_sp, sp.bytes.data() + rel_sp + len);
                bz_spans.push_back(std::move(bsp));
            }

            uint8_t hdr[5];
            hdr[0] = (b + 1 == num_blocks) ? 0x01u : 0x00u;
            put_le16(hdr + 1, (uint16_t)blen);
            put_le16(hdr + 3, (uint16_t)(~(uint16_t)blen));
            uint32_t hdr_crc = crc32_slice8_local(hdr, 5);
            uint32_t pay_crc = (blen > 0) ? crc32_slice8_local(blk_buf.data(), blen) : 0u;
            uint32_t blk_bz_crc = (blen == kBlockMax)
                                      ? (IncCrcTables::gf2_mul(tbl.m_65535, hdr_crc) ^ pay_crc)
                                      : crc32_combine_gf2(hdr_crc, pay_crc, blen);
            updated_blk_crcs.push_back({b, GpuBzBlockCrc{pay_crc, blk_bz_crc}});
        }
        report.crc_blocks_rebuilt = (uint32_t)dirty_blocks.size();

        // Combine all num_blocks CRCs in byte order via precomputed GF(2) matrices (~0.015 ms!)
        if (!dirty_blocks.empty()) {
            uint32_t total_gz_crc = 0;
            bool gz_started = false;
            uint32_t std_bz_crc = bzl.prefix_crc;
            size_t ui = 0;

            for (size_t b = 0; b < num_blocks; ++b) {
                GpuBzBlockCrc bc = bzl.blk_crcs[b];
                if (ui < updated_blk_crcs.size() && updated_blk_crcs[ui].first == b) {
                    bc = updated_blk_crcs[ui].second;
                    ++ui;
                }
                size_t src_off = b * kBlockMax;
                size_t blen = (bzl.vmlinux_sz > src_off) ? std::min(kBlockMax, bzl.vmlinux_sz - src_off) : 0;
                if (blen == kBlockMax) {
                    total_gz_crc = gz_started ? (IncCrcTables::gf2_mul(tbl.m_65535, total_gz_crc) ^ bc.pay_crc) : bc.pay_crc;
                    gz_started = true;
                    std_bz_crc = IncCrcTables::gf2_mul(tbl.m_65540, std_bz_crc) ^ bc.bz_crc;
                } else {
                    if (blen > 0) {
                        total_gz_crc = gz_started ? crc32_combine_gf2(total_gz_crc, bc.pay_crc, blen) : bc.pay_crc;
                        gz_started = true;
                    }
                    std_bz_crc = crc32_combine_gf2(std_bz_crc, bc.bz_crc, blen + 5);
                }
            }

            // 8-byte gzip trailer [CRC32, ISIZE]
            std::vector<uint8_t> gz_tr(8);
            put_le32(gz_tr.data(), total_gz_crc);
            put_le32(gz_tr.data() + 4, (uint32_t)bzl.vmlinux_sz);
            uint32_t tr_crc = crc32_slice8_local(gz_tr.data(), 8);
            std_bz_crc = crc32_combine_gf2(std_bz_crc, tr_crc, 8);
            if (bzl.suffix_len > 0) {
                std_bz_crc = crc32_combine_gf2(std_bz_crc, bzl.suffix_crc, bzl.suffix_len);
            }

            bz_spans.push_back(PatchSpan{bzl.gz_trailer_off, std::move(gz_tr)});
            std::vector<uint8_t> wrap_crc(4);
            put_le32(wrap_crc.data(), ~std_bz_crc);
            bz_spans.push_back(PatchSpan{bzl.crc_end, std::move(wrap_crc)});
        }
    }

    report.patch_ms = ms_since(t0);
    t0 = Clock::now();

    // 5. Two-phase atomic staging & publication (NEVER mutates plan_ before both renames succeed!)
    const bool want_vm = !vmlinux_dst.empty();
    std::string tmp_vm, tmp_bz;
    std::string err_vm, err_bz;
    uint64_t cl_vm = 0, cp_vm = 0, cl_bz = 0, cp_bz = 0;
    bool ok_vm = true, ok_bz = true;

    bool fast_clone_both = !force_no_reflink() &&
                           (!want_vm || plan_.base_vmlinux_fd >= 0) &&
                           (!can_patch_bz || plan_.base_bzimage_fd >= 0);

    if (want_vm && can_patch_bz && !fast_clone_both) {
        std::thread thr([&]() {
            ok_vm = stage_patched_file(
                vmlinux_dst, 0755, plan_.base_vmlinux_fd, plan_.base_vmlinux_dev,
                plan_.base_vmlinux, plan_.total_elf_size, vm_spans,
                tmp_vm, cl_vm, cp_vm, err_vm);
        });
        ok_bz = stage_patched_file(
            bzimage_dst, 0644, plan_.base_bzimage_fd, plan_.base_bzimage_dev,
            plan_.bz_layout.bz_bytes, plan_.bz_layout.total_bz_sz, bz_spans,
            tmp_bz, cl_bz, cp_bz, err_bz);
        thr.join();
    } else {
        if (want_vm) {
            ok_vm = stage_patched_file(
                vmlinux_dst, 0755, plan_.base_vmlinux_fd, plan_.base_vmlinux_dev,
                plan_.base_vmlinux, plan_.total_elf_size, vm_spans,
                tmp_vm, cl_vm, cp_vm, err_vm);
        }
        if (ok_vm && can_patch_bz) {
            ok_bz = stage_patched_file(
                bzimage_dst, 0644, plan_.base_bzimage_fd, plan_.base_bzimage_dev,
                plan_.bz_layout.bz_bytes, plan_.bz_layout.total_bz_sz, bz_spans,
                tmp_bz, cl_bz, cp_bz, err_bz);
        }
    }

    report.bytes_cloned = cl_vm + cl_bz;
    report.bytes_copied = cp_vm + cp_bz;

    if (!ok_vm || !ok_bz) {
        if (!tmp_vm.empty()) ::unlink(tmp_vm.c_str());
        if (!tmp_bz.empty()) ::unlink(tmp_bz.c_str());
        return do_link_error(!ok_vm ? err_vm : err_bz);
    }

    if (want_vm && ::rename(tmp_vm.c_str(), vmlinux_dst.c_str()) != 0) {
        int e = errno;
        ::unlink(tmp_vm.c_str());
        if (!tmp_bz.empty()) ::unlink(tmp_bz.c_str());
        return do_link_error("Failed publishing patched '" + vmlinux_dst + "': " + std::strerror(e));
    }
    if (can_patch_bz && ::rename(tmp_bz.c_str(), bzimage_dst.c_str()) != 0) {
        int e = errno;
        ::unlink(tmp_bz.c_str());
        return do_link_error("Failed publishing patched '" + bzimage_dst + "': " + std::strerror(e));
    }

    // 6. Commit new generation into plan_ ONLY AFTER BOTH PUBLICATIONS SUCCEEDED!
    for (const auto& sp : vm_spans) {
        if (!sp.bytes.empty()) {
            std::memcpy(plan_.base_vmlinux.data() + sp.file_off, sp.bytes.data(), sp.bytes.size());
        }
    }
    if (!vm_spans.empty() && want_vm) {
        dev_t ndev = 0;
        int nfd = capture_cow_fd_from_file(vmlinux_dst, ndev);
        if (plan_.base_vmlinux_fd >= 0) ::close(plan_.base_vmlinux_fd);
        plan_.base_vmlinux_fd = nfd;
        plan_.base_vmlinux_dev = ndev;
    }

    if (can_patch_bz && !bz_spans.empty()) {
        for (const auto& u : updated_blk_crcs) {
            plan_.bz_layout.blk_crcs[u.first] = u.second;
        }
        if (!plan_.bz_layout.bz_bytes.empty()) {
            for (const auto& sp : bz_spans) {
                if (!sp.bytes.empty()) {
                    std::memcpy(plan_.bz_layout.bz_bytes.data() + sp.file_off, sp.bytes.data(), sp.bytes.size());
                }
            }
        }
        dev_t ndev = 0;
        int nfd = capture_cow_fd_from_file(bzimage_dst, ndev);
        if (plan_.base_bzimage_fd >= 0) ::close(plan_.base_bzimage_fd);
        plan_.base_bzimage_fd = nfd;
        plan_.base_bzimage_dev = ndev;
        if (nfd >= 0) {
            plan_.bz_layout.bz_bytes.clear();
            plan_.bz_layout.bz_bytes.shrink_to_fit();
        }
    }

    for (size_t di = 0; di < dirty_indices.size(); ++di) {
        size_t oi = dirty_indices[di];
        plan_.objs[oi].obj_size    = opts.memory_objects[oi].size;
        plan_.objs[oi].obj_hash_lo = cur_lo[oi];
        plan_.objs[oi].obj_hash_hi = cur_hi[oi];
        plan_.objs[oi].rela_count  = parsed_dirty[di].relas.size();
    }
    plan_.total_r_hint = new_total_r_hint;
    plan_.generation++;

    report.publish_ms = ms_since(t0);
    report.total_ms = ms_since(t_all);
    report.outcome = PatchOutcome::Patched;

    stats_.patch_hits++;
    stats_.total_dirty_objs += report.dirty_objs;
    stats_.total_bytes_patched += report.bytes_patched;
    stats_.total_crc_blocks_rebuilt += report.crc_blocks_rebuilt;
    return PatchOutcome::Patched;
}

} // namespace gpucc::klink
