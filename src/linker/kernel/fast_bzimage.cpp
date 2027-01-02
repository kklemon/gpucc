#include "linker/kernel/fast_bzimage.hpp"
#include "linker/kernel/gpu_kernel_link.hpp"
#include "linker/kernel/gpu_klink_pool.hpp"
#include "core/elf_format.hpp"
#include "driver/output_writer.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

namespace gpucc::klink {

namespace {

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static inline void put_le16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void put_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void put_le64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
}

static inline uint16_t get_le16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

// ============================================================
// Slice-by-8 IEEE 802.3 CRC32 + GF(2) Parallel Combine
// ============================================================
struct Crc32Tables {
    uint32_t t[8][256];
    Crc32Tables() {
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
    }
};

static const Crc32Tables& crc32_tables() {
    static const Crc32Tables tbl;
    return tbl;
}

static inline uint32_t crc32_slice8_update(uint32_t crc, const uint8_t* data, size_t len) {
    const auto& tbl = crc32_tables().t;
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
    return crc;
}

static inline uint32_t crc32_slice8(const uint8_t* data, size_t len) {
    return crc32_slice8_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

static inline uint32_t crc32_copy_slice8(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t len) {
    const auto& tbl = crc32_tables().t;
    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w;
        std::memcpy(&w, src + i, 8);
        std::memcpy(dst + i, &w, 8);
        uint32_t lo = (uint32_t)w ^ crc;
        uint32_t hi = (uint32_t)(w >> 32);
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
        uint8_t b = src[i];
        dst[i] = b;
        crc = tbl[0][(crc ^ b) & 0xFFu] ^ (crc >> 8);
        ++i;
    }
    return crc ^ 0xFFFFFFFFu;
}

static uint32_t gf2_matrix_times(const uint32_t* mat, uint32_t vec) {
    uint32_t sum = 0;
    while (vec) {
        if (vec & 1u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}

static void gf2_matrix_square(uint32_t* square, const uint32_t* mat) {
    for (int n = 0; n < 32; ++n) square[n] = gf2_matrix_times(mat, mat[n]);
}

// Precomputed GF(2) CRC32 shift matrices for common block lengths (5 bytes, 65535 bytes, 65540 bytes)
struct Crc32BlockMatrices {
    uint32_t m_65535[32];
    uint32_t m_65540[32];
    static void build_shift(uint32_t out[32], size_t nbytes) {
        uint32_t even[32], odd[32];
        odd[0] = 0xEDB88320u;
        uint32_t row = 1u;
        for (int n = 1; n < 32; ++n) { odd[n] = row; row <<= 1; }
        gf2_matrix_square(even, odd);
        gf2_matrix_square(odd, even);
        // Identity in out
        for (int n = 0; n < 32; ++n) out[n] = 1u << n;
        uint32_t cur[32];
        gf2_matrix_square(cur, odd); // 8 bits = 1 byte
        uint32_t tmp[32];
        size_t rem = nbytes;
        while (rem) {
            if (rem & 1u) {
                for (int n = 0; n < 32; ++n) tmp[n] = gf2_matrix_times(cur, out[n]);
                std::memcpy(out, tmp, sizeof(tmp));
            }
            rem >>= 1;
            if (!rem) break;
            gf2_matrix_square(tmp, cur);
            std::memcpy(cur, tmp, sizeof(tmp));
        }
    }
    Crc32BlockMatrices() {
        build_shift(m_65535, 65535);
        build_shift(m_65540, 65540);
    }
};

static const Crc32BlockMatrices& crc32_block_mats() {
    static const Crc32BlockMatrices m;
    return m;
}

static bool file_exists(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool write_all_file(const std::string& path, const uint8_t* data, size_t len, std::string& err) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { err = "Failed to open output file for writing: " + path; return false; }
    size_t written = 0;
    while (written < len) {
        ssize_t n = ::write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            err = "Write failed on: " + path;
            return false;
        }
        written += (size_t)n;
    }
    ::close(fd);
    return true;
}

// ============================================================
// Build tiny ~800-byte stub piggy.o (exact .rodata..compressed sh_size = gz_size,
// ZERO 40MB payload copy during compressed/vmlinux linking!)
// ============================================================
static std::vector<uint8_t> build_piggy_stub_obj(size_t gz_size, size_t vmlinux_sz) {
    std::string shstrtab;
    shstrtab.push_back('\0');
    auto add_sh = [&](const char* s) {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(s);
        shstrtab.push_back('\0');
        return off;
    };
    uint32_t shn_comp = add_sh(".rodata..compressed");
    uint32_t shn_rodata = add_sh(".rodata");
    uint32_t shn_symtab = add_sh(".symtab");
    uint32_t shn_strtab = add_sh(".strtab");
    uint32_t shn_shstrtab = add_sh(".shstrtab");

    std::string strtab;
    strtab.push_back('\0');
    auto add_st = [&](const char* s) {
        uint32_t off = (uint32_t)strtab.size();
        strtab.append(s);
        strtab.push_back('\0');
        return off;
    };
    uint32_t stn_input_data     = add_st("input_data");
    uint32_t stn_input_data_end = add_st("input_data_end");
    uint32_t stn_z_input_len    = add_st("z_input_len");
    uint32_t stn_z_output_len   = add_st("z_output_len");
    uint32_t stn_input_len      = add_st("input_len");
    uint32_t stn_output_len     = add_st("output_len");

    elf64::Sym syms[7]{};
    auto set_sym = [&](int idx, uint32_t name, uint16_t shndx, uint64_t val, uint64_t sz) {
        syms[idx].st_name = name;
        syms[idx].st_info = (uint8_t)((elf64::STB_GLOBAL << 4) | elf64::STT_NOTYPE);
        syms[idx].st_shndx = shndx;
        syms[idx].st_value = val;
        syms[idx].st_size = sz;
    };
    set_sym(1, stn_input_data,     1, 0, gz_size);
    set_sym(2, stn_input_data_end, 1, gz_size, 0);
    set_sym(3, stn_z_input_len,    0xfff1 /* SHN_ABS */, gz_size, 0);
    set_sym(4, stn_z_output_len,   0xfff1 /* SHN_ABS */, vmlinux_sz, 0);
    set_sym(5, stn_input_len,      2, 0, 4);
    set_sym(6, stn_output_len,     2, 4, 4);

    const size_t off_shdrs = sizeof(elf64::Ehdr);
    const size_t off_rodata = off_shdrs + 6 * sizeof(elf64::Shdr);
    const size_t off_symtab = off_rodata + 8;
    const size_t off_strtab = off_symtab + sizeof(syms);
    const size_t off_shstrtab = off_strtab + strtab.size();
    const size_t total_sz = (off_shstrtab + shstrtab.size() + 15) & ~size_t(15);

    std::vector<uint8_t> buf(total_sz, 0);
    elf64::Ehdr eh{};
    eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2; eh.e_ident[5] = 1; eh.e_ident[6] = 1;
    eh.e_type = elf64::ET_REL;
    eh.e_machine = elf64::EM_X86_64;
    eh.e_version = 1;
    eh.e_shoff = off_shdrs;
    eh.e_ehsize = sizeof(elf64::Ehdr);
    eh.e_shentsize = sizeof(elf64::Shdr);
    eh.e_shnum = 6;
    eh.e_shstrndx = 5;
    std::memcpy(buf.data(), &eh, sizeof(eh));

    elf64::Shdr sh[6]{};
    // [1] .rodata..compressed: PROGBITS with exact gz_size; payload skipped via compact_skip_section!
    sh[1].sh_name = shn_comp;
    sh[1].sh_type = elf64::SHT_PROGBITS;
    sh[1].sh_flags = elf64::SHF_ALLOC;
    sh[1].sh_offset = 0;
    sh[1].sh_size = gz_size;
    sh[1].sh_addralign = 1;
    // [2] .rodata (8 bytes: input_len, output_len)
    sh[2].sh_name = shn_rodata;
    sh[2].sh_type = elf64::SHT_PROGBITS;
    sh[2].sh_flags = elf64::SHF_ALLOC;
    sh[2].sh_offset = off_rodata;
    sh[2].sh_size = 8;
    sh[2].sh_addralign = 4;
    // [3] .symtab
    sh[3].sh_name = shn_symtab;
    sh[3].sh_type = elf64::SHT_SYMTAB;
    sh[3].sh_offset = off_symtab;
    sh[3].sh_size = sizeof(syms);
    sh[3].sh_link = 4;
    sh[3].sh_info = 1;
    sh[3].sh_addralign = 8;
    sh[3].sh_entsize = sizeof(elf64::Sym);
    // [4] .strtab
    sh[4].sh_name = shn_strtab;
    sh[4].sh_type = elf64::SHT_STRTAB;
    sh[4].sh_offset = off_strtab;
    sh[4].sh_size = strtab.size();
    sh[4].sh_addralign = 1;
    // [5] .shstrtab
    sh[5].sh_name = shn_shstrtab;
    sh[5].sh_type = elf64::SHT_STRTAB;
    sh[5].sh_offset = off_shstrtab;
    sh[5].sh_size = shstrtab.size();
    sh[5].sh_addralign = 1;

    std::memcpy(buf.data() + off_shdrs, sh, sizeof(sh));
    put_le32(buf.data() + off_rodata + 0, (uint32_t)gz_size);
    put_le32(buf.data() + off_rodata + 4, (uint32_t)vmlinux_sz);
    std::memcpy(buf.data() + off_symtab, syms, sizeof(syms));
    std::memcpy(buf.data() + off_strtab, strtab.data(), strtab.size());
    std::memcpy(buf.data() + off_shstrtab, shstrtab.data(), shstrtab.size());
    return buf;
}

// Persistent cache for compressed/*.o + setup.bin + compressed/vmlinux link + bzImage output buffer
struct BzImageCache {
    std::string cached_tree;
    std::string comp_lds_text;
    std::vector<std::vector<uint8_t>> comp_obj_bufs;
    std::vector<std::string> comp_obj_names;
    std::vector<uint8_t> setup_bin;
    std::vector<uint8_t> bzimage_buf;

    // Cached compressed/vmlinux link result keyed by (cached_tree, cached_vmlinux_sz)
    size_t cached_comp_vmlinux_sz = SIZE_MAX;
    KernelLinkResult cached_cres;

    bool load_tree(const std::string& tree, std::string& err) {
        if (cached_tree == tree && !setup_bin.empty() && !comp_lds_text.empty()) return true;
        cached_tree.clear();
        cached_comp_vmlinux_sz = SIZE_MAX;
        comp_obj_bufs.clear();
        comp_obj_names.clear();
        setup_bin.clear();

        auto read_file_vec = [&](const std::string& path, std::vector<uint8_t>& out) -> bool {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (!f) { err = "Failed to open: " + path; return false; }
            size_t sz = (size_t)f.tellg();
            out.resize(sz);
            f.seekg(0, std::ios::beg);
            f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)sz);
            return true;
        };

        std::string comp_dir = tree + "/arch/x86/boot/compressed";
        {
            std::vector<uint8_t> lds_b;
            if (!read_file_vec(comp_dir + "/vmlinux.lds", lds_b)) return false;
            comp_lds_text.assign(reinterpret_cast<const char*>(lds_b.data()), lds_b.size());
        }
        static const char* kCompObjs[] = {
            "kernel_info.o", "head_64.o", "misc.o", "string.o",
            "cmdline.o", "error.o", "cpuflags.o", "early_serial_console.o",
            "ident_map_64.o", "idt_64.o", "idt_handlers_64.o", "pgtable_64.o",
            "acpi.o"
        };
        for (const char* fn : kCompObjs) {
            std::string p = comp_dir + "/" + fn;
            if (!file_exists(p)) continue;
            std::vector<uint8_t> b;
            if (!read_file_vec(p, b)) return false;
            comp_obj_bufs.push_back(std::move(b));
            comp_obj_names.push_back(fn);
        }
        if (!read_file_vec(tree + "/arch/x86/boot/setup.bin", setup_bin)) return false;
        cached_tree = tree;
        return true;
    }

    static BzImageCache& instance() {
        static BzImageCache c;
        return c;
    }
};

} // namespace

uint32_t crc32_combine_gf2(uint32_t crc1, uint32_t crc2, size_t len2) {
    if (len2 == 0) return crc1;
    uint32_t even[32], odd[32];
    odd[0] = 0xEDB88320u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) { odd[n] = row; row <<= 1; }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);
    do {
        gf2_matrix_square(even, odd);
        if (len2 & 1u) crc1 = gf2_matrix_times(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_matrix_square(odd, even);
        if (len2 & 1u) crc1 = gf2_matrix_times(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0);
    return crc1 ^ crc2;
}

uint32_t fast_crc32_parallel(const uint8_t* data, size_t len, int num_threads) {
    if (len == 0) return 0;
    int nt = num_threads;
    if (nt <= 0) nt = std::min(32, std::max(1, (int)std::thread::hardware_concurrency()));
    if (nt <= 1 || len < 262144) return crc32_slice8(data, len);

    std::vector<uint32_t> part_crc(nt, 0);
    std::vector<size_t> part_len(nt, 0);
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        size_t s = (len * (size_t)t) / (size_t)nt;
        size_t e = (len * (size_t)(t + 1)) / (size_t)nt;
        part_len[t] = e - s;
        ths.emplace_back([&, t, s, e]() {
            if (e > s) part_crc[t] = crc32_slice8(data + s, e - s);
        });
    }
    for (auto& th : ths) th.join();
    uint32_t crc = part_crc[0];
    for (int t = 1; t < nt; ++t) {
        if (part_len[t] > 0) crc = crc32_combine_gf2(crc, part_crc[t], part_len[t]);
    }
    return crc;
}

bool build_linux_bzimage(
    const uint8_t* vmlinux_elf,
    size_t vmlinux_sz,
    const BzImageVmlinuxInfo& vo,
    const std::string& linux_tree_dir,
    const std::string& out_bzimage_path,
    BzImageTimings* timings_out,
    std::string& err,
    int num_threads)
{
    auto t_all = Clock::now();
    auto t0 = t_all;
    BzImageTimings tm{};

    // 1. Load & cache tiny compressed/*.o (60 KB total) + setup.bin (14 KB)
    auto& cache = BzImageCache::instance();
    if (!cache.load_tree(linux_tree_dir, err)) return false;

    static constexpr size_t kBlockMax = 65535;
    size_t num_blocks = (vmlinux_sz == 0) ? 1 : ((vmlinux_sz + kBlockMax - 1) / kBlockMax);
    size_t gz_size = 10 + vmlinux_sz + num_blocks * 5 + 8;

    // 2. Link compressed/vmlinux in-memory with ZERO-COPY stub piggy.o (cached per (tree, vmlinux_sz)!)
    const KernelLinkResult* cres_ptr = nullptr;
    if (cache.cached_comp_vmlinux_sz == vmlinux_sz && !cache.cached_cres.symbols.empty()) {
        cres_ptr = &cache.cached_cres;
    } else {
        std::vector<uint8_t> piggy_stub = build_piggy_stub_obj(gz_size, vmlinux_sz);
        KernelLinkOptions copts;
        copts.lds_text = cache.comp_lds_text;
        copts.max_page_size = 0x1000;
        copts.is_pie = true;
        copts.build_id_sha1 = false;
        copts.enable_kallsyms = false;
        copts.enable_sorttable = false;
        copts.emit_symtab = false;
        copts.reuse_pinned_out = false; // 28KB vector, preserves caller's pinned vmlinux buffer!
        copts.compact_skip_section = ".rodata..compressed";
        copts.num_threads = num_threads;

        for (size_t i = 0; i < cache.comp_obj_bufs.size(); ++i) {
            copts.memory_objects.push_back({cache.comp_obj_names[i], cache.comp_obj_bufs[i].data(), cache.comp_obj_bufs[i].size(), true, -1, nullptr});
        }
        copts.memory_objects.push_back({"piggy.o", piggy_stub.data(), piggy_stub.size(), true, -1, nullptr});

        KernelLinkResult cres_new;
        if (!gpu_kernel_link(copts, cres_new, err)) {
            err = "Failed to link compressed/vmlinux: " + err;
            return false;
        }
        cache.cached_cres = std::move(cres_new);
        cache.cached_cres.elf_ptr = cache.cached_cres.elf_bytes.data();
        cache.cached_comp_vmlinux_sz = vmlinux_sz;
        cres_ptr = &cache.cached_cres;
    }
    const KernelLinkResult& cres = *cres_ptr;

    auto get_zo = [&](const char* nm, uint64_t def = 0) -> uint64_t {
        auto it = cres.symbols.find(nm);
        return (it != cres.symbols.end()) ? it->second : def;
    };
    uint64_t zo_edata      = get_zo("_edata");
    uint64_t zo_end        = get_zo("_end");
    uint64_t zo_ehead      = get_zo("_ehead");
    uint64_t zo_startup32  = get_zo("startup_32");
    uint64_t zo_input_data = get_zo("input_data");
    uint64_t zo_kinfo      = get_zo("kernel_info");
    uint64_t zo_z_in       = get_zo("z_input_len", gz_size);
    uint64_t zo_z_out      = get_zo("z_output_len", vmlinux_sz);
    if (zo_edata < 4) {
        err = "compressed/vmlinux _edata symbol missing or invalid";
        return false;
    }
    tm.link_compressed_ms = ms_since(t0);
    t0 = Clock::now();

    // 3. Prepare single output bzImage buffer (reused across runs -> zero page-fault overhead!)
    size_t setup_raw_sz = cache.setup_bin.size();
    if (setup_raw_sz < 1024 || setup_raw_sz > 64 * 512) {
        err = "Invalid setup.bin size: " + std::to_string(setup_raw_sz);
        return false;
    }
    size_t setup_sectors = ((setup_raw_sz + 4095) / 4096) * 8;
    if (setup_sectors < 5) setup_sectors = 5;
    size_t setup_padded_sz = setup_sectors * 512;
    size_t total_bz_sz = setup_padded_sz + zo_edata;

    if (cache.bzimage_buf.size() < total_bz_sz) cache.bzimage_buf.resize(total_bz_sz);
    uint8_t* bz = cache.bzimage_buf.data();

    // Copy setup.bin + zero setup padding
    std::memcpy(bz, cache.setup_bin.data(), setup_raw_sz);
    std::memset(bz + setup_raw_sz, 0, setup_padded_sz - setup_raw_sz);
    if (get_le16(bz + 510) != 0xAA55u || std::memcmp(bz + 0x202, "HdrS", 4) != 0) {
        err = "Invalid setup.bin boot signature/HdrS magic";
        return false;
    }

    // Patch header.S fields
    uint64_t zo_extra = (zo_z_out >> 8) + 131072ull;
    uint64_t zo_extract = (zo_z_out > zo_z_in) ? (zo_z_out + zo_extra - zo_z_in) : zo_extra;
    uint64_t ehead_diff = (zo_ehead > zo_startup32) ? (zo_ehead - zo_startup32) : 0;
    uint64_t zo_min_extract = (std::max(ehead_diff, zo_extract) + 4095ull) & ~4095ull;
    uint64_t zo_init_size = (zo_end - zo_startup32) + zo_min_extract;
    uint64_t vo_init_size = (vo.vo_end > vo.vo_text) ? (vo.vo_end - vo.vo_text) : 0;
    uint64_t init_size = std::max(zo_init_size, vo_init_size);

    put_le32(bz + 0x1f4, (uint32_t)(zo_edata / 16));
    put_le32(bz + 0x248, (uint32_t)zo_input_data);
    put_le32(bz + 0x24c, (uint32_t)zo_z_in);
    put_le32(bz + 0x260, (uint32_t)init_size);
    put_le32(bz + 0x268, (uint32_t)zo_kinfo);

    // Zero tiny head + tail region outside .rodata..compressed, then place the 4 tiny sections (.head.text, .text, .rodata, .data)
    uint8_t* boot_base = bz + setup_padded_sz;
    if (zo_input_data > 0) std::memset(boot_base, 0, zo_input_data);
    size_t tail_start = zo_input_data + gz_size;
    if (tail_start < zo_edata) std::memset(boot_base + tail_start, 0, zo_edata - tail_start);

    for (const auto& os : cres.out_sections) {
        if (os.skipped_payload || os.sh_type == elf64::SHT_NOBITS || !(os.sh_flags & elf64::SHF_ALLOC) || os.size == 0) continue;
        if (os.vaddr >= zo_edata) continue;
        size_t copy_sz = (size_t)std::min<uint64_t>(os.size, zo_edata - os.vaddr);
        if (os.file_off + copy_sz <= cres.elf_size) {
            std::memcpy(boot_base + os.vaddr, cres.elf_ptr + os.file_off, copy_sz);
        }
    }

    // Patch kernel_text_size & kernel_total_size in misc.o (.rodata)
    if (vo.vo_end > vo.vo_text) {
        auto it_kt = cres.symbols.find("kernel_text_size");
        if (it_kt != cres.symbols.end() && it_kt->second + 8 <= zo_edata && vo.vo_start_rodata > vo.vo_text) {
            put_le64(boot_base + it_kt->second, vo.vo_start_rodata - vo.vo_text);
        }
        auto it_ktot = cres.symbols.find("kernel_total_size");
        if (it_ktot != cres.symbols.end() && it_ktot->second + 8 <= zo_edata) {
            put_le64(boot_base + it_ktot->second, vo.vo_end - vo.vo_text);
        }
    }

    // 4. FUSED Single-Pass Parallel RFC 1952 Stored-Block Gzip + Dual CRC32 (L1-cache hot!)
    uint8_t* gz = boot_base + zo_input_data;
    static const uint8_t kGzHdr[10] = {0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03};
    std::memcpy(gz, kGzHdr, 10);

    auto& tp = FastThreadPool::instance();
    int nt = (num_threads > 0) ? std::min(num_threads, tp.num_threads()) : std::min(tp.num_threads(), 32);
    nt = std::min<int>(nt, (int)std::max<size_t>(1, num_blocks));

    std::vector<uint32_t> gz_crc_part(nt, 0);
    std::vector<size_t>   gz_len_part(nt, 0);
    std::vector<uint32_t> bz_crc_part(nt, 0);
    std::vector<size_t>   bz_len_part(nt, 0);

    const auto& bmats = crc32_block_mats();
    tp.parallel_for(num_blocks, nt, [&](size_t b0, size_t b1, int t) {
        if (b0 >= b1) return;
        uint32_t gc_acc = 0;
        uint32_t bc_acc = 0;
        bool started = false;
        size_t glen = 0, blen_tot = 0;
        for (size_t b = b0; b < b1; ++b) {
            size_t src_off = b * kBlockMax;
            uint16_t blen = (vmlinux_sz > src_off) ? (uint16_t)std::min(kBlockMax, vmlinux_sz - src_off) : 0;
            uint8_t* dst = gz + 10 + b * (5 + kBlockMax);
            dst[0] = (b + 1 == num_blocks) ? 0x01u : 0x00u;
            put_le16(dst + 1, blen);
            put_le16(dst + 3, (uint16_t)(~blen));
            uint32_t hdr_crc = crc32_slice8(dst, 5);
            uint32_t pay_crc = 0;
            if (blen > 0) {
                const uint8_t* src = vmlinux_elf + src_off;
                // FUSED single-pass L1-hot copy + CRC32 (reused for BOTH gzip CRC32 and bzImage CRC32!)
                pay_crc = crc32_copy_slice8(dst + 5, src, blen);
            }
            if (blen == kBlockMax) {
                uint32_t blk_bc = gf2_matrix_times(bmats.m_65535, hdr_crc) ^ pay_crc;
                if (!started) {
                    gc_acc = pay_crc;
                    bc_acc = blk_bc;
                    started = true;
                } else {
                    gc_acc = gf2_matrix_times(bmats.m_65535, gc_acc) ^ pay_crc;
                    bc_acc = gf2_matrix_times(bmats.m_65540, bc_acc) ^ blk_bc;
                }
            } else {
                uint32_t blk_bc = crc32_combine_gf2(hdr_crc, pay_crc, blen);
                if (!started) {
                    gc_acc = pay_crc;
                    bc_acc = blk_bc;
                    started = true;
                } else {
                    if (blen > 0) gc_acc = crc32_combine_gf2(gc_acc, pay_crc, blen);
                    bc_acc = crc32_combine_gf2(bc_acc, blk_bc, (size_t)blen + 5);
                }
            }
            glen += blen;
            blen_tot += (size_t)blen + 5;
        }
        gz_crc_part[t] = gc_acc;
        gz_len_part[t] = glen;
        bz_crc_part[t] = bc_acc;
        bz_len_part[t] = blen_tot;
    });

    // Combine gzip CRC32 & write 8-byte gzip trailer
    uint32_t total_gz_crc = 0;
    bool gz_started = false;
    for (int t = 0; t < nt; ++t) {
        if (gz_len_part[t] == 0) continue;
        total_gz_crc = gz_started ? crc32_combine_gf2(total_gz_crc, gz_crc_part[t], gz_len_part[t])
                                  : gz_crc_part[t];
        gz_started = true;
    }
    put_le32(gz + gz_size - 8, total_gz_crc);
    put_le32(gz + gz_size - 4, (uint32_t)vmlinux_sz);

    // Combine full bzImage CRC32 = prefix [0..gz+10) + fused body + suffix [gz+gz_size-8..end-4)
    size_t body_start = setup_padded_sz + zo_input_data + 10;
    size_t body_end   = setup_padded_sz + zo_input_data + gz_size - 8;
    size_t crc_end    = total_bz_sz - 4;

    uint32_t std_bz_crc = crc32_slice8(bz, body_start);
    for (int t = 0; t < nt; ++t) {
        if (bz_len_part[t] > 0) {
            std_bz_crc = crc32_combine_gf2(std_bz_crc, bz_crc_part[t], bz_len_part[t]);
        }
    }
    if (crc_end > body_end) {
        uint32_t tail_crc = crc32_slice8(bz + body_end, crc_end - body_end);
        std_bz_crc = crc32_combine_gf2(std_bz_crc, tail_crc, crc_end - body_end);
    }
    put_le32(bz + crc_end, ~std_bz_crc);

    tm.gzip_ms = ms_since(t0);
    t0 = Clock::now();

    if (!out_bzimage_path.empty()) {
        if (!write_all_file(out_bzimage_path, bz, total_bz_sz, err)) return false;
    }

    tm.patch_crc_write_ms = ms_since(t0);
    tm.total_ms = ms_since(t_all);
    if (timings_out) *timings_out = tm;
    return true;
}

bool build_linux_bzimage_from_vram(
    const uint8_t* d_vmlinux,
    size_t vmlinux_sz,
    const BzImageVmlinuxInfo& vo,
    const std::string& linux_tree_dir,
    const std::string& out_bzimage_path,
    bool vmlinux_d2h_async_pending,
    std::function<void()> on_vmlinux_d2h_ready,
    BzImageTimings* timings_out,
    std::string& err,
    int num_threads,
    const std::string& out_vmlinux_writev_path,
    bool* gpu_fallback_recommended)
{
    auto t_all = Clock::now();
    auto t0 = t_all;
    BzImageTimings tm{};
    if (gpu_fallback_recommended) *gpu_fallback_recommended = false;

    if (!out_vmlinux_writev_path.empty() && std::getenv("GPUCC_TEST_FORCE_BZ_CPU_FALLBACK") != nullptr) {
        if (gpu_fallback_recommended) *gpu_fallback_recommended = true;
        err = "GPU bzImage CPU fallback forced via GPUCC_TEST_FORCE_BZ_CPU_FALLBACK";
        return false;
    }

    auto& cache = BzImageCache::instance();
    if (!cache.load_tree(linux_tree_dir, err)) return false;

    static constexpr size_t kBlockMax = 65535;
    size_t num_blocks = (vmlinux_sz == 0) ? 1 : ((vmlinux_sz + kBlockMax - 1) / kBlockMax);
    size_t body_len   = vmlinux_sz + num_blocks * 5;
    size_t gz_size    = 10 + body_len + 8;

    // 1. Link or fetch cached compressed/vmlinux (uses d_comp_out_img so d_vmlinux in d_out_img is untouched!)
    const KernelLinkResult* cres_ptr = nullptr;
    if (cache.cached_comp_vmlinux_sz == vmlinux_sz && !cache.cached_cres.symbols.empty()) {
        cres_ptr = &cache.cached_cres;
    } else {
        std::vector<uint8_t> piggy_stub = build_piggy_stub_obj(gz_size, vmlinux_sz);
        KernelLinkOptions copts;
        copts.lds_text = cache.comp_lds_text;
        copts.max_page_size = 0x1000;
        copts.is_pie = true;
        copts.build_id_sha1 = false;
        copts.enable_kallsyms = false;
        copts.enable_sorttable = false;
        copts.emit_symtab = false;
        copts.reuse_pinned_out = false;
        copts.compact_skip_section = ".rodata..compressed";
        copts.num_threads = num_threads;

        for (size_t i = 0; i < cache.comp_obj_bufs.size(); ++i) {
            copts.memory_objects.push_back({cache.comp_obj_names[i], cache.comp_obj_bufs[i].data(), cache.comp_obj_bufs[i].size(), true, -1, nullptr});
        }
        copts.memory_objects.push_back({"piggy.o", piggy_stub.data(), piggy_stub.size(), true, -1, nullptr});

        KernelLinkResult cres_new;
        if (!gpu_kernel_link(copts, cres_new, err)) {
            err = "Failed to link compressed/vmlinux: " + err;
            return false;
        }
        cache.cached_cres = std::move(cres_new);
        cache.cached_cres.elf_ptr = cache.cached_cres.elf_bytes.data();
        cache.cached_comp_vmlinux_sz = vmlinux_sz;
        cres_ptr = &cache.cached_cres;
    }
    const KernelLinkResult& cres = *cres_ptr;

    auto get_zo = [&](const char* nm, uint64_t def = 0) -> uint64_t {
        auto it = cres.symbols.find(nm);
        return (it != cres.symbols.end()) ? it->second : def;
    };
    uint64_t zo_edata      = get_zo("_edata");
    uint64_t zo_end        = get_zo("_end");
    uint64_t zo_ehead      = get_zo("_ehead");
    uint64_t zo_startup32  = get_zo("startup_32");
    uint64_t zo_input_data = get_zo("input_data");
    uint64_t zo_kinfo      = get_zo("kernel_info");
    uint64_t zo_z_in       = get_zo("z_input_len", gz_size);
    uint64_t zo_z_out      = get_zo("z_output_len", vmlinux_sz);
    if (zo_edata < 4) {
        err = "compressed/vmlinux _edata symbol missing or invalid";
        return false;
    }
    tm.link_compressed_ms = ms_since(t0);
    t0 = Clock::now();

    size_t setup_raw_sz = cache.setup_bin.size();
    if (setup_raw_sz < 1024 || setup_raw_sz > 64 * 512) {
        err = "Invalid setup.bin size: " + std::to_string(setup_raw_sz);
        return false;
    }
    size_t setup_sectors = ((setup_raw_sz + 4095) / 4096) * 8;
    if (setup_sectors < 5) setup_sectors = 5;
    size_t setup_padded_sz = setup_sectors * 512;
    size_t total_bz_sz = setup_padded_sz + zo_edata;
    size_t body_start  = setup_padded_sz + zo_input_data + 10;
    size_t body_end    = body_start + body_len;
    size_t crc_end     = total_bz_sz - 4;
    if (body_start > body_end || body_end > total_bz_sz || body_end + 8 > total_bz_sz) {
        err = "stored-DEFLATE body bounds exceed bzImage buffer";
        return false;
    }

    auto& pool = KernelLinkPool::instance();
    pool.ensure_streams();

    uint8_t*       d_bz_body = pool.d_bz_body.ensure<uint8_t>(body_len ? body_len : 64, pool.stream_bzimage);
    GpuBzBlockCrc* d_bz_crcs = pool.d_bz_crcs.ensure<GpuBzBlockCrc>(num_blocks, pool.stream_bzimage);
    uint8_t*       h_bz      = pool.h_bz_img.ensure<uint8_t>(total_bz_sz, cudaHostAllocDefault);
    GpuBzBlockCrc* h_crcs    = pool.h_bz_crcs.ensure<GpuBzBlockCrc>(num_blocks, cudaHostAllocDefault);
    if (!d_bz_body || !d_bz_crcs || !h_bz || !h_crcs) {
        if (gpu_fallback_recommended) *gpu_fallback_recommended = true;
        err = "Failed to allocate GPU/pinned buffers for bzImage";
        return false;
    }

    // 2. Launch GPU Stored-Gzip + Parallel Warp-Shuffle CRC32 + 4-chunk D2H
    // Align chunk boundaries to stored-block stride (65,540 B) when num_blocks >= kChunks so
    // no stored-DEFLATE block straddles a chunk boundary.
    constexpr int kChunks = KernelLinkPool::kBzD2hChunks;
    size_t blk_off[kChunks + 1];
    size_t chunk_off[kChunks + 1];
    blk_off[0] = 0;
    chunk_off[0] = 0;
    if (num_blocks >= static_cast<size_t>(kChunks)) {
        for (int c = 1; c < kChunks; ++c) {
            blk_off[c] = (num_blocks * static_cast<size_t>(c)) / static_cast<size_t>(kChunks);
            chunk_off[c] = blk_off[c] * (kBlockMax + 5u);
        }
        blk_off[kChunks] = num_blocks;
        chunk_off[kChunks] = body_len;
    } else {
        for (int c = 1; c <= kChunks; ++c) {
            blk_off[c] = (c == kChunks) ? num_blocks : 0u;
            chunk_off[c] = (body_len * static_cast<size_t>(c)) / static_cast<size_t>(kChunks);
        }
    }

    const size_t crc_d2h_bytes = num_blocks * sizeof(GpuBzBlockCrc);
    // In single-D2H writev mode, stream_vmlinux is idle (no redundant vmlinux D2H!).
    // Pipeline chunk 0 GPU compute + chunk 0 D2H on stream_bzimage while chunks 1..3 compute
    // concurrently on stream_vmlinux so chunk 0 arrives in host RAM in ~1/4 the compute latency!
    const bool pipelined_writev = (!out_vmlinux_writev_path.empty() && !vmlinux_d2h_async_pending &&
                                   num_blocks >= static_cast<size_t>(kChunks));
    if (pipelined_writev) {
        cudaStreamWaitEvent(pool.stream_bzimage, pool.ev_vmlinux_ready, 0);

        // Give chunk 0 100% of all SMs so it finishes in ~1/4 the compute time, then immediately
        // start chunk 0 D2H on stream_bzimage while chunks 1..3 compute on stream_vmlinux!
        if (!gpu_launch_bzimage_gzip_crc32_range(
                d_vmlinux, vmlinux_sz, d_bz_body, d_bz_crcs,
                static_cast<uint32_t>(blk_off[0]),
                static_cast<uint32_t>(blk_off[1] - blk_off[0]),
                pool.stream_bzimage, err)) {
            if (gpu_fallback_recommended) *gpu_fallback_recommended = true;
            return false;
        }
        cudaEventRecord(pool.ev_bz_comp[0], pool.stream_bzimage);
        size_t len_0 = chunk_off[1] - chunk_off[0];
        if (len_0 > 0) {
            cudaMemcpyAsync(h_bz + body_start + chunk_off[0], d_bz_body + chunk_off[0],
                            len_0, cudaMemcpyDeviceToHost, pool.stream_bzimage);
        }
        cudaEventRecord(pool.ev_bz_chunk[0], pool.stream_bzimage);

        // Chunks 1..3 compute on stream_vmlinux right after chunk 0 compute completes
        // (100% overlapped with chunk 0..2 D2H on stream_bzimage!)
        cudaStreamWaitEvent(pool.stream_vmlinux, pool.ev_bz_comp[0], 0);
        for (int c = 1; c < kChunks; ++c) {
            if (!gpu_launch_bzimage_gzip_crc32_range(
                    d_vmlinux, vmlinux_sz, d_bz_body, d_bz_crcs,
                    static_cast<uint32_t>(blk_off[c]),
                    static_cast<uint32_t>(blk_off[c + 1] - blk_off[c]),
                    pool.stream_vmlinux, err)) {
                cudaStreamSynchronize(pool.stream_bzimage);
                cudaStreamSynchronize(pool.stream_vmlinux);
                if (gpu_fallback_recommended) *gpu_fallback_recommended = true;
                return false;
            }
            cudaEventRecord(pool.ev_bz_comp[c], pool.stream_vmlinux);

            cudaStreamWaitEvent(pool.stream_bzimage, pool.ev_bz_comp[c], 0);
            size_t len_c = chunk_off[c + 1] - chunk_off[c];
            if (len_c > 0) {
                cudaMemcpyAsync(h_bz + body_start + chunk_off[c], d_bz_body + chunk_off[c],
                                len_c, cudaMemcpyDeviceToHost, pool.stream_bzimage);
            }
            cudaEventRecord(pool.ev_bz_chunk[c], pool.stream_bzimage);
        }

        // Chunk 0 already completed before chunks 1..3 started, so d_bz_crcs[0..num_blocks) is complete
        cudaMemcpyAsync(h_crcs, d_bz_crcs, crc_d2h_bytes, cudaMemcpyDeviceToHost, pool.stream_vmlinux);
        cudaEventRecord(pool.ev_bz_crcs, pool.stream_vmlinux);
    } else {
        cudaStreamWaitEvent(pool.stream_bzimage, pool.ev_vmlinux_ready, 0);
        if (!gpu_launch_bzimage_gzip_crc32(d_vmlinux, vmlinux_sz, d_bz_body, d_bz_crcs, pool.stream_bzimage, err)) {
            if (gpu_fallback_recommended) *gpu_fallback_recommended = true;
            return false;
        }
        cudaMemcpyAsync(h_crcs, d_bz_crcs, crc_d2h_bytes, cudaMemcpyDeviceToHost, pool.stream_bzimage);
        cudaEventRecord(pool.ev_bz_crcs, pool.stream_bzimage);
        for (int c = 0; c < kChunks; ++c) {
            size_t len_c = chunk_off[c + 1] - chunk_off[c];
            if (len_c > 0) {
                cudaMemcpyAsync(h_bz + body_start + chunk_off[c], d_bz_body + chunk_off[c],
                                len_c, cudaMemcpyDeviceToHost, pool.stream_bzimage);
            }
            cudaEventRecord(pool.ev_bz_chunk[c], pool.stream_bzimage);
        }
    }
    tm.bz_d2h_bytes = static_cast<uint64_t>(body_len) + static_cast<uint64_t>(crc_d2h_bytes);

    // RAII guard guarantees worker thread join, fd cleanup, and stream drain on ALL paths
    // before KernelLinkPool::h_bz_img / h_bz_crcs can ever be recycled!
    int bz_fd = -1;
    int vml_fd = -1;
    std::thread vml_write_thr;
    struct PinnedIoGuard {
        std::thread* thr = nullptr;
        int* bz_fd = nullptr;
        int* vml_fd = nullptr;
        cudaStream_t stream = nullptr;
        cudaStream_t aux_stream = nullptr;
        bool stream_synced = false;
        bool aux_synced = false;
        ~PinnedIoGuard() {
            if (thr && thr->joinable()) thr->join();
            if (vml_fd && *vml_fd >= 0) { ::close(*vml_fd); *vml_fd = -1; }
            if (bz_fd && *bz_fd >= 0) { ::close(*bz_fd); *bz_fd = -1; }
            if (stream && !stream_synced) cudaStreamSynchronize(stream);
            if (aux_stream && !aux_synced) cudaStreamSynchronize(aux_stream);
        }
    } io_guard{&vml_write_thr, &bz_fd, &vml_fd, pool.stream_bzimage,
               pipelined_writev ? pool.stream_vmlinux : nullptr, false, !pipelined_writev};

    // 3. Concurrently on CPU: fill tiny prefix [0..body_start) (~16 KB) and suffix [body_end..total_bz_sz) (~20 KB)!
    std::memcpy(h_bz, cache.setup_bin.data(), setup_raw_sz);
    std::memset(h_bz + setup_raw_sz, 0, setup_padded_sz - setup_raw_sz);
    if (get_le16(h_bz + 510) != 0xAA55u || std::memcmp(h_bz + 0x202, "HdrS", 4) != 0) {
        err = "Invalid setup.bin boot signature/HdrS magic";
        return false;
    }

    uint64_t zo_extra = (zo_z_out >> 8) + 131072ull;
    uint64_t zo_extract = (zo_z_out > zo_z_in) ? (zo_z_out + zo_extra - zo_z_in) : zo_extra;
    uint64_t ehead_diff = (zo_ehead > zo_startup32) ? (zo_ehead - zo_startup32) : 0;
    uint64_t zo_min_extract = (std::max(ehead_diff, zo_extract) + 4095ull) & ~4095ull;
    uint64_t zo_init_size = (zo_end - zo_startup32) + zo_min_extract;
    uint64_t vo_init_size = (vo.vo_end > vo.vo_text) ? (vo.vo_end - vo.vo_text) : 0;
    uint64_t init_size = std::max(zo_init_size, vo_init_size);

    put_le32(h_bz + 0x1f4, (uint32_t)(zo_edata / 16));
    put_le32(h_bz + 0x248, (uint32_t)zo_input_data);
    put_le32(h_bz + 0x24c, (uint32_t)zo_z_in);
    put_le32(h_bz + 0x260, (uint32_t)init_size);
    put_le32(h_bz + 0x268, (uint32_t)zo_kinfo);

    uint8_t* boot_base = h_bz + setup_padded_sz;
    if (zo_input_data > 0) std::memset(boot_base, 0, zo_input_data);
    size_t tail_start = zo_input_data + gz_size;
    if (tail_start < zo_edata) std::memset(boot_base + tail_start, 0, zo_edata - tail_start);

    for (const auto& os : cres.out_sections) {
        if (os.skipped_payload || os.sh_type == elf64::SHT_NOBITS || !(os.sh_flags & elf64::SHF_ALLOC) || os.size == 0) continue;
        if (os.vaddr >= zo_edata) continue;
        size_t copy_sz = (size_t)std::min<uint64_t>(os.size, zo_edata - os.vaddr);
        if (os.file_off + copy_sz <= cres.elf_size) {
            std::memcpy(boot_base + os.vaddr, cres.elf_ptr + os.file_off, copy_sz);
        }
    }

    if (vo.vo_end > vo.vo_text) {
        auto it_kt = cres.symbols.find("kernel_text_size");
        if (it_kt != cres.symbols.end() && it_kt->second + 8 <= zo_edata && vo.vo_start_rodata > vo.vo_text) {
            put_le64(boot_base + it_kt->second, vo.vo_start_rodata - vo.vo_text);
        }
        auto it_ktot = cres.symbols.find("kernel_total_size");
        if (it_ktot != cres.symbols.end() && it_ktot->second + 8 <= zo_edata) {
            put_le64(boot_base + it_ktot->second, vo.vo_end - vo.vo_text);
        }
    }

    uint8_t* gz = boot_base + zo_input_data;
    static const uint8_t kGzHdr[10] = {0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03};
    std::memcpy(gz, kGzHdr, 10);

    // Compute prefix CRC (~16 KB -> 5 us) while GPU & DMA run!
    uint32_t std_bz_crc = crc32_slice8(h_bz, body_start);

    // Pre-open output file descriptors while GPU kernel & chunk 0 DMA are in flight!
    if (!out_bzimage_path.empty()) {
        bz_fd = ::open(out_bzimage_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (bz_fd < 0) {
            err = "Failed to open output file for writing: " + out_bzimage_path + ": " + std::strerror(errno);
            return false;
        }
    }
    if (!out_vmlinux_writev_path.empty()) {
        vml_fd = ::open(out_vmlinux_writev_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0755);
        if (vml_fd < 0) {
            err = "cannot open output file '" + out_vmlinux_writev_path + "': " + std::strerror(errno);
            return false;
        }
    }

    // Baseline dual-D2H path: wait for vmlinux async D2H to finish, then trigger vmlinux disk write thread.
    // (In single-D2H writev mode, vmlinux_d2h_async_pending is false and on_vmlinux_d2h_ready is empty!)
    if (vmlinux_d2h_async_pending) {
        cudaEventSynchronize(pool.ev_vmlinux_d2h);
        if (on_vmlinux_d2h_ready) on_vmlinux_d2h_ready();
    } else if (on_vmlinux_d2h_ready) {
        on_vmlinux_d2h_ready();
    }

    // 4. Helper to synchronize GPU block CRCs (~6 KB), combine via GF(2) matrices in ~0.015 ms,
    // and patch the 8-byte gzip trailer + 4-byte wrapper CRC at the tail of h_bz.
    // In pipelined_writev mode, this is deferred until right before writing chunk kChunks-1 so
    // chunks 0..2 can start streaming to disk immediately without waiting for chunk 3 GPU compute!
    auto patch_crc_trailer = [&]() {
        cudaEventSynchronize(pool.ev_bz_crcs);
        if (pipelined_writev) io_guard.aux_synced = true;
        const auto& bmats = crc32_block_mats();
        uint32_t total_gz_crc = 0;
        bool gz_started = false;
        for (size_t b = 0; b < num_blocks; ++b) {
            size_t src_off = b * kBlockMax;
            size_t blen = (vmlinux_sz > src_off) ? std::min(kBlockMax, vmlinux_sz - src_off) : 0;
            uint32_t pc = h_crcs[b].pay_crc;
            uint32_t bc = h_crcs[b].bz_crc;
            if (blen == kBlockMax) {
                total_gz_crc = gz_started ? (gf2_matrix_times(bmats.m_65535, total_gz_crc) ^ pc) : pc;
                gz_started = true;
                std_bz_crc = gf2_matrix_times(bmats.m_65540, std_bz_crc) ^ bc;
            } else {
                if (blen > 0) {
                    total_gz_crc = gz_started ? crc32_combine_gf2(total_gz_crc, pc, blen) : pc;
                    gz_started = true;
                }
                std_bz_crc = crc32_combine_gf2(std_bz_crc, bc, blen + 5);
            }
        }

        put_le32(gz + gz_size - 8, total_gz_crc);
        put_le32(gz + gz_size - 4, (uint32_t)vmlinux_sz);
        if (crc_end > body_end) {
            uint32_t tail_crc = crc32_slice8(h_bz + body_end, crc_end - body_end);
            std_bz_crc = crc32_combine_gf2(std_bz_crc, tail_crc, crc_end - body_end);
        }
        put_le32(h_bz + crc_end, ~std_bz_crc);
    };

    if (!pipelined_writev) {
        patch_crc_trailer();
    }

    // Lock-free per-chunk event sync shared between bzImage writer and concurrent writev vmlinux writer
    std::atomic<bool> chunk_synced[kChunks];
    for (int c = 0; c < kChunks; ++c) chunk_synced[c].store(false, std::memory_order_relaxed);
    auto wait_chunk = [&](int c) {
        if (!chunk_synced[c].load(std::memory_order_acquire)) {
            cudaEventSynchronize(pool.ev_bz_chunk[c]);
            chunk_synced[c].store(true, std::memory_order_release);
        }
    };

    // 5a. If single-D2H writev path is active, launch concurrent vmlinux scatter-gather writer thread!
    bool vml_ok = true;
    std::string vml_err;
    double vml_write_ms = 0.0;
    if (vml_fd >= 0) {
        const bool wait_all = (std::getenv("GPUCC_WRITEV_WAIT_ALL") != nullptr);
        tm.used_writev = true;
        tm.writev_chunked = !wait_all;
        const int vfd = vml_fd;
        vml_fd = -1; // Ownership transferred to vml_write_thr (always closed before join!)

        vml_write_thr = std::thread([&, vfd, wait_all]() {
            bool ok = true;
            std::string local_err;
            Clock::time_point tv0 = Clock::now();
            if (wait_all) {
                wait_chunk(kChunks - 1);
                tv0 = Clock::now();
                std::vector<struct iovec> iovs;
                if (!build_stored_deflate_iovecs(h_bz + body_start, body_len, vmlinux_sz, iovs, local_err, true)) {
                    ok = false;
                } else if (!iovs.empty() && !gpucc::writev_all_fd(vfd, iovs.data(), iovs.size(), local_err)) {
                    ok = false;
                }
            } else {
                size_t total_written = 0;
                std::vector<struct iovec> chunk_iovs;
                chunk_iovs.reserve((num_blocks / static_cast<size_t>(kChunks)) + 4u);
                bool started = false;
                for (int c = 0; c < kChunks && ok; ++c) {
                    wait_chunk(c);
                    if (!started) {
                        tv0 = Clock::now();
                        started = true;
                    }
                    size_t c_bytes = 0;
                    if (!build_stored_deflate_chunk_iovecs(
                            h_bz + body_start, body_len, vmlinux_sz,
                            chunk_off[c], chunk_off[c + 1], chunk_iovs, c_bytes, local_err, true)) {
                        ok = false;
                        break;
                    }
                    if (!chunk_iovs.empty() && !gpucc::writev_all_fd(vfd, chunk_iovs.data(), chunk_iovs.size(), local_err)) {
                        ok = false;
                        break;
                    }
                    total_written += c_bytes;
                }
                if (ok && total_written != vmlinux_sz) {
                    ok = false;
                    local_err = "stored-DEFLATE writev byte count mismatch: got " +
                                std::to_string(total_written) + ", expected " + std::to_string(vmlinux_sz);
                }
            }
            if (::close(vfd) != 0) {
                if (ok) {
                    ok = false;
                    local_err = "close failed for '" + out_vmlinux_writev_path + "': " + std::strerror(errno);
                }
            }
            vml_write_ms = ms_since(tv0);
            vml_ok = ok;
            vml_err = std::move(local_err);
        });
    }

    // 5b. Pipelined chunked D2H -> write(): write each 25% bzImage slice as soon as its DMA event completes!
    bool bz_write_ok = true;
    std::string bz_write_err;
    if (bz_fd >= 0) {
        auto write_slice = [&](const uint8_t* p, size_t len) -> bool {
            size_t done = 0;
            while (done < len) {
                ssize_t n = ::write(bz_fd, p + done, len - done);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    bz_write_err = "Write failed on '" + out_bzimage_path + "': " + std::strerror(errno);
                    return false;
                }
                if (n == 0) {
                    bz_write_err = "Write made zero progress on '" + out_bzimage_path + "'";
                    return false;
                }
                done += (size_t)n;
            }
            return true;
        };

        wait_chunk(0);
        tm.gzip_ms = ms_since(t0);
        t0 = Clock::now();

        bz_write_ok = write_slice(h_bz, body_start + chunk_off[1]);
        for (int c = 1; c < kChunks && bz_write_ok; ++c) {
            if (pipelined_writev && c + 1 == kChunks) {
                patch_crc_trailer();
            }
            wait_chunk(c);
            size_t s_off = body_start + chunk_off[c];
            size_t e_off = (c + 1 == kChunks) ? total_bz_sz : (body_start + chunk_off[c + 1]);
            bz_write_ok = write_slice(h_bz + s_off, e_off - s_off);
        }
        int fd_to_close = bz_fd;
        bz_fd = -1;
        if (::close(fd_to_close) != 0) {
            if (bz_write_ok) {
                bz_write_ok = false;
                bz_write_err = "Close failed on '" + out_bzimage_path + "': " + std::strerror(errno);
            }
        }
    } else {
        wait_chunk(kChunks - 1);
        tm.gzip_ms = ms_since(t0);
        t0 = Clock::now();
    }

    // Join concurrent vmlinux writev thread BEFORE returning or recycling KernelLinkPool::h_bz_img!
    if (vml_write_thr.joinable()) {
        vml_write_thr.join();
    }
    // Ensure all stream_bzimage DMA transfers are completely drained before returning
    if (chunk_synced[kChunks - 1].load(std::memory_order_acquire)) {
        io_guard.stream_synced = true;
    } else {
        cudaStreamSynchronize(pool.stream_bzimage);
        io_guard.stream_synced = true;
    }

    tm.vmlinux_write_ms = vml_write_ms;
    tm.patch_crc_write_ms = ms_since(t0);
    tm.total_ms = ms_since(t_all);

    if (!bz_write_ok) {
        err = bz_write_err;
        return false;
    }
    if (!vml_ok) {
        err = vml_err;
        return false;
    }

    if (std::getenv("GPUCC_TRACE")) {
        const char* mode_str = !tm.used_writev ? "dual-d2h"
                             : (tm.writev_chunked ? "writev-chunked" : "writev-waitall");
        std::fprintf(stderr,
                     "[TRACE-BZ-GPU] link_c=%.2fms gpu+crc+d2h=%.2fms write=%.2fms vml_writev=%.2fms total=%.2fms "
                     "(bz_sz=%.2fMB vml_sz=%.2fMB bz_d2h=%lluB mode=%s)\n",
                     tm.link_compressed_ms, tm.gzip_ms, tm.patch_crc_write_ms, tm.vmlinux_write_ms, tm.total_ms,
                     (double)total_bz_sz / (1024.0 * 1024.0), (double)vmlinux_sz / (1024.0 * 1024.0),
                     (unsigned long long)tm.bz_d2h_bytes, mode_str);
        std::fflush(stderr);
    }
    if (timings_out) *timings_out = tm;
    return true;
}

} // namespace gpucc::klink
