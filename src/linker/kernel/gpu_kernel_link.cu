#include "linker/kernel/gpu_kernel_link.hpp"
#include "linker/kernel/fast_bzimage.hpp"
#include "linker/kernel/incremental_kernel_link.hpp"
#include "linker/kernel/gpu_klink_pool.hpp"
#include "linker/kernel/lds_parser.hpp"
#include "linker/kernel/gpu_kallsyms.hpp"
#include "linker/kernel/gpu_sorttable.hpp"
#include "core/elf_format.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace gpucc::klink {

namespace {

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    if (a <= 1) return v;
    return (v + a - 1) & ~(a - 1);
}

// ============================================================
// Fast Open-Addressing String-View Hash Map (Zero Per-Node Heap Alloc)
// ============================================================
static inline uint64_t fnv1a_sv(std::string_view sv) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(sv.data());
    size_t n = sv.size();
    while (n >= 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        h ^= w;
        h *= 1099511628211ULL;
        p += 8; n -= 8;
    }
    while (n--) {
        h ^= *p++;
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    return h ? h : 1ULL;
}

class FlatSymMap {
public:
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;

    void init(size_t expected) {
        size_t cap = 64;
        while (cap < expected * 2) cap <<= 1;
        slots_.assign(cap, Slot{});
        mask_ = cap - 1;
        size_ = 0;
    }

    uint32_t find(std::string_view k) const {
        if (slots_.empty()) return kEmpty;
        uint64_t h = fnv1a_sv(k);
        size_t idx = (size_t)h & mask_;
        while (true) {
            const Slot& s = slots_[idx];
            if (s.val == kEmpty) return kEmpty;
            if (s.hash == h && s.key == k) return s.val;
            idx = (idx + 1) & mask_;
        }
    }

    // Returns pointer to value slot; if inserted new, *slot == kEmpty
    uint32_t* insert_or_get(std::string_view k) {
        if ((size_ + 1) * 2 >= slots_.size()) rehash(slots_.empty() ? 1024 : slots_.size() * 2);
        uint64_t h = fnv1a_sv(k);
        size_t idx = (size_t)h & mask_;
        while (true) {
            Slot& s = slots_[idx];
            if (s.val == kEmpty) {
                s.hash = h;
                s.key = k;
                ++size_;
                return &s.val;
            }
            if (s.hash == h && s.key == k) return &s.val;
            idx = (idx + 1) & mask_;
        }
    }

private:
    struct Slot {
        uint64_t hash = 0;
        std::string_view key;
        uint32_t val = kEmpty;
    };
    std::vector<Slot> slots_;
    size_t mask_ = 0;
    size_t size_ = 0;

    void rehash(size_t new_cap) {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(new_cap, Slot{});
        mask_ = new_cap - 1;
        for (const auto& s : old) {
            if (s.val == kEmpty) continue;
            size_t idx = (size_t)s.hash & mask_;
            while (slots_[idx].val != kEmpty) idx = (idx + 1) & mask_;
            slots_[idx] = s;
        }
    }
};

// ============================================================
// ELF64 Program Header & Relocation Constants
// ============================================================
#pragma pack(push, 1)
struct Elf64Phdr {
    uint32_t p_type;
    uint32_t p_flags;
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_paddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint64_t p_align;
};
#pragma pack(pop)

static constexpr uint32_t SHT_NOTE_VAL = 7;
static constexpr uint16_t SHN_ABS_VAL = 0xfff1;
static constexpr uint16_t SHN_COMMON_VAL = 0xfff2;
static constexpr uint8_t  STT_FILE_VAL = 4;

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

// ============================================================
// RAII Mmap File Helper
// ============================================================
struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
    bool is_mmap = false;

    MappedFile() = default;
    ~MappedFile() {
        if (is_mmap && data && size > 0) munmap(const_cast<uint8_t*>(data), size);
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept : data(o.data), size(o.size), is_mmap(o.is_mmap) {
        o.data = nullptr; o.size = 0; o.is_mmap = false;
    }

    bool open_ro(const std::string& path, std::string& err) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "Failed to open: " + path; return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0) { ::close(fd); err = "fstat failed: " + path; return false; }
        size = (size_t)st.st_size;
        if (size == 0) { ::close(fd); return true; }
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) { err = "mmap failed: " + path; return false; }
        data = static_cast<const uint8_t*>(p);
        is_mmap = true;
        return true;
    }
};

template <typename Fn>
static void parallel_for(size_t count, int max_threads, Fn&& fn) {
    FastThreadPool::instance().parallel_for(count, max_threads, std::forward<Fn>(fn));
}

// ============================================================
// Parsed Object & Input Section Structures
// ============================================================
struct ObjDefSym {
    std::string_view name;
    uint32_t sym_idx = 0;
    uint16_t shndx = 0;
    uint8_t  bind = 0;
    uint8_t  type = 0;
    uint64_t value = 0;
    uint64_t size = 0;
};

struct ObjKsymCand {
    std::string_view name;
    uint16_t shndx = 0;
    uint8_t  bind = 0;
    uint8_t  type = 0;
    uint64_t value = 0;
};

struct ObjRela {
    uint32_t target_sec = 0;
    uint32_t sym_idx = 0;
    uint32_t r_type = 0;
    uint64_t r_offset = 0;
    int64_t  r_addend = 0;
};

struct ParsedObj {
    std::string name;
    const uint8_t* data = nullptr;
    const uint8_t* dev_data = nullptr;
    const VramObjView* view = nullptr;
    bool use_view_relas = false;
    size_t size = 0;
    bool included = false;
    int archive_group = -1;

    const elf64::Shdr* shdrs = nullptr;
    uint32_t shnum = 0;
    const char* shstrtab = nullptr;
    size_t shstrtab_sz = 0;
    const elf64::Sym* syms = nullptr;
    uint32_t nsyms = 0;
    uint32_t sym_sh_info = 0;
    const char* strtab = nullptr;
    size_t strtab_sz = 0;

    std::vector<ObjDefSym> global_defs;
    std::vector<ObjKsymCand> ksym_cands;
    std::vector<ObjRela> relas;
    std::vector<ObjRela> debug_relas;
    std::vector<uint32_t> ref_global_sym_indices;
    std::vector<int32_t> sec_to_insec;
    bool has_debug_secs = false;

    size_t rela_count() const {
        return (use_view_relas && view) ? (size_t)view->num_relas : relas.size();
    }
};

static inline bool is_debug_progbits(const ParsedObj& o, uint32_t si) {
    const auto& sh = o.shdrs[si];
    if (sh.sh_flags & (elf64::SHF_ALLOC | 0x800ULL /*SHF_COMPRESSED*/)) return false;
    if (sh.sh_type != elf64::SHT_PROGBITS && sh.sh_type != 0x70000001u /*SHT_X86_64_UNWIND*/) return false;
    if (!o.shstrtab || (uint64_t)sh.sh_name + 7 > o.shstrtab_sz) return false;
    return std::memcmp(o.shstrtab + sh.sh_name, ".debug_", 7) == 0;
}

static bool ingest_vram_view(ParsedObj& o, const VramObjView& v, bool collect_ksym, std::string& err) {
    if (!v.valid || v.version != VRAM_OBJ_VIEW_VERSION) {
        err = "Invalid or unsupported VramObjView version (" + std::to_string(v.version) + ") for " + o.name;
        return false;
    }
    o.view        = &v;
    o.shnum       = v.num_secs;
    o.shstrtab    = v.shstrtab;
    o.shstrtab_sz = v.shstrtab_sz;
    o.nsyms       = v.num_syms;
    o.sym_sh_info = v.sym_local_cnt;
    o.strtab      = v.strtab;
    o.strtab_sz   = v.strtab_sz;

    if (v.syms && v.strtab && v.num_syms > 0u) {
        const uint32_t n = v.num_syms;
        const uint32_t loc_end = std::min(v.sym_local_cnt, n);
        o.global_defs.reserve(32);
        for (uint32_t j = loc_end; j < n; ++j) {
            const VramViewSymDesc& s = v.syms[j];
            if (s.shndx == 0u) continue;
            if (s.name_len == 0u || s.name_off >= v.strtab_sz) continue;
            const char* nm = v.strtab + s.name_off;
            size_t nlen = s.name_len;
            o.global_defs.push_back({std::string_view(nm, nlen), j, s.shndx, s.bind, s.type, s.value, s.size});

            if (collect_ksym && s.shndx < elf64::SHN_LORESERVE &&
                s.shndx < v.num_secs &&
                s.type != elf64::STT_SECTION && s.type != STT_FILE_VAL &&
                (v.secs[s.shndx].sh_flags & elf64::SHF_ALLOC) &&
                !kallsyms_is_ignored_name(nm, nlen)) {
                o.ksym_cands.push_back({std::string_view(nm, nlen), s.shndx, s.bind, s.type, s.value});
            }
        }
        if (collect_ksym) {
            o.ksym_cands.reserve(o.ksym_cands.size() + loc_end / 2);
            for (uint32_t j = 1u; j < loc_end; ++j) {
                const VramViewSymDesc& s = v.syms[j];
                if (s.shndx == 0u || s.shndx >= elf64::SHN_LORESERVE || s.shndx >= v.num_secs) continue;
                if (s.type == elf64::STT_SECTION || s.type == STT_FILE_VAL) continue;
                if (!(v.secs[s.shndx].sh_flags & elf64::SHF_ALLOC)) continue;
                if (s.name_len == 0u || s.name_off >= v.strtab_sz) continue;
                const char* nm = v.strtab + s.name_off;
                size_t nlen = s.name_len;
                if (kallsyms_is_ignored_name(nm, nlen)) continue;
                o.ksym_cands.push_back({std::string_view(nm, nlen), s.shndx, s.bind, s.type, s.value});
            }
        }
    }

    if (v.num_relas > 0u && v.relas) {
        std::vector<uint32_t> ref_g;
        ref_g.reserve(v.num_relas / 2 + 8);
        bool direct_ok = true;
        for (uint32_t k = 0u; k < v.num_relas; ++k) {
            const VramViewRelaDesc& r = v.relas[k];
            if (r.r_type == R_X86_64_NONE_V || r.target_sec >= v.num_secs ||
                !(v.secs[r.target_sec].sh_flags & elf64::SHF_ALLOC)) {
                direct_ok = false;
                continue;
            }
            if (r.sym_idx >= v.sym_local_cnt && r.sym_idx < v.num_syms) {
                ref_g.push_back(r.sym_idx);
            }
        }
        if (direct_ok) {
            o.use_view_relas = true;
        } else {
            o.use_view_relas = false;
            o.relas.reserve(v.num_relas);
            for (uint32_t k = 0u; k < v.num_relas; ++k) {
                const VramViewRelaDesc& r = v.relas[k];
                if (r.r_type == R_X86_64_NONE_V || r.target_sec >= v.num_secs ||
                    !(v.secs[r.target_sec].sh_flags & elf64::SHF_ALLOC)) continue;
                o.relas.push_back({r.target_sec, r.sym_idx, r.r_type, r.r_offset, r.r_addend});
            }
        }
        if (!ref_g.empty()) {
            std::sort(ref_g.begin(), ref_g.end());
            ref_g.erase(std::unique(ref_g.begin(), ref_g.end()), ref_g.end());
            o.ref_global_sym_indices = std::move(ref_g);
        }
    } else {
        o.use_view_relas = true;
    }
    return true;
}

static bool parse_elf_object(ParsedObj& o, bool collect_ksym, bool collect_debug, std::string& err) {
    if (o.size < sizeof(elf64::Ehdr)) { err = "Truncated ELF: " + o.name; return false; }
    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(o.data);
    if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' || eh->e_ident[2] != 'L' || eh->e_ident[3] != 'F') {
        err = "Not an ELF file: " + o.name;
        return false;
    }
    if (eh->e_shoff == 0 || eh->e_shoff >= o.size) return true;
    o.shdrs = reinterpret_cast<const elf64::Shdr*>(o.data + eh->e_shoff);
    o.shnum = eh->e_shnum ? eh->e_shnum : (uint32_t)o.shdrs[0].sh_size;
    uint32_t shstrndx = (eh->e_shstrndx == 0xffffu) ? o.shdrs[0].sh_link : eh->e_shstrndx;
    if (shstrndx < o.shnum) {
        o.shstrtab = reinterpret_cast<const char*>(o.data + o.shdrs[shstrndx].sh_offset);
        o.shstrtab_sz = o.shdrs[shstrndx].sh_size;
    }

    for (uint32_t i = 0; i < o.shnum; ++i) {
        if (o.shdrs[i].sh_type == elf64::SHT_SYMTAB) {
            o.syms = reinterpret_cast<const elf64::Sym*>(o.data + o.shdrs[i].sh_offset);
            o.nsyms = (uint32_t)(o.shdrs[i].sh_size / sizeof(elf64::Sym));
            o.sym_sh_info = o.shdrs[i].sh_info;
            uint32_t lk = o.shdrs[i].sh_link;
            if (lk < o.shnum) {
                o.strtab = reinterpret_cast<const char*>(o.data + o.shdrs[lk].sh_offset);
                o.strtab_sz = o.shdrs[lk].sh_size;
            }
            break;
        }
    }

    if (o.syms && o.strtab) {
        const elf64::Sym* syms = o.syms;
        const uint32_t n = o.nsyms;
        o.global_defs.reserve(32);
        // Tight loop: 99.7% of entries have st_shndx == 0 (SHN_UNDEF) and skip immediately!
        for (uint32_t j = o.sym_sh_info; j < n; ++j) {
            uint16_t shndx = syms[j].st_shndx;
            if (shndx == 0) continue;
            uint32_t soff = syms[j].st_name;
            if (soff == 0 || soff >= o.strtab_sz) continue;
            const char* nm = o.strtab + soff;
            size_t nlen = std::strlen(nm);
            if (nlen == 0) continue;
            uint8_t bind = syms[j].st_info >> 4;
            uint8_t type = syms[j].st_info & 0xf;
            o.global_defs.push_back({std::string_view(nm, nlen), j, shndx, bind, type, syms[j].st_value, syms[j].st_size});

            if (collect_ksym && shndx < elf64::SHN_LORESERVE &&
                type != elf64::STT_SECTION && type != STT_FILE_VAL &&
                (o.shdrs[shndx].sh_flags & elf64::SHF_ALLOC) &&
                !kallsyms_is_ignored_name(nm, nlen)) {
                o.ksym_cands.push_back({std::string_view(nm, nlen), shndx, bind, type, syms[j].st_value});
            }
        }

        if (collect_ksym) {
            uint32_t loc_end = std::min(o.sym_sh_info, n);
            o.ksym_cands.reserve(o.ksym_cands.size() + loc_end / 2);
            for (uint32_t j = 1; j < loc_end; ++j) {
                uint16_t shndx = syms[j].st_shndx;
                if (shndx == 0 || shndx >= elf64::SHN_LORESERVE) continue;
                uint8_t type = syms[j].st_info & 0xf;
                if (type == elf64::STT_SECTION || type == STT_FILE_VAL) continue;
                if (!(o.shdrs[shndx].sh_flags & elf64::SHF_ALLOC)) continue;
                uint32_t soff = syms[j].st_name;
                if (soff == 0 || soff >= o.strtab_sz) continue;
                const char* nm = o.strtab + soff;
                size_t nlen = std::strlen(nm);
                if (nlen == 0 || kallsyms_is_ignored_name(nm, nlen)) continue;
                o.ksym_cands.push_back({std::string_view(nm, nlen), shndx, (uint8_t)(syms[j].st_info >> 4), type, syms[j].st_value});
            }
        }
    }

    size_t total_r = 0;
    size_t total_dbg_r = 0;
    for (uint32_t i = 0; i < o.shnum; ++i) {
        if (o.shdrs[i].sh_type == elf64::SHT_RELA) {
            uint32_t tsec = o.shdrs[i].sh_info;
            if (tsec < o.shnum) {
                if (o.shdrs[tsec].sh_flags & elf64::SHF_ALLOC) {
                    total_r += o.shdrs[i].sh_size / sizeof(elf64::Rela);
                } else if (collect_debug && is_debug_progbits(o, tsec)) {
                    total_dbg_r += o.shdrs[i].sh_size / sizeof(elf64::Rela);
                }
            }
        } else if (collect_debug && !o.has_debug_secs && is_debug_progbits(o, i)) {
            o.has_debug_secs = true;
        }
    }
    if (total_r > 0) {
        o.relas.reserve(total_r);
        std::vector<uint32_t> ref_g;
        ref_g.reserve(total_r / 2 + 8);
        for (uint32_t i = 0; i < o.shnum; ++i) {
            if (o.shdrs[i].sh_type != elf64::SHT_RELA) continue;
            uint32_t tsec = o.shdrs[i].sh_info;
            if (tsec >= o.shnum || !(o.shdrs[tsec].sh_flags & elf64::SHF_ALLOC)) continue;
            uint32_t nr = (uint32_t)(o.shdrs[i].sh_size / sizeof(elf64::Rela));
            const auto* ra = reinterpret_cast<const elf64::Rela*>(o.data + o.shdrs[i].sh_offset);
            for (uint32_t k = 0; k < nr; ++k) {
                uint32_t rsym = (uint32_t)(ra[k].r_info >> 32);
                uint32_t rtype = (uint32_t)(ra[k].r_info & 0xffffffffu);
                if (rtype == R_X86_64_NONE_V) continue;
                o.relas.push_back({tsec, rsym, rtype, ra[k].r_offset, ra[k].r_addend});
                if (rsym >= o.sym_sh_info && rsym < o.nsyms) ref_g.push_back(rsym);
            }
        }
        if (!ref_g.empty()) {
            std::sort(ref_g.begin(), ref_g.end());
            ref_g.erase(std::unique(ref_g.begin(), ref_g.end()), ref_g.end());
            o.ref_global_sym_indices = std::move(ref_g);
        }
    }
    if (total_dbg_r > 0) {
        o.has_debug_secs = true;
        o.debug_relas.reserve(total_dbg_r);
        for (uint32_t i = 0; i < o.shnum; ++i) {
            if (o.shdrs[i].sh_type != elf64::SHT_RELA) continue;
            uint32_t tsec = o.shdrs[i].sh_info;
            if (tsec >= o.shnum || !is_debug_progbits(o, tsec)) continue;
            uint32_t nr = (uint32_t)(o.shdrs[i].sh_size / sizeof(elf64::Rela));
            const auto* ra = reinterpret_cast<const elf64::Rela*>(o.data + o.shdrs[i].sh_offset);
            for (uint32_t k = 0; k < nr; ++k) {
                uint32_t rsym = (uint32_t)(ra[k].r_info >> 32);
                uint32_t rtype = (uint32_t)(ra[k].r_info & 0xffffffffu);
                if (rtype == R_X86_64_NONE_V) continue;
                o.debug_relas.push_back({tsec, rsym, rtype, ra[k].r_offset, ra[k].r_addend});
            }
        }
    }
    return true;
}

// ============================================================
// GNU Archive Loader (Supports !<thin>\n AND !<arch>\n)
// ============================================================
struct ArchiveMemberRef {
    std::string path_or_name;
    const uint8_t* inline_data = nullptr;
    size_t inline_size = 0;
};

static std::string dirname_of(const std::string& p) {
    auto slash = p.find_last_of('/');
    return (slash == std::string::npos) ? "." : p.substr(0, slash);
}

static bool load_gnu_archive(
    const MappedFile& ar_file,
    const std::string& ar_path,
    std::vector<ArchiveMemberRef>& out_members,
    std::string& err)
{
    if (ar_file.size < 8) { err = "Truncated archive: " + ar_path; return false; }
    bool is_thin = (std::memcmp(ar_file.data, "!<thin>\n", 8) == 0);
    bool is_norm = (std::memcmp(ar_file.data, "!<arch>\n", 8) == 0);
    if (!is_thin && !is_norm) { err = "Invalid archive magic: " + ar_path; return false; }

    const uint8_t* p = ar_file.data + 8;
    const uint8_t* end = ar_file.data + ar_file.size;
    const char* ext_names = nullptr;
    size_t ext_names_sz = 0;
    std::string ar_dir = dirname_of(ar_path);

    while (p + 60 <= end) {
        char name_buf[17];
        std::memcpy(name_buf, p, 16);
        name_buf[16] = '\0';
        char sz_buf[11];
        std::memcpy(sz_buf, p + 48, 10);
        sz_buf[10] = '\0';
        size_t msize = (size_t)std::strtoull(sz_buf, nullptr, 10);
        const uint8_t* body = p + 60;

        bool is_symtab = (name_buf[0] == '/' && name_buf[1] == ' ') ||
                         (std::strncmp(name_buf, "/SYM64/", 7) == 0);
        bool is_strtab = (name_buf[0] == '/' && name_buf[1] == '/' && name_buf[2] == ' ');

        if (is_symtab) { p = body + msize + (msize & 1u); continue; }
        if (is_strtab) {
            ext_names = reinterpret_cast<const char*>(body);
            ext_names_sz = msize;
            p = body + msize + (msize & 1u);
            continue;
        }

        std::string mname;
        if (name_buf[0] == '/' && std::isdigit((unsigned char)name_buf[1]) && ext_names) {
            size_t off = (size_t)std::strtoull(name_buf + 1, nullptr, 10);
            if (off < ext_names_sz) {
                size_t k = off;
                while (k < ext_names_sz && ext_names[k] != '\n' && ext_names[k] != '\0') ++k;
                if (k > off && ext_names[k - 1] == '/') --k;
                mname.assign(ext_names + off, k - off);
            }
        } else {
            size_t k = 0;
            while (k < 16 && name_buf[k] != '/' && name_buf[k] != '\0') ++k;
            while (k > 0 && name_buf[k - 1] == ' ') --k;
            mname.assign(name_buf, k);
        }

        if (is_thin) {
            std::string full_path = (!mname.empty() && mname[0] == '/') ? mname : (ar_dir + "/" + mname);
            out_members.push_back({std::move(full_path), nullptr, 0});
            p = body;
        } else {
            if (body + msize > end) { err = "Truncated archive member in " + ar_path; return false; }
            out_members.push_back({ar_path + "(" + mname + ")", body, msize});
            p = body + msize + (msize & 1u);
        }
    }
    return true;
}

// ============================================================
// Input Section, Output Section, Symbol Table Structures
// ============================================================
struct InputSec {
    int32_t obj_idx = -1;
    uint32_t sec_idx = 0;
    std::string_view name; // points into shstrtab or static literal (zero heap alloc!)
    uint32_t sh_type = 0;
    uint64_t sh_flags = 0;
    uint64_t size = 0;
    uint64_t align = 1;
    const uint8_t* src_data = nullptr;
    const uint8_t* dev_src_data = nullptr;

    int32_t out_sec_idx = -1;
    bool discarded = false;
    uint64_t out_vma = 0;
    uint64_t out_file_off = 0;
    uint64_t payload_stage_off = 0;
};

struct GlobalSym {
    std::string_view name; // points into .strtab or owned script_sym_names / static literal!
    int32_t obj_idx = -1;
    int32_t in_sec_idx = -1;
    int32_t out_sec_idx = -1;
    uint64_t sec_off = 0;
    uint64_t size = 0;
    uint8_t  bind = elf64::STB_GLOBAL;
    uint8_t  type = elf64::STT_NOTYPE;
    bool is_abs = false;
    bool is_script = false;
    bool is_common = false;
    uint64_t final_vma = 0;
};

struct OutSec {
    std::string name;
    uint32_t sh_type = elf64::SHT_PROGBITS;
    uint64_t sh_flags = 0;
    uint64_t vma = 0;
    uint64_t lma = 0;
    uint64_t file_off = 0;
    uint64_t size = 0;
    uint64_t align = 1;
    bool is_info = false;
    bool is_noload = false;
    bool has_fill = false;
    uint64_t fill_val = 0;
    bool has_progbits = false;
    bool has_nobits = false;
    bool has_note = false;
    bool has_any_insec = false;
    bool is_non_alloc_progbits = false;
    bool skipped_payload = false;
    std::vector<std::string> phdrs;
    uint32_t elf_shndx = 0;
};

// ============================================================
// GPU Kernels (Vectorized Copy + Fill + Relocation)
// ============================================================
struct GpuFillDesc {
    uint64_t out_off;
    uint64_t size;
    uint32_t fill_val;
    uint32_t pad;
};

struct GpuCopyDesc {
    const uint8_t* src_ptr;
    uint64_t dst_off;
    uint64_t size;
};

struct GpuRelaWork {
    uint64_t target_file_off;
    uint64_t P;
    uint64_t S_plus_A;
    uint32_t r_type;
    uint32_t pad;
};

__global__ void k_fill_out_sections(
    uint8_t* __restrict__ d_out,
    const GpuFillDesc* __restrict__ fills,
    uint32_t nfills)
{
    uint32_t fid = blockIdx.y;
    if (fid >= nfills) return;
    GpuFillDesc f = fills[fid];
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint8_t b0 = (uint8_t)(f.fill_val & 0xFFu);
    uint8_t b1 = (uint8_t)((f.fill_val >> 8) & 0xFFu);
    uint8_t b2 = (uint8_t)((f.fill_val >> 16) & 0xFFu);
    uint8_t b3 = (uint8_t)((f.fill_val >> 24) & 0xFFu);
    bool uniform_byte = (b0 == b1 && b0 == b2 && b0 == b3);

    uint8_t* dst = d_out + f.out_off;
    if (uniform_byte) {
        uint64_t start4 = (f.out_off & 3u) ? (4u - (f.out_off & 3u)) : 0u;
        if (tid < start4 && tid < f.size) dst[tid] = b0;
        if (f.size > start4) {
            uint64_t n4 = (f.size - start4) >> 2;
            uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst + start4);
            for (uint64_t i = tid; i < n4; i += stride) dst4[i] = f.fill_val;
            uint64_t tail = start4 + (n4 << 2);
            for (uint64_t i = tail + tid; i < f.size; i += stride) dst[i] = b0;
        }
    } else {
        uint8_t pat[4] = {b3, b2, b1, b0};
        for (uint64_t i = tid; i < f.size; i += stride) dst[i] = pat[i & 3u];
    }
}

__global__ void k_scatter_sections_small(
    uint8_t* __restrict__ d_out,
    const GpuCopyDesc* __restrict__ descs,
    uint32_t n)
{
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (wid >= n) return;
    GpuCopyDesc c = descs[wid];
    const uint8_t* src = c.src_ptr;
    uint8_t* dst = d_out + c.dst_off;
    if ((((uintptr_t)src | (uintptr_t)dst) & 3u) == 0u && c.size >= 16u) {
        uint64_t n4 = c.size >> 2;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        for (uint64_t i = lane; i < n4; i += 32u) d4[i] = s4[i];
        uint64_t tail = n4 << 2;
        if (tail + lane < c.size) dst[tail + lane] = src[tail + lane];
    } else {
        for (uint64_t i = lane; i < c.size; i += 32u) dst[i] = src[i];
    }
}

__global__ void k_scatter_sections_large(
    uint8_t* __restrict__ d_out,
    const GpuCopyDesc* __restrict__ descs,
    uint32_t n)
{
    uint32_t id = blockIdx.y;
    if (id >= n) return;
    GpuCopyDesc c = descs[id];
    const uint8_t* src = c.src_ptr;
    uint8_t* dst = d_out + c.dst_off;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)src | (uintptr_t)dst) & 3u) == 0u) {
        uint64_t n4 = c.size >> 2;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        for (uint64_t i = tid; i < n4; i += stride) d4[i] = s4[i];
        uint64_t tail = n4 << 2;
        for (uint64_t i = tail + tid; i < c.size; i += stride) dst[i] = src[i];
    } else {
        for (uint64_t i = tid; i < c.size; i += stride) dst[i] = src[i];
    }
}

__device__ __forceinline__ void st_u16_ua(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

__device__ __forceinline__ void st_u32_ua(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

__device__ __forceinline__ void st_u64_ua(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
}

__global__ void k_apply_relocs(
    uint8_t* __restrict__ d_out,
    const GpuRelaWork* __restrict__ rels,
    uint32_t nrels,
    uint32_t* __restrict__ d_err_cnt,
    uint32_t* __restrict__ d_err_idx)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrels) return;
    GpuRelaWork r = rels[i];
    uint8_t* loc = d_out + r.target_file_off;
    uint64_t val = r.S_plus_A;

    switch (r.r_type) {
        case R_X86_64_64_V:
            st_u64_ua(loc, val);
            break;
        case R_X86_64_PC32_V:
        case R_X86_64_PLT32_V: {
            int64_t diff = (int64_t)val - (int64_t)r.P;
            if (diff < -2147483648LL || diff > 2147483647LL) {
                if (atomicAdd(d_err_cnt, 1u) == 0u) *d_err_idx = i;
            }
            st_u32_ua(loc, (uint32_t)(int32_t)diff);
            break;
        }
        case R_X86_64_32_V: {
            if (val > 0xFFFFFFFFULL) {
                if (atomicAdd(d_err_cnt, 1u) == 0u) *d_err_idx = i;
            }
            st_u32_ua(loc, (uint32_t)val);
            break;
        }
        case R_X86_64_32S_V: {
            int64_t sv = (int64_t)val;
            if (sv < -2147483648LL || sv > 2147483647LL) {
                if (atomicAdd(d_err_cnt, 1u) == 0u) *d_err_idx = i;
            }
            st_u32_ua(loc, (uint32_t)(int32_t)sv);
            break;
        }
        case R_X86_64_16_V:
            st_u16_ua(loc, (uint16_t)val);
            break;
        case R_X86_64_PC16_V:
            st_u16_ua(loc, (uint16_t)(int16_t)((int64_t)val - (int64_t)r.P));
            break;
        case R_X86_64_8_V:
            loc[0] = (uint8_t)val;
            break;
        case R_X86_64_PC8_V:
            loc[0] = (uint8_t)(int8_t)((int64_t)val - (int64_t)r.P);
            break;
        case R_X86_64_PC64_V:
            st_u64_ua(loc, (uint64_t)((int64_t)val - (int64_t)r.P));
            break;
        default:
            if (atomicAdd(d_err_cnt, 1u) == 0u) *d_err_idx = i;
            break;
    }
}

static uint8_t nm_type_char(const OutSec& osec, uint8_t bind) {
    if (bind == elf64::STB_WEAK) {
        return (osec.sh_flags & elf64::SHF_EXECINSTR) ? 'W' : 'V';
    }
    bool glob = (bind == elf64::STB_GLOBAL);
    if (osec.sh_flags & elf64::SHF_EXECINSTR) return glob ? 'T' : 't';
    if (osec.sh_type == elf64::SHT_NOBITS)    return glob ? 'B' : 'b';
    if (osec.sh_flags & elf64::SHF_WRITE)     return glob ? 'D' : 'd';
    return glob ? 'R' : 'r';
}

static std::vector<uint8_t> make_build_id_note(size_t num_objs, size_t num_relas, uint64_t seed) {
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
// GPU-Native Stored-Gzip + Parallel Warp-Shuffle IEEE 802.3 CRC32
// ============================================================
__constant__ uint32_t c_bz_crc_tbl[4][256];
// GF(2) shift matrices for lengths: 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 65535
__constant__ uint32_t c_bz_gf2_mats[10][32];

static void init_bz_gpu_crc_tables() {
    static std::atomic<bool> inited{false};
    if (inited.load(std::memory_order_acquire)) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (inited.load(std::memory_order_relaxed)) return;

    uint32_t h_tbl[4][256];
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        h_tbl[0][i] = c;
    }
    for (int s = 1; s < 4; ++s) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t prev = h_tbl[s - 1][i];
            h_tbl[s][i] = h_tbl[0][prev & 0xFFu] ^ (prev >> 8);
        }
    }

    auto gf2_mul_host = [](const uint32_t* mat, uint32_t vec) {
        uint32_t sum = 0;
        while (vec) {
            if (vec & 1u) sum ^= *mat;
            vec >>= 1;
            ++mat;
        }
        return sum;
    };
    auto gf2_sq_host = [&](uint32_t* dst, const uint32_t* src) {
        for (int n = 0; n < 32; ++n) dst[n] = gf2_mul_host(src, src[n]);
    };
    auto build_shift_host = [&](uint32_t out[32], size_t nbytes) {
        uint32_t even[32], odd[32];
        odd[0] = 0xEDB88320u;
        uint32_t row = 1u;
        for (int n = 1; n < 32; ++n) { odd[n] = row; row <<= 1; }
        gf2_sq_host(even, odd);
        gf2_sq_host(odd, even);
        for (int n = 0; n < 32; ++n) out[n] = 1u << n;
        uint32_t cur[32], tmp[32];
        gf2_sq_host(cur, odd); // 1 byte
        size_t rem = nbytes;
        while (rem) {
            if (rem & 1u) {
                for (int n = 0; n < 32; ++n) tmp[n] = gf2_mul_host(cur, out[n]);
                std::memcpy(out, tmp, sizeof(tmp));
            }
            rem >>= 1;
            if (!rem) break;
            gf2_sq_host(tmp, cur);
            std::memcpy(cur, tmp, sizeof(tmp));
        }
    };

    static const size_t kLens[10] = {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 65535};
    uint32_t h_mats[10][32];
    for (int i = 0; i < 10; ++i) build_shift_host(h_mats[i], kLens[i]);

    cudaMemcpyToSymbol(c_bz_crc_tbl, h_tbl, sizeof(h_tbl));
    cudaMemcpyToSymbol(c_bz_gf2_mats, h_mats, sizeof(h_mats));
    inited.store(true, std::memory_order_release);
}

__device__ __forceinline__ uint32_t bz_gf2_mul_const(const uint32_t* __restrict__ mat, uint32_t v) {
    uint32_t sum = 0u;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        sum ^= mat[i] & (0u - ((v >> i) & 1u));
    }
    return sum;
}

__device__ __noinline__ uint32_t bz_gf2_combine_general(uint32_t crc1, uint32_t crc2, uint32_t len2) {
    if (len2 == 0u) return crc1;
    uint32_t even[32], odd[32];
    odd[0] = 0xEDB88320u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) { odd[n] = row; row <<= 1; }
    auto sq = [](uint32_t* dst, const uint32_t* src) {
        for (int n = 0; n < 32; ++n) {
            uint32_t v = src[n], sum = 0u;
            for (int b = 0; b < 32; ++b) sum ^= src[b] & (0u - ((v >> b) & 1u));
            dst[n] = sum;
        }
    };
    auto mul = [](const uint32_t* mat, uint32_t v) {
        uint32_t sum = 0u;
        for (int b = 0; b < 32; ++b) sum ^= mat[b] & (0u - ((v >> b) & 1u));
        return sum;
    };
    sq(even, odd);
    sq(odd, even);
    do {
        sq(even, odd);
        if (len2 & 1u) crc1 = mul(even, crc1);
        len2 >>= 1;
        if (len2 == 0u) break;
        sq(odd, even);
        if (len2 & 1u) crc1 = mul(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0u);
    return crc1 ^ crc2;
}

__global__ void k_bzimage_gzip_crc32(
    const uint8_t* __restrict__ d_vmlinux,
    uint64_t vmlinux_sz,
    uint32_t num_blocks,
    uint32_t block_offset,
    uint8_t* __restrict__ d_bz_body,
    GpuBzBlockCrc* __restrict__ d_blk_crcs)
{
    uint32_t b = block_offset + blockIdx.x;
    if (b >= num_blocks) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;

    __shared__ uint32_t s_tbl[4][256];
    __shared__ alignas(16) uint8_t s_buf[8192 + 16];
    __shared__ uint32_t s_wcrc[8];
    __shared__ uint32_t s_wlen[8];

    #pragma unroll
    for (int s = 0; s < 4; ++s) s_tbl[s][tid] = c_bz_crc_tbl[s][tid];
    __syncthreads();

    uint64_t src_off = (uint64_t)b * 65535ull;
    uint32_t blen = (vmlinux_sz > src_off) ? (uint32_t)((vmlinux_sz - src_off < 65535ull) ? (vmlinux_sz - src_off) : 65535ull) : 0u;
    const uint8_t* src_base = d_vmlinux + src_off;
    uint8_t* blk_dst = d_bz_body + (uint64_t)b * 65540ull;

    uint8_t hdr[5];
    hdr[0] = (b + 1u == num_blocks) ? 0x01u : 0x00u;
    hdr[1] = (uint8_t)(blen & 0xFFu);
    hdr[2] = (uint8_t)((blen >> 8) & 0xFFu);
    uint16_t nblen = (uint16_t)(~blen);
    hdr[3] = (uint8_t)(nblen & 0xFFu);
    hdr[4] = (uint8_t)((nblen >> 8) & 0xFFu);
    if (tid == 0u) {
        blk_dst[0] = hdr[0];
        blk_dst[1] = hdr[1];
        blk_dst[2] = hdr[2];
        blk_dst[3] = hdr[3];
        blk_dst[4] = hdr[4];
    }

    uint32_t block_crc = 0u;
    for (uint32_t tile_off = 0u; tile_off < blen; tile_off += 8192u) {
        uint32_t rem = blen - tile_off;
        uint32_t n = (rem < 8192u) ? rem : 8192u;
        const uint8_t* s_ptr = src_base + tile_off;
        uint8_t* d_ptr = blk_dst + 5u + tile_off;

        // Coalesced 32-bit global load into alignment-matched shared tile s_tile
        uint32_t smis = (uint32_t)((uintptr_t)s_ptr & 3u);
        uint32_t spre = (smis == 0u) ? 0u : (4u - smis);
        if (spre > n) spre = n;
        uint8_t* s_tile = s_buf + smis;

        if (tid < spre) s_tile[tid] = s_ptr[tid];
        uint32_t sn4 = (n - spre) >> 2;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(s_ptr + spre);
        uint32_t* st4 = reinterpret_cast<uint32_t*>(s_tile + spre);
        for (uint32_t i = tid; i < sn4; i += 256u) st4[i] = s4[i];
        uint32_t stail = spre + (sn4 << 2);
        if (stail + tid < n) s_tile[stail + tid] = s_ptr[stail + tid];
        __syncthreads();

        // Coalesced 32-bit global store from s_tile to d_ptr
        uint32_t dmis = (uint32_t)((uintptr_t)d_ptr & 3u);
        uint32_t dpre = (dmis == 0u) ? 0u : (4u - dmis);
        if (dpre > n) dpre = n;
        if (tid < dpre) d_ptr[tid] = s_tile[tid];
        uint32_t dn4 = (n - dpre) >> 2;
        uint32_t* d4 = reinterpret_cast<uint32_t*>(d_ptr + dpre);
        if (((uintptr_t)(s_tile + dpre) & 3u) == 0u) {
            const uint32_t* sf4 = reinterpret_cast<const uint32_t*>(s_tile + dpre);
            for (uint32_t i = tid; i < dn4; i += 256u) d4[i] = sf4[i];
        } else {
            for (uint32_t i = tid; i < dn4; i += 256u) {
                const uint8_t* q = s_tile + dpre + (i << 2);
                d4[i] = (uint32_t)q[0] | ((uint32_t)q[1] << 8) |
                        ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
            }
        }
        uint32_t dtail = dpre + (dn4 << 2);
        if (dtail + tid < n) d_ptr[dtail + tid] = s_tile[dtail + tid];

        // Parallel per-thread slice-by-4 CRC32 over contiguous 32-byte sub-chunk in shared memory
        uint32_t my_off = tid * 32u;
        uint32_t my_len = (my_off < n) ? ((n - my_off < 32u) ? (n - my_off) : 32u) : 0u;
        uint32_t my_crc = 0u;
        if (my_len > 0u) {
            uint32_t c = 0xFFFFFFFFu;
            const uint8_t* p = s_tile + my_off;
            uint32_t i = 0u;
            while (i + 4u <= my_len) {
                uint32_t w = (uint32_t)p[i] | ((uint32_t)p[i + 1u] << 8) |
                             ((uint32_t)p[i + 2u] << 16) | ((uint32_t)p[i + 3u] << 24);
                w ^= c;
                c = s_tbl[3][w & 0xFFu] ^
                    s_tbl[2][(w >> 8) & 0xFFu] ^
                    s_tbl[1][(w >> 16) & 0xFFu] ^
                    s_tbl[0][(w >> 24) & 0xFFu];
                i += 4u;
            }
            while (i < my_len) {
                c = s_tbl[0][(c ^ p[i]) & 0xFFu] ^ (c >> 8);
                ++i;
            }
            my_crc = c ^ 0xFFFFFFFFu;
        }

        // 5-step warp-shuffle GF(2) combine (32 -> 64 -> 128 -> 256 -> 512 -> 1024 B)
        #pragma unroll
        for (int step = 0; step < 5; ++step) {
            int delta = 1 << step;
            uint32_t rc = __shfl_down_sync(0xFFFFFFFFu, my_crc, delta);
            uint32_t rl = __shfl_down_sync(0xFFFFFFFFu, my_len, delta);
            if ((lane & ((delta << 1) - 1)) == 0 && rl > 0u) {
                if (my_len == 0u) {
                    my_crc = rc;
                } else if (rl == (32u << step)) {
                    my_crc = bz_gf2_mul_const(c_bz_gf2_mats[step], my_crc) ^ rc;
                } else {
                    my_crc = bz_gf2_combine_general(my_crc, rc, rl);
                }
                my_len += rl;
            }
        }
        if (lane == 0u) {
            s_wcrc[warp] = my_crc;
            s_wlen[warp] = my_len;
        }
        __syncthreads();

        // 3-step inter-warp GF(2) combine in warp 0 (1024 -> 2048 -> 4096 -> 8192 B)
        if (warp == 0u) {
            uint32_t wc = (lane < 8u) ? s_wcrc[lane] : 0u;
            uint32_t wl = (lane < 8u) ? s_wlen[lane] : 0u;
            #pragma unroll
            for (int step = 0; step < 3; ++step) {
                int delta = 1 << step;
                uint32_t rc = __shfl_down_sync(0xFFFFFFFFu, wc, delta);
                uint32_t rl = __shfl_down_sync(0xFFFFFFFFu, wl, delta);
                if (lane < 8u && (lane & ((delta << 1) - 1)) == 0 && rl > 0u) {
                    if (wl == 0u) {
                        wc = rc;
                    } else if (rl == (1024u << step)) {
                        wc = bz_gf2_mul_const(c_bz_gf2_mats[5 + step], wc) ^ rc;
                    } else {
                        wc = bz_gf2_combine_general(wc, rc, rl);
                    }
                    wl += rl;
                }
            }
            if (lane == 0u) {
                if (tile_off == 0u) {
                    block_crc = wc;
                } else if (wl == 8192u) {
                    block_crc = bz_gf2_mul_const(c_bz_gf2_mats[8], block_crc) ^ wc;
                } else if (wl > 0u) {
                    block_crc = bz_gf2_combine_general(block_crc, wc, wl);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t hc = 0xFFFFFFFFu;
        #pragma unroll
        for (int k = 0; k < 5; ++k) hc = s_tbl[0][(hc ^ hdr[k]) & 0xFFu] ^ (hc >> 8);
        hc ^= 0xFFFFFFFFu;
        uint32_t blk_bz_crc;
        if (blen == 65535u) {
            blk_bz_crc = bz_gf2_mul_const(c_bz_gf2_mats[9], hc) ^ block_crc;
        } else if (blen > 0u) {
            blk_bz_crc = bz_gf2_combine_general(hc, block_crc, blen);
        } else {
            blk_bz_crc = hc;
        }
        d_blk_crcs[b] = GpuBzBlockCrc{block_crc, blk_bz_crc};
    }
}

} // namespace

bool gpu_launch_bzimage_gzip_crc32_range(
    const uint8_t* d_vmlinux,
    size_t vmlinux_sz,
    uint8_t* d_bz_body,
    GpuBzBlockCrc* d_blk_crcs,
    uint32_t block_offset,
    uint32_t block_count,
    void* cuda_stream,
    std::string& err)
{
    init_bz_gpu_crc_tables();
    uint32_t num_blocks = (vmlinux_sz == 0) ? 1u : (uint32_t)((vmlinux_sz + 65534ull) / 65535ull);
    if (block_count == 0u || block_offset >= num_blocks) return true;
    if (block_offset + block_count > num_blocks) block_count = num_blocks - block_offset;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    k_bzimage_gzip_crc32<<<block_count, 256, 0, st>>>(
        d_vmlinux, (uint64_t)vmlinux_sz, num_blocks, block_offset, d_bz_body, d_blk_crcs);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("CUDA error in k_bzimage_gzip_crc32: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool gpu_launch_bzimage_gzip_crc32(
    const uint8_t* d_vmlinux,
    size_t vmlinux_sz,
    uint8_t* d_bz_body,
    GpuBzBlockCrc* d_blk_crcs,
    void* cuda_stream,
    std::string& err)
{
    uint32_t num_blocks = (vmlinux_sz == 0) ? 1u : (uint32_t)((vmlinux_sz + 65534ull) / 65535ull);
    return gpu_launch_bzimage_gzip_crc32_range(
        d_vmlinux, vmlinux_sz, d_bz_body, d_blk_crcs, 0u, num_blocks, cuda_stream, err);
}

void gpu_kernel_link_warmup() {
    (void)FastThreadPool::instance();
    auto& pool = KernelLinkPool::instance();
    pool.d_out_img.ensure<uint8_t>(48ull * 1024 * 1024);
    pool.d_stage.ensure<uint8_t>(36ull * 1024 * 1024);
    pool.d_relas.ensure<GpuRelaWork>(400000);
    pool.d_err.ensure<uint32_t>(4);
    pool.h_stage.ensure<uint8_t>(36ull * 1024 * 1024);
    pool.h_relas.ensure<GpuRelaWork>(400000);
    pool.h_out_img.ensure<uint8_t>(48ull * 1024 * 1024);
    pool.h_ks_syms.ensure<KallsymsSymInput>(120000);
    pool.h_ks_blob.ensure<char>(4ull * 1024 * 1024);
    pool.ks_arena.reset(16ull * 1024 * 1024);
    pool.st_arena.reset(2ull * 1024 * 1024);
    cudaDeviceSynchronize();
}

bool expand_link_inputs_to_memory(
    const std::vector<InputFileSpec>& files,
    std::vector<std::vector<uint8_t>>& owned_bufs,
    std::vector<MemoryObject>& out_objs,
    std::string& err)
{
    std::vector<std::unique_ptr<MappedFile>> ars;
    struct Pending {
        std::string path;
        bool whole;
        int group_id;
        const uint8_t* inline_data;
        size_t inline_size;
    };
    std::vector<Pending> list;
    for (const auto& f : files) {
        auto mf = std::make_unique<MappedFile>();
        if (!mf->open_ro(f.path, err)) return false;
        bool is_ar = (mf->size >= 8) &&
            (std::memcmp(mf->data, "!<arch>\n", 8) == 0 || std::memcmp(mf->data, "!<thin>\n", 8) == 0);
        if (is_ar) {
            std::vector<ArchiveMemberRef> mems;
            if (!load_gnu_archive(*mf, f.path, mems, err)) return false;
            for (auto& m : mems) {
                list.push_back({std::move(m.path_or_name), f.whole_archive, f.whole_archive ? -1 : f.group_id, m.inline_data, m.inline_size});
            }
            ars.push_back(std::move(mf));
        } else {
            const uint8_t* d = mf->data;
            size_t sz = mf->size;
            ars.push_back(std::move(mf));
            list.push_back({f.path, true, -1, d, sz});
        }
    }
    owned_bufs.resize(list.size());
    out_objs.resize(list.size());
    std::atomic<bool> fail{false};
    std::string ferr;
    parallel_for(list.size(), 16, [&](size_t b, size_t e, int) {
        for (size_t i = b; i < e; ++i) {
            if (fail.load(std::memory_order_relaxed)) return;
            const auto& p = list[i];
            if (p.inline_data) {
                owned_bufs[i].assign(p.inline_data, p.inline_data + p.inline_size);
            } else {
                int fd = ::open(p.path.c_str(), O_RDONLY);
                if (fd < 0) { if (!fail.exchange(true)) ferr = "Failed to open: " + p.path; return; }
                struct stat st{};
                if (fstat(fd, &st) != 0) { ::close(fd); if (!fail.exchange(true)) ferr = "fstat failed: " + p.path; return; }
                owned_bufs[i].resize((size_t)st.st_size);
                size_t got = 0;
                while (got < owned_bufs[i].size()) {
                    ssize_t n = ::pread(fd, owned_bufs[i].data() + got, owned_bufs[i].size() - got, (off_t)got);
                    if (n <= 0) break;
                    got += (size_t)n;
                }
                ::close(fd);
            }
            out_objs[i] = {p.path, owned_bufs[i].data(), owned_bufs[i].size(), p.whole, p.group_id};
        }
    });
    if (fail.load()) { err = ferr; return false; }
    return true;
}

// ============================================================
// Main Entry Point: gpu_kernel_link
// ============================================================
bool gpu_kernel_link(const KernelLinkOptions& opts, KernelLinkResult& res, std::string& err) {
    auto t_total = Clock::now();
    auto t0 = t_total;
    auto& pool = KernelLinkPool::instance();

    // 1. Parse linker script (cached by path+mtime+size or text hash -> 0.00ms on warm runs!)
    struct CachedLdsEntry {
        std::string key;
        int64_t mtime_sec = 0;
        int64_t mtime_nsec = 0;
        int64_t file_size = -1;
        std::shared_ptr<const LdsScript> script;
    };
    static std::mutex s_lds_cache_mu;
    static std::unordered_map<std::string, CachedLdsEntry> s_lds_cache;

    std::shared_ptr<const LdsScript> script_sp;
    if (!opts.lds_text.empty()) {
        std::string tkey = "text:" + std::to_string(opts.lds_text.size()) + ":" +
                           std::to_string(fnv1a_sv(opts.lds_text));
        {
            std::lock_guard<std::mutex> lk(s_lds_cache_mu);
            auto it = s_lds_cache.find(tkey);
            if (it != s_lds_cache.end()) script_sp = it->second.script;
        }
        if (!script_sp) {
            auto parsed = std::make_shared<LdsScript>();
            if (!parse_lds(opts.lds_text, *parsed, err)) return false;
            script_sp = parsed;
            std::lock_guard<std::mutex> lk(s_lds_cache_mu);
            if (s_lds_cache.size() > 64) s_lds_cache.clear();
            s_lds_cache[tkey] = CachedLdsEntry{tkey, 0, 0, (int64_t)opts.lds_text.size(), script_sp};
        }
    } else if (!opts.lds_path.empty()) {
        struct stat lst{};
        bool have_st = (::stat(opts.lds_path.c_str(), &lst) == 0);
        if (have_st) {
            std::lock_guard<std::mutex> lk(s_lds_cache_mu);
            auto it = s_lds_cache.find(opts.lds_path);
            if (it != s_lds_cache.end() &&
                it->second.file_size == (int64_t)lst.st_size &&
                it->second.mtime_sec == (int64_t)lst.st_mtim.tv_sec &&
                it->second.mtime_nsec == (int64_t)lst.st_mtim.tv_nsec) {
                script_sp = it->second.script;
            }
        }
        if (!script_sp) {
            auto parsed = std::make_shared<LdsScript>();
            if (!parse_lds_file(opts.lds_path, *parsed, err)) return false;
            script_sp = parsed;
            if (have_st) {
                std::lock_guard<std::mutex> lk(s_lds_cache_mu);
                if (s_lds_cache.size() > 64) s_lds_cache.clear();
                s_lds_cache[opts.lds_path] = CachedLdsEntry{
                    opts.lds_path, (int64_t)lst.st_mtim.tv_sec, (int64_t)lst.st_mtim.tv_nsec,
                    (int64_t)lst.st_size, script_sp};
            }
        }
    } else {
        err = "No linker script provided";
        return false;
    }
    const LdsScript& script = *script_sp;

    // 2. Open and expand all input files
    std::vector<std::unique_ptr<MappedFile>> owned_files;
    struct RawFileTask {
        std::string path;
        bool whole_archive = false;
        int group_id = -1;
        const uint8_t* inline_data = nullptr;
        const uint8_t* dev_data = nullptr;
        size_t inline_size = 0;
        const VramObjView* view = nullptr;
        uint64_t immutable_id = 0;
        bool is_transient = false;
    };
    std::vector<RawFileTask> tasks;
    tasks.reserve(opts.memory_objects.size() + opts.input_files.size() * 16);

    for (const auto& mo : opts.memory_objects) {
        tasks.push_back({mo.name, mo.whole_archive, mo.whole_archive ? -1 : mo.group_id,
                         mo.data, mo.dev_data, mo.size, mo.view, mo.immutable_id, mo.is_transient});
    }

    for (const auto& inf : opts.input_files) {
        auto mf = std::make_unique<MappedFile>();
        if (!mf->open_ro(inf.path, err)) return false;
        bool is_ar = (mf->size >= 8) &&
            (std::memcmp(mf->data, "!<arch>\n", 8) == 0 || std::memcmp(mf->data, "!<thin>\n", 8) == 0);
        if (is_ar) {
            std::vector<ArchiveMemberRef> members;
            if (!load_gnu_archive(*mf, inf.path, members, err)) return false;
            for (auto& m : members) {
                tasks.push_back({std::move(m.path_or_name), inf.whole_archive, inf.whole_archive ? -1 : inf.group_id, m.inline_data, nullptr, m.inline_size});
            }
            owned_files.push_back(std::move(mf));
        } else {
            const uint8_t* d = mf->data;
            size_t sz = mf->size;
            owned_files.push_back(std::move(mf));
            tasks.push_back({inf.path, true, -1, d, nullptr, sz});
        }
    }

    // Open+mmap thin-archive external files with low mmap_lock contention (2 threads), then parse on full thread pool!
    std::vector<std::unique_ptr<MappedFile>> member_mmaps(tasks.size());
    std::vector<ParsedObj> objs(tasks.size());
    bool any_disk_mmap = false;
    for (size_t i = 0; i < tasks.size(); ++i) {
        objs[i].name = tasks[i].path;
        objs[i].included = tasks[i].whole_archive;
        objs[i].archive_group = tasks[i].group_id;
        objs[i].dev_data = tasks[i].dev_data;
        if (tasks[i].view) {
            objs[i].data = tasks[i].inline_data;
            objs[i].size = tasks[i].inline_size;
        } else if (tasks[i].inline_data) {
            objs[i].data = tasks[i].inline_data;
            objs[i].size = tasks[i].inline_size;
        } else {
            any_disk_mmap = true;
        }
    }
    if (any_disk_mmap) {
        for (size_t i = 0; i < tasks.size(); ++i) {
            if (tasks[i].view || tasks[i].inline_data) continue;
            auto mf = std::make_unique<MappedFile>();
            if (!mf->open_ro(tasks[i].path, err)) return false;
            objs[i].data = mf->data;
            objs[i].size = mf->size;
            member_mmaps[i] = std::move(mf);
        }
    }
    res.timings.mmap_ms = ms_since(t0);
    t0 = Clock::now();

    std::atomic<bool> parse_failed{false};
    std::string parse_err;

    struct CachedParsedMeta {
        uintptr_t data_addr = 0;
        size_t    size = 0;
        bool      collect_ksym = false;
        bool      collect_debug = false;
        bool      has_debug_secs = false;
        uint64_t  immutable_id = 0;
        uint64_t  sig_lo = 0;
        uint64_t  sig_hi = 0;
        const elf64::Shdr* shdrs = nullptr;
        uint32_t shnum = 0;
        const char* shstrtab = nullptr;
        size_t shstrtab_sz = 0;
        const elf64::Sym* syms = nullptr;
        uint32_t nsyms = 0;
        uint32_t sym_sh_info = 0;
        const char* strtab = nullptr;
        size_t strtab_sz = 0;
        std::vector<ObjDefSym> global_defs;
        std::vector<ObjKsymCand> ksym_cands;
        std::vector<ObjRela> relas;
        std::vector<ObjRela> debug_relas;
        std::vector<uint32_t> ref_global_sym_indices;
    };
    struct ParsedMetaShard {
        std::mutex mtx;
        std::unordered_map<uint64_t, std::shared_ptr<const CachedParsedMeta>> map;
    };
    static ParsedMetaShard s_parse_shards[32];

    auto full_hash_elf_128 = [](const uint8_t* p, size_t sz, uint64_t& lo, uint64_t& hi) {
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
            std::memcpy(&v0, p + k,       8u);
            std::memcpy(&v1, p + k + 8u,  8u);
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
    };

    const bool collect_debug = !opts.strip_debug && !opts.strip_all && opts.compact_skip_section.empty();
    const bool use_parse_cache = (std::getenv("GPUCC_NO_KLINK_PARSE_CACHE") == nullptr);
    const bool tr_g = (std::getenv("GPUCC_TRACE_G") != nullptr);
    std::atomic<uint64_t> g_b4_hash_objs{0}, g_b4_hash_bytes{0}, g_b4_hits{0}, g_b4_misses{0};
    std::atomic<uint64_t> g_b4_view_objs{0}, g_b4_imm_hits{0}, g_b4_transient_objs{0}, g_b4_verified_views{0};
    std::atomic<uint64_t> g_b4_parsed_bytes{0}, g_b4_hash_ns{0}, g_b4_parse_ns{0}, g_b4_cache_store_ns{0};
    std::atomic<uint64_t> g_b4_progbits_bytes{0}, g_b4_meta_bytes{0};
    auto t_b4_0 = Clock::now();
    parallel_for(tasks.size(), opts.num_threads, [&](size_t b, size_t e, int) {
        for (size_t i = b; i < e; ++i) {
            if (parse_failed.load(std::memory_order_relaxed)) return;
            ParsedObj& o = objs[i];

            // Fast Path 1: Direct VramObjView ingestion (0 hash, 0 ELF64 parse, 0 slab D2H!)
            if (tasks[i].view != nullptr) {
                std::string lerr;
                if (tasks[i].inline_data != nullptr && tasks[i].inline_size > 0u) {
                    // Stage 2 differential verification mode: compare VramObjView vs ELF64 bit-for-bit!
                    if (!verify_vram_view_against_elf64(
                            *tasks[i].view, tasks[i].inline_data, tasks[i].inline_size, o.name, true, lerr)) {
                        if (!parse_failed.exchange(true)) parse_err = lerr;
                        return;
                    }
                    g_b4_verified_views.fetch_add(1, std::memory_order_relaxed);
                }
                auto tp0 = tr_g ? Clock::now() : Clock::time_point{};
                if (!ingest_vram_view(o, *tasks[i].view, opts.enable_kallsyms, lerr)) {
                    if (!parse_failed.exchange(true)) parse_err = lerr;
                    return;
                }
                if (tr_g) {
                    g_b4_parse_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - tp0).count(), std::memory_order_relaxed);
                    g_b4_view_objs.fetch_add(1, std::memory_order_relaxed);
                }
                continue;
            }

            // Fast Path 2: Validated immutable cached object (O(1) lookup by immutable_id, 0 bytes hashed!)
            const bool has_imm_id = use_parse_cache && (tasks[i].immutable_id != 0u) && (o.data != nullptr) && (o.size >= 64u);
            const bool can_cache  = use_parse_cache && !tasks[i].is_transient && (tasks[i].inline_data != nullptr) && (o.data != nullptr) && (o.size >= 64u);
            uint64_t key = 0, slo = 0, shi = 0;
            size_t shard_idx = 0;
            if (has_imm_id) {
                uintptr_t addr = reinterpret_cast<uintptr_t>(o.data);
                key = (tasks[i].immutable_id * 0x9e3779b97f4a7c15ULL) ^
                      (opts.enable_kallsyms ? 0x5A5A5A5AULL : 0ULL) ^
                      (collect_debug ? 0xA5A5A5A5ULL : 0ULL);
                shard_idx = (size_t)((key >> 4) & 31u);
                std::shared_ptr<const CachedParsedMeta> hit;
                {
                    std::lock_guard<std::mutex> lk(s_parse_shards[shard_idx].mtx);
                    auto it = s_parse_shards[shard_idx].map.find(key);
                    if (it != s_parse_shards[shard_idx].map.end() &&
                        it->second->immutable_id == tasks[i].immutable_id &&
                        it->second->data_addr == addr &&
                        it->second->size == o.size &&
                        it->second->collect_ksym == opts.enable_kallsyms &&
                        it->second->collect_debug == collect_debug) {
                        hit = it->second;
                    }
                }
                if (hit) {
                    if (tr_g) {
                        g_b4_hits.fetch_add(1, std::memory_order_relaxed);
                        g_b4_imm_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                    o.shdrs                  = hit->shdrs;
                    o.shnum                  = hit->shnum;
                    o.shstrtab               = hit->shstrtab;
                    o.shstrtab_sz            = hit->shstrtab_sz;
                    o.syms                   = hit->syms;
                    o.nsyms                  = hit->nsyms;
                    o.sym_sh_info            = hit->sym_sh_info;
                    o.strtab                 = hit->strtab;
                    o.strtab_sz              = hit->strtab_sz;
                    o.global_defs            = hit->global_defs;
                    o.ksym_cands             = hit->ksym_cands;
                    o.relas                  = hit->relas;
                    o.debug_relas            = hit->debug_relas;
                    o.ref_global_sym_indices = hit->ref_global_sym_indices;
                    o.has_debug_secs         = hit->has_debug_secs;
                    continue;
                }
                if (tr_g) g_b4_misses.fetch_add(1, std::memory_order_relaxed);
            } else if (can_cache) {
                auto th0 = tr_g ? Clock::now() : Clock::time_point{};
                full_hash_elf_128(o.data, o.size, slo, shi);
                if (tr_g) {
                    g_b4_hash_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - th0).count(), std::memory_order_relaxed);
                    g_b4_hash_objs.fetch_add(1, std::memory_order_relaxed);
                    g_b4_hash_bytes.fetch_add(o.size, std::memory_order_relaxed);
                }
                uintptr_t addr = reinterpret_cast<uintptr_t>(o.data);
                key = slo ^ (uint64_t)addr ^ (opts.enable_kallsyms ? 0xA5A5A5A5ULL : 0ULL) ^
                      (collect_debug ? 0x5A5A5A5AULL : 0ULL);
                shard_idx = (size_t)((key >> 4) & 31u);
                std::shared_ptr<const CachedParsedMeta> hit;
                {
                    std::lock_guard<std::mutex> lk(s_parse_shards[shard_idx].mtx);
                    auto it = s_parse_shards[shard_idx].map.find(key);
                    if (it != s_parse_shards[shard_idx].map.end() &&
                        it->second->immutable_id == 0u &&
                        it->second->data_addr == addr &&
                        it->second->size == o.size &&
                        it->second->collect_ksym == opts.enable_kallsyms &&
                        it->second->collect_debug == collect_debug &&
                        it->second->sig_lo == slo &&
                        it->second->sig_hi == shi) {
                        hit = it->second;
                    }
                }
                if (hit) {
                    if (tr_g) g_b4_hits.fetch_add(1, std::memory_order_relaxed);
                    o.shdrs                  = hit->shdrs;
                    o.shnum                  = hit->shnum;
                    o.shstrtab               = hit->shstrtab;
                    o.shstrtab_sz            = hit->shstrtab_sz;
                    o.syms                   = hit->syms;
                    o.nsyms                  = hit->nsyms;
                    o.sym_sh_info            = hit->sym_sh_info;
                    o.strtab                 = hit->strtab;
                    o.strtab_sz              = hit->strtab_sz;
                    o.global_defs            = hit->global_defs;
                    o.ksym_cands             = hit->ksym_cands;
                    o.relas                  = hit->relas;
                    o.debug_relas            = hit->debug_relas;
                    o.ref_global_sym_indices = hit->ref_global_sym_indices;
                    o.has_debug_secs         = hit->has_debug_secs;
                    continue;
                }
                if (tr_g) g_b4_misses.fetch_add(1, std::memory_order_relaxed);
            } else if (tasks[i].is_transient && tr_g) {
                g_b4_transient_objs.fetch_add(1, std::memory_order_relaxed);
            }
            auto tp0 = tr_g ? Clock::now() : Clock::time_point{};
            std::string lerr;
            if (!parse_elf_object(o, opts.enable_kallsyms, collect_debug, lerr)) {
                if (!parse_failed.exchange(true)) parse_err = lerr;
                return;
            }
            if (tr_g) {
                g_b4_parse_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - tp0).count(), std::memory_order_relaxed);
                g_b4_parsed_bytes.fetch_add(o.size, std::memory_order_relaxed);
                uint64_t pb = 0;
                for (uint32_t si = 1; si < o.shnum; ++si) {
                    const auto& sh = o.shdrs[si];
                    if ((sh.sh_flags & elf64::SHF_ALLOC) && sh.sh_type != elf64::SHT_NOBITS) pb += sh.sh_size;
                }
                g_b4_progbits_bytes.fetch_add(pb, std::memory_order_relaxed);
                g_b4_meta_bytes.fetch_add(o.size > pb ? (o.size - pb) : 0, std::memory_order_relaxed);
            }
            if (has_imm_id || can_cache) {
                auto ts0 = tr_g ? Clock::now() : Clock::time_point{};
                auto cm = std::make_shared<CachedParsedMeta>();
                cm->data_addr              = reinterpret_cast<uintptr_t>(o.data);
                cm->size                   = o.size;
                cm->collect_ksym           = opts.enable_kallsyms;
                cm->collect_debug          = collect_debug;
                cm->has_debug_secs         = o.has_debug_secs;
                cm->immutable_id           = has_imm_id ? tasks[i].immutable_id : 0u;
                cm->sig_lo                 = slo;
                cm->sig_hi                 = shi;
                cm->shdrs                  = o.shdrs;
                cm->shnum                  = o.shnum;
                cm->shstrtab               = o.shstrtab;
                cm->shstrtab_sz            = o.shstrtab_sz;
                cm->syms                   = o.syms;
                cm->nsyms                  = o.nsyms;
                cm->sym_sh_info            = o.sym_sh_info;
                cm->strtab                 = o.strtab;
                cm->strtab_sz              = o.strtab_sz;
                cm->global_defs            = o.global_defs;
                cm->ksym_cands             = o.ksym_cands;
                cm->relas                  = o.relas;
                cm->debug_relas            = o.debug_relas;
                cm->ref_global_sym_indices = o.ref_global_sym_indices;
                std::lock_guard<std::mutex> lk(s_parse_shards[shard_idx].mtx);
                if (s_parse_shards[shard_idx].map.size() >= 512u) {
                    s_parse_shards[shard_idx].map.clear();
                }
                s_parse_shards[shard_idx].map[key] = std::move(cm);
                if (tr_g) {
                    g_b4_cache_store_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - ts0).count(), std::memory_order_relaxed);
                }
            }
        }
    });
    if (parse_failed.load()) { err = parse_err; return false; }
    if (g_b4_verified_views.load() > 0 && (tr_g || gpucc_views_verify_enabled())) {
        fprintf(stderr, "[VIEWS-VERIFY] PASSED %llu/%llu pure-GPU VramObjViews with ZERO mismatches vs ELF64!\n",
                (unsigned long long)g_b4_verified_views.load(),
                (unsigned long long)g_b4_verified_views.load());
        fflush(stderr);
    }
    double b4_par_wall_ms = tr_g ? ms_since(t_b4_0) : 0.0;
    auto t_b4_sym0 = tr_g ? Clock::now() : Clock::time_point{};

    // 3. Build Global Symbol Table using FlatSymMap + Lazy Archive Extraction
    FlatSymMap sym_map;
    sym_map.init(32768);
    std::vector<GlobalSym> gsyms;
    gsyms.reserve(32768);

    auto insert_obj_defs = [&](int32_t oi) {
        const auto& o = objs[oi];
        for (const auto& d : o.global_defs) {
            uint32_t* slot = sym_map.insert_or_get(d.name);
            if (*slot == FlatSymMap::kEmpty) {
                uint32_t gid = (uint32_t)gsyms.size();
                GlobalSym gs;
                gs.name = d.name;
                gs.obj_idx = oi;
                gs.sec_off = d.value;
                gs.size = d.size;
                gs.bind = d.bind;
                gs.type = d.type;
                gs.is_abs = (d.shndx == SHN_ABS_VAL);
                gs.is_common = (d.shndx == SHN_COMMON_VAL);
                if (!gs.is_abs && !gs.is_common) gs.in_sec_idx = (int32_t)d.shndx;
                gsyms.push_back(gs);
                *slot = gid;
            } else {
                GlobalSym& ex = gsyms[*slot];
                bool new_strong = (d.bind == elf64::STB_GLOBAL && d.shndx != SHN_COMMON_VAL);
                bool old_weak_or_common = (ex.bind == elf64::STB_WEAK || ex.is_common);
                if (new_strong && old_weak_or_common) {
                    ex.obj_idx = oi;
                    ex.sec_off = d.value;
                    ex.size = d.size;
                    ex.bind = d.bind;
                    ex.type = d.type;
                    ex.is_abs = (d.shndx == SHN_ABS_VAL);
                    ex.is_common = (d.shndx == SHN_COMMON_VAL);
                    ex.in_sec_idx = (!ex.is_abs && !ex.is_common) ? (int32_t)d.shndx : -1;
                } else if (ex.is_common && d.shndx == SHN_COMMON_VAL) {
                    if (d.size > ex.size) ex.size = d.size;
                    if (d.value > ex.sec_off) ex.sec_off = d.value;
                }
            }
        }
    };

    std::unordered_map<std::string_view, std::vector<int32_t>> ar_def_index;
    bool has_lazy_archives = false;
    for (int32_t oi = 0; oi < (int32_t)objs.size(); ++oi) {
        if (objs[oi].included) {
            insert_obj_defs(oi);
        } else {
            has_lazy_archives = true;
            for (const auto& d : objs[oi].global_defs) {
                ar_def_index[d.name].push_back(oi);
            }
        }
    }

    if (has_lazy_archives) {
        std::vector<std::string_view> undef_queue;
        undef_queue.reserve(4096);
        auto push_obj_undefs = [&](int32_t oi) {
            const auto& o = objs[oi];
            for (uint32_t rsym : o.ref_global_sym_indices) {
                if (o.view) {
                    const auto& s = o.view->syms[rsym];
                    if (s.shndx != 0u || s.name_len == 0u || s.name_off >= o.view->strtab_sz) continue;
                    std::string_view sv(o.view->strtab + s.name_off, s.name_len);
                    if (sym_map.find(sv) == FlatSymMap::kEmpty) undef_queue.push_back(sv);
                } else {
                    const auto& s = o.syms[rsym];
                    if (s.st_shndx != 0) continue;
                    uint32_t soff = s.st_name;
                    if (soff == 0 || soff >= o.strtab_sz) continue;
                    const char* nm = o.strtab + soff;
                    std::string_view sv(nm, std::strlen(nm));
                    if (sym_map.find(sv) == FlatSymMap::kEmpty) undef_queue.push_back(sv);
                }
            }
        };
        for (int32_t oi = 0; oi < (int32_t)objs.size(); ++oi) {
            if (objs[oi].included) push_obj_undefs(oi);
        }
        size_t qpos = 0;
        while (qpos < undef_queue.size()) {
            std::string_view u = undef_queue[qpos++];
            if (sym_map.find(u) != FlatSymMap::kEmpty) continue;
            auto it = ar_def_index.find(u);
            if (it == ar_def_index.end()) continue;
            for (int32_t cand_oi : it->second) {
                if (!objs[cand_oi].included) {
                    objs[cand_oi].included = true;
                    insert_obj_defs(cand_oi);
                    push_obj_undefs(cand_oi);
                    break;
                }
            }
        }
    }

    res.timings.parse_ms = ms_since(t0);
    if (tr_g) {
        double sym_wall_ms = ms_since(t_b4_sym0);
        fprintf(stderr,
            "[TRACE-G-B4] objs=%zu views=%llu imm_hits=%llu trans=%llu hashed=%llu(%lluB) hits=%llu misses=%llu parsed_B=%llu (progbits=%lluB meta=%lluB) | par_wall=%.3fms (cpu_sum: hash=%.2fms parse=%.2fms store=%.2fms) | gsym_wall=%.3fms | parse_total=%.3fms\n",
            tasks.size(),
            (unsigned long long)g_b4_view_objs.load(),
            (unsigned long long)g_b4_imm_hits.load(),
            (unsigned long long)g_b4_transient_objs.load(),
            (unsigned long long)g_b4_hash_objs.load(), (unsigned long long)g_b4_hash_bytes.load(),
            (unsigned long long)g_b4_hits.load(), (unsigned long long)g_b4_misses.load(),
            (unsigned long long)g_b4_parsed_bytes.load(),
            (unsigned long long)g_b4_progbits_bytes.load(), (unsigned long long)g_b4_meta_bytes.load(),
            b4_par_wall_ms,
            g_b4_hash_ns.load() / 1e6, g_b4_parse_ns.load() / 1e6, g_b4_cache_store_ns.load() / 1e6,
            sym_wall_ms, res.timings.parse_ms);
        fflush(stderr);
    }
    t0 = Clock::now();

    // 4. Collect all SHF_ALLOC input sections from included objects
    std::vector<InputSec> in_secs;
    in_secs.reserve(16384);
    uint32_t included_obj_count = 0;

    std::vector<uint8_t> build_id_bytes;
    bool has_input_build_id = false;
    size_t total_r_hint = 0;
    for (int32_t oi = 0; oi < (int32_t)objs.size(); ++oi) {
        if (!objs[oi].included) continue;
        ++included_obj_count;
        total_r_hint += objs[oi].rela_count();
        if (opts.build_id_sha1 && !has_input_build_id) {
            if (objs[oi].view) {
                const VramObjView& v = *objs[oi].view;
                for (uint32_t si = 1; si < v.num_secs; ++si) {
                    const auto& sc = v.secs[si];
                    if (!(sc.sh_flags & elf64::SHF_ALLOC)) continue;
                    if (sc.name_len == 18 && std::memcmp(v.shstrtab + sc.name_off, ".note.gnu.build-id", 18) == 0) {
                        has_input_build_id = true;
                        break;
                    }
                }
            } else {
                for (uint32_t si = 1; si < objs[oi].shnum; ++si) {
                    const auto& sh = objs[oi].shdrs[si];
                    if (!(sh.sh_flags & elf64::SHF_ALLOC)) continue;
                    if (std::strcmp(objs[oi].shstrtab + sh.sh_name, ".note.gnu.build-id") == 0) {
                        has_input_build_id = true;
                        break;
                    }
                }
            }
        }
    }
    if (opts.build_id_sha1 && !has_input_build_id) {
        build_id_bytes = make_build_id_note(included_obj_count, total_r_hint, 0x6126ULL);
        InputSec bs;
        bs.obj_idx = -1;
        bs.name = ".note.gnu.build-id";
        bs.sh_type = SHT_NOTE_VAL;
        bs.sh_flags = elf64::SHF_ALLOC;
        bs.size = build_id_bytes.size();
        bs.align = 4;
        bs.src_data = build_id_bytes.data();
        in_secs.push_back(bs);
    }

    bool any_debug_insec = false;
    for (int32_t oi = 0; oi < (int32_t)objs.size(); ++oi) {
        if (!objs[oi].included) continue;
        auto& o = objs[oi];
        o.sec_to_insec.assign(o.shnum, -1);
        if (o.view) {
            const VramObjView& v = *o.view;
            for (uint32_t si = 1; si < v.num_secs; ++si) {
                const auto& sc = v.secs[si];
                if (!(sc.sh_flags & elf64::SHF_ALLOC)) continue;
                int32_t idx = (int32_t)in_secs.size();
                o.sec_to_insec[si] = idx;
                InputSec is;
                is.obj_idx      = oi;
                is.sec_idx      = si;
                is.name         = std::string_view(v.shstrtab + sc.name_off, sc.name_len);
                is.sh_type      = sc.sh_type;
                is.sh_flags     = sc.sh_flags;
                is.size         = sc.sh_size;
                is.align        = sc.sh_align ? sc.sh_align : 1;
                is.src_data     = nullptr;
                is.dev_src_data = (sc.sh_type != elf64::SHT_NOBITS && sc.sh_size > 0) ? sc.d_ptr : nullptr;
                in_secs.push_back(is);
            }
        } else {
            for (uint32_t si = 1; si < o.shnum; ++si) {
                const auto& sh = o.shdrs[si];
                bool is_alloc = (sh.sh_flags & elf64::SHF_ALLOC) != 0;
                if (!is_alloc) {
                    if (!collect_debug || !o.has_debug_secs || !is_debug_progbits(o, si)) continue;
                }
                const char* sn = (o.shstrtab && sh.sh_name < o.shstrtab_sz) ? (o.shstrtab + sh.sh_name) : "";
                int32_t idx = (int32_t)in_secs.size();
                o.sec_to_insec[si] = idx;
                InputSec is;
                is.obj_idx = oi;
                is.sec_idx = si;
                is.name = std::string_view(sn);
                is.sh_type = is_alloc ? sh.sh_type : elf64::SHT_PROGBITS;
                is.sh_flags = is_alloc ? sh.sh_flags : 0ULL;
                is.size = sh.sh_size;
                if (is_alloc) {
                    is.align = sh.sh_addralign ? sh.sh_addralign : 1;
                } else {
                    is.align = (std::strcmp(sn, ".debug_frame") == 0 && sh.sh_addralign > 0) ? sh.sh_addralign : 1ULL;
                    any_debug_insec = true;
                }
                is.src_data = (sh.sh_type != elf64::SHT_NOBITS && sh.sh_size > 0) ? (o.data + sh.sh_offset) : nullptr;
                is.dev_src_data = (o.dev_data && sh.sh_type != elf64::SHT_NOBITS && sh.sh_size > 0) ? (o.dev_data + sh.sh_offset) : nullptr;
                in_secs.push_back(is);
            }
        }
    }

    // COMMON synthesis
    uint64_t common_total = 0;
    uint64_t common_max_align = 1;
    int32_t common_insec_idx = -1;
    for (auto& gs : gsyms) {
        if (!gs.is_common) continue;
        uint64_t al = gs.sec_off ? gs.sec_off : 1;
        if (al > common_max_align) common_max_align = al;
        common_total = align_up(common_total, al);
        gs.sec_off = common_total;
        common_total += gs.size;
    }
    if (common_total > 0) {
        common_insec_idx = (int32_t)in_secs.size();
        InputSec cs;
        cs.obj_idx = -1;
        cs.name = "COMMON";
        cs.sh_type = elf64::SHT_NOBITS;
        cs.sh_flags = elf64::SHF_ALLOC | elf64::SHF_WRITE;
        cs.size = common_total;
        cs.align = common_max_align;
        in_secs.push_back(cs);
    }

    for (auto& gs : gsyms) {
        if (gs.is_common) {
            gs.in_sec_idx = common_insec_idx;
        } else if (!gs.is_abs && !gs.is_script && gs.obj_idx >= 0 && gs.in_sec_idx >= 0) {
            const auto& o = objs[gs.obj_idx];
            gs.in_sec_idx = ((uint32_t)gs.in_sec_idx < o.sec_to_insec.size()) ? o.sec_to_insec[gs.in_sec_idx] : -1;
        }
    }

    // 5. Match input sections against SECTIONS rules
    struct SpecMatchSlot {
        size_t stmt_idx;
        size_t cmd_idx;
        bool is_discard;
        bool sort_by_name;
        const std::vector<std::string>* pats;
        std::vector<int32_t> matched_insecs;
    };
    std::vector<SpecMatchSlot> slots;
    std::unordered_map<uint64_t, size_t> slot_lookup;

    for (size_t si = 0; si < script.sec_stmts.size(); ++si) {
        const auto& st = script.sec_stmts[si];
        if (st.kind != SecStmtKind::OutSec) continue;
        for (size_t ci = 0; ci < st.out_sec.cmds.size(); ++ci) {
            const auto& cmd = st.out_sec.cmds[ci];
            if (cmd.kind != OutSecCmdKind::InputSpec) continue;
            size_t slot_id = slots.size();
            slot_lookup[((uint64_t)si << 32) | (uint64_t)ci] = slot_id;
            slots.push_back({si, ci, st.out_sec.is_discard, cmd.input.sort_by_name, &cmd.input.sec_pats, {}});
        }
    }

    FlatSymMap name_to_slot;
    name_to_slot.init(256);
    auto find_matching_slot = [&](std::string_view sname) -> int32_t {
        uint32_t* p = name_to_slot.insert_or_get(sname);
        if (*p != FlatSymMap::kEmpty) return (int32_t)*p - 1;
        int32_t found = -1;
        for (size_t k = 0; k < slots.size(); ++k) {
            for (const auto& pat : *slots[k].pats) {
                if (match_wildcard(pat.c_str(), sname.data())) {
                    found = (int32_t)k;
                    break;
                }
            }
            if (found >= 0) break;
        }
        *p = (uint32_t)(found + 1);
        return found;
    };

    std::vector<int32_t> orphan_insecs;
    for (int32_t ii = 0; ii < (int32_t)in_secs.size(); ++ii) {
        int32_t sl = find_matching_slot(in_secs[ii].name);
        if (sl >= 0) {
            if (slots[sl].is_discard) in_secs[ii].discarded = true;
            else slots[sl].matched_insecs.push_back(ii);
        } else {
            orphan_insecs.push_back(ii);
        }
    }

    for (auto& sl : slots) {
        if (sl.sort_by_name && sl.matched_insecs.size() > 1) {
            std::stable_sort(sl.matched_insecs.begin(), sl.matched_insecs.end(), [&](int32_t a, int32_t b) {
                return in_secs[a].name < in_secs[b].name;
            });
        }
    }

    std::vector<std::string_view> insec_out_name(in_secs.size());
    for (const auto& sl : slots) {
        if (sl.is_discard) continue;
        std::string_view oname = script.sec_stmts[sl.stmt_idx].out_sec.name;
        for (int32_t ii : sl.matched_insecs) insec_out_name[ii] = oname;
    }

    // 6. Single-Pass Kallsyms Reservation (BEFORE final layout!)
    bool do_kallsyms = opts.enable_kallsyms;
    bool abs_percpu = false;
    if (opts.kallsyms_absolute_percpu == TriState::On) {
        abs_percpu = true;
    } else if (opts.kallsyms_absolute_percpu == TriState::Auto) {
        for (const auto& st : script.sec_stmts) {
            if (st.kind == SecStmtKind::OutSec && st.out_sec.name == ".data..percpu" && st.out_sec.vma_expr) {
                LdsEvalEnv dummy;
                if (eval_lds_expr(st.out_sec.vma_expr.get(), dummy).val == 0) abs_percpu = true;
            }
        }
    }

    if (do_kallsyms) {
        bool any_ksym_ref = false;
        for (const auto& o : objs) {
            if (!o.included) continue;
            for (uint32_t rsym : o.ref_global_sym_indices) {
                uint32_t soff = o.view ? o.view->syms[rsym].name_off : o.syms[rsym].st_name;
                if (soff < o.strtab_sz && std::strncmp(o.strtab + soff, "kallsyms_", 9) == 0) {
                    any_ksym_ref = true;
                    break;
                }
            }
            if (any_ksym_ref) break;
        }
        if (!any_ksym_ref) do_kallsyms = false;
    }

    KallsymsLayout ks_layout{};
    int32_t ks_insec_idx = -1;
    struct PendingObjKsym {
        int32_t in_sec_idx;
        uint64_t sec_off;
        uint32_t name_off;
        uint16_t name_len;
        uint8_t  bind;
        bool     is_provide;
    };
    std::vector<PendingObjKsym> pending_obj_ksyms;
    char* ks_blob_ptr = nullptr;
    size_t ks_blob_used = 0;
    size_t ks_blob_cap = 0;

    if (do_kallsyms) {
        auto in_text_or_init = [](std::string_view oname) {
            return oname == ".text" || oname == ".init.text";
        };
        auto is_start_stop = [](std::string_view nm) {
            return (nm.size() >= 8 && std::memcmp(nm.data(), "__start_", 8) == 0) ||
                   (nm.size() >= 7 && std::memcmp(nm.data(), "__stop_", 7) == 0);
        };

        std::vector<uint32_t> obj_kcnt(objs.size() + 1, 0);
        std::vector<uint32_t> obj_bbytes(objs.size() + 1, 0);
        std::vector<uint32_t> obj_ebytes(objs.size() + 1, 0);

        parallel_for(objs.size(), opts.num_threads, [&](size_t b, size_t e, int) {
            for (size_t oi = b; oi < e; ++oi) {
                if (!objs[oi].included) continue;
                const auto& o = objs[oi];
                uint32_t kc = 0, bb = 0, eb = 0;
                for (const auto& c : o.ksym_cands) {
                    int32_t ii = (c.shndx < o.sec_to_insec.size()) ? o.sec_to_insec[c.shndx] : -1;
                    if (ii < 0 || in_secs[ii].discarded) continue;
                    if (!opts.kallsyms_all_symbols && !in_text_or_init(insec_out_name[ii]) && !is_start_stop(c.name))
                        continue;
                    ++kc;
                    bb += (uint32_t)c.name.size() + 1u;
                    uint32_t L = (uint32_t)c.name.size() + 1u;
                    eb += (L <= 0x7Fu ? 1u : 2u) + L;
                }
                obj_kcnt[oi + 1] = kc;
                obj_bbytes[oi + 1] = bb;
                obj_ebytes[oi + 1] = eb;
            }
        });
        for (size_t i = 0; i < objs.size(); ++i) {
            obj_kcnt[i + 1] += obj_kcnt[i];
            obj_bbytes[i + 1] += obj_bbytes[i];
            obj_ebytes[i + 1] += obj_ebytes[i];
        }

        uint32_t total_k = obj_kcnt.back();
        uint32_t total_blob = obj_bbytes.back();
        uint32_t total_enc_bytes = obj_ebytes.back();
        uint32_t script_sym_headroom = 512;
        uint32_t script_bytes_headroom = 512 * 48;

        pending_obj_ksyms.resize(total_k);
        ks_blob_cap = (size_t)total_blob + script_bytes_headroom + 4096;
        ks_blob_ptr = pool.h_ks_blob.ensure<char>(ks_blob_cap);
        ks_blob_used = total_blob;

        parallel_for(objs.size(), opts.num_threads, [&](size_t b, size_t e, int) {
            for (size_t oi = b; oi < e; ++oi) {
                if (!objs[oi].included || obj_kcnt[oi] == obj_kcnt[oi + 1]) continue;
                const auto& o = objs[oi];
                uint32_t kpos = obj_kcnt[oi];
                uint32_t bpos = obj_bbytes[oi];
                for (const auto& c : o.ksym_cands) {
                    int32_t ii = (c.shndx < o.sec_to_insec.size()) ? o.sec_to_insec[c.shndx] : -1;
                    if (ii < 0 || in_secs[ii].discarded) continue;
                    if (!opts.kallsyms_all_symbols && !in_text_or_init(insec_out_name[ii]) && !is_start_stop(c.name))
                        continue;
                    std::memcpy(ks_blob_ptr + bpos, c.name.data(), c.name.size());
                    ks_blob_ptr[bpos + c.name.size()] = '\0';
                    pending_obj_ksyms[kpos++] = {
                        ii, c.value, bpos, (uint16_t)c.name.size(), c.bind,
                        kallsyms_may_be_provide_symbol(c.name.data(), c.name.size())
                    };
                    bpos += (uint32_t)c.name.size() + 1u;
                }
            }
        });

        ks_layout = compute_kallsyms_layout(total_k + script_sym_headroom, total_enc_bytes + script_bytes_headroom);

        ks_insec_idx = (int32_t)in_secs.size();
        InputSec ks_sec;
        ks_sec.obj_idx = -1;
        ks_sec.name = ".rodata.kallsyms";
        ks_sec.sh_type = elf64::SHT_PROGBITS;
        ks_sec.sh_flags = elf64::SHF_ALLOC;
        ks_sec.size = ks_layout.total_size;
        ks_sec.align = 8;
        ks_sec.src_data = nullptr;
        in_secs.push_back(ks_sec);

        int32_t ks_slot = find_matching_slot(".rodata.kallsyms");
        if (ks_slot >= 0 && !slots[ks_slot].is_discard) slots[ks_slot].matched_insecs.push_back(ks_insec_idx);
        else orphan_insecs.push_back(ks_insec_idx);

        auto add_ksym_global = [&](const char* nm, uint32_t off, uint64_t sz) {
            std::string_view sv(nm);
            uint32_t* slot = sym_map.insert_or_get(sv);
            uint32_t gid;
            if (*slot != FlatSymMap::kEmpty) {
                gid = *slot;
            } else {
                gid = (uint32_t)gsyms.size();
                gsyms.push_back({});
                gsyms[gid].name = sv;
                *slot = gid;
            }
            GlobalSym& g = gsyms[gid];
            g.obj_idx = -1; g.in_sec_idx = ks_insec_idx; g.sec_off = off; g.size = sz;
            g.bind = elf64::STB_GLOBAL; g.type = elf64::STT_OBJECT;
            g.is_abs = false; g.is_common = false; g.is_script = false;
        };
        add_ksym_global("kallsyms_num_syms",      ks_layout.off_num_syms,      4);
        add_ksym_global("kallsyms_names",         ks_layout.off_names,         ks_layout.reserved_names_bytes);
        add_ksym_global("kallsyms_markers",       ks_layout.off_markers,       ((ks_layout.reserved_num_syms + 255) / 256) * 4);
        add_ksym_global("kallsyms_token_table",   ks_layout.off_token_table,   511);
        add_ksym_global("kallsyms_token_index",   ks_layout.off_token_index,   512);
        add_ksym_global("kallsyms_offsets",       ks_layout.off_offsets,       ks_layout.reserved_num_syms * 4);
        add_ksym_global("kallsyms_relative_base", ks_layout.off_relative_base, 8);
        add_ksym_global("kallsyms_seqs_of_names", ks_layout.off_seqs_of_names, ks_layout.reserved_num_syms * 3);
    }

    // 7. Phase A Layout Walk over SECTIONS
    std::vector<OutSec> out_secs;
    out_secs.reserve(script.sec_stmts.size() + 16);
    std::unordered_map<std::string, int32_t> outsec_by_name;

    struct ScriptSymVal {
        uint64_t val = 0;
        bool is_abs = false;
        int32_t out_sec_idx = -1;
        bool is_provide = false;
    };
    std::unordered_map<std::string, ScriptSymVal> script_syms;

    struct DeferredAssign {
        const LdsAssign* assign;
        uint64_t saved_dot;
        int32_t saved_out_sec;
    };
    std::vector<DeferredAssign> deferred_assigns;
    std::vector<const LdsExpr*> deferred_asserts;

    for (const auto& a : script.pre_assigns) deferred_assigns.push_back({&a, 0, -1});

    LdsEvalEnv env;
    env.dot = 0;
    env.max_page_size = opts.max_page_size;
    env.common_page_size = 0x1000;
    env.lookup_sym = [&](const std::string& nm, uint64_t& val, bool& is_abs, int32_t& sidx) -> bool {
        auto it = script_syms.find(nm);
        if (it != script_syms.end()) {
            val = it->second.val; is_abs = it->second.is_abs; sidx = it->second.out_sec_idx;
            return true;
        }
        return false;
    };
    env.is_defined = [&](const std::string& nm) -> bool {
        return script_syms.find(nm) != script_syms.end() || sym_map.find(nm) != FlatSymMap::kEmpty;
    };
    env.lookup_sec = [&](const std::string& nm, uint64_t& vma, uint64_t& lma, uint64_t& sz) -> bool {
        auto it = outsec_by_name.find(nm);
        if (it == outsec_by_name.end()) return false;
        const OutSec& os = out_secs[it->second];
        vma = os.vma; lma = os.lma; sz = os.size;
        return true;
    };

    std::vector<std::string> active_phdrs;
    uint64_t last_lma_delta = 0;

    auto apply_assign = [&](const LdsAssign& a, int32_t cur_osec) {
        if (a.name == ".") {
            EvalVal ev = eval_lds_expr(a.expr.get(), env);
            if (ev.ok) {
                if (a.kind == AssignKind::Normal) env.dot = ev.val;
                else if (a.kind == AssignKind::AddEq) env.dot += ev.val;
                else if (a.kind == AssignKind::SubEq) env.dot -= ev.val;
            }
            return;
        }
        if (a.kind == AssignKind::Provide || a.kind == AssignKind::ProvideHidden) {
            if (sym_map.find(a.name) != FlatSymMap::kEmpty) return;
        }
        EvalVal ev = eval_lds_expr(a.expr.get(), env);
        if (!ev.ok) {
            deferred_assigns.push_back({&a, env.dot, cur_osec});
        } else {
            int32_t sec_owner = ev.is_abs ? -1 : (ev.sec_idx >= 0 ? ev.sec_idx : cur_osec);
            script_syms[a.name] = {ev.val, ev.is_abs, sec_owner,
                                   a.kind == AssignKind::Provide || a.kind == AssignKind::ProvideHidden};
        }
    };

    for (size_t si = 0; si < script.sec_stmts.size(); ++si) {
        const auto& st = script.sec_stmts[si];
        if (st.kind == SecStmtKind::Assign) { env.current_out_sec = -1; apply_assign(st.assign, -1); continue; }
        if (st.kind == SecStmtKind::Assert) {
            EvalVal ev = eval_lds_expr(st.assert_expr.get(), env);
            if (!ev.ok) deferred_asserts.push_back(st.assert_expr.get());
            continue;
        }

        const LdsOutSec& lsec = st.out_sec;
        if (lsec.is_discard) continue;

        uint64_t sec_align = 1, subalign = 1;
        if (lsec.align_expr) {
            EvalVal av = eval_lds_expr(lsec.align_expr.get(), env);
            if (av.ok && av.val > sec_align) sec_align = av.val;
        }
        if (lsec.subalign_expr) {
            EvalVal av = eval_lds_expr(lsec.subalign_expr.get(), env);
            if (av.ok && av.val > 1) subalign = av.val;
        }
        bool has_any_insec = false;
        bool has_alloc_insec = false;
        for (size_t ci = 0; ci < lsec.cmds.size(); ++ci) {
            if (lsec.cmds[ci].kind != OutSecCmdKind::InputSpec) continue;
            size_t slot_id = slot_lookup[((uint64_t)si << 32) | (uint64_t)ci];
            for (int32_t ii : slots[slot_id].matched_insecs) {
                has_any_insec = true;
                if (in_secs[ii].sh_flags & elf64::SHF_ALLOC) has_alloc_insec = true;
                if (in_secs[ii].align > sec_align) sec_align = in_secs[ii].align;
            }
        }

        // Non-SHF_ALLOC (.debug_*) output section: place at VMA 0 without disturbing env.dot or PT_LOAD
        if (has_any_insec && !has_alloc_insec) {
            int32_t oidx = (int32_t)out_secs.size();
            OutSec os;
            os.name = lsec.name;
            os.sh_type = elf64::SHT_PROGBITS;
            os.sh_flags = 0;
            os.vma = 0;
            os.lma = 0;
            os.align = sec_align;
            os.is_info = lsec.is_info;
            os.is_noload = lsec.is_noload;
            os.has_progbits = true;
            os.has_any_insec = true;
            os.is_non_alloc_progbits = !lsec.is_info;

            uint64_t local_dot = 0;
            for (size_t ci = 0; ci < lsec.cmds.size(); ++ci) {
                const auto& cmd = lsec.cmds[ci];
                if (cmd.kind != OutSecCmdKind::InputSpec) continue;
                size_t slot_id = slot_lookup[((uint64_t)si << 32) | (uint64_t)ci];
                for (int32_t ii : slots[slot_id].matched_insecs) {
                    InputSec& is = in_secs[ii];
                    uint64_t a = std::max(is.align, subalign);
                    local_dot = align_up(local_dot, a);
                    is.out_sec_idx = oidx;
                    is.out_vma = local_dot;
                    local_dot += is.size;
                }
            }
            os.size = local_dot;
            out_secs.push_back(std::move(os));
            outsec_by_name[lsec.name] = oidx;
            continue;
        }

        int32_t oidx = (int32_t)out_secs.size();
        OutSec os;
        os.name = lsec.name;
        os.align = sec_align;
        os.is_info = lsec.is_info;
        os.is_noload = lsec.is_noload;
        os.has_fill = lsec.has_fill;
        os.fill_val = lsec.fill_val;
        os.has_any_insec = has_any_insec;
        os.skipped_payload = (!opts.compact_skip_section.empty() && os.name == opts.compact_skip_section);

        if (lsec.vma_expr) {
            EvalVal vv = eval_lds_expr(lsec.vma_expr.get(), env);
            os.vma = vv.val;
            if (lsec.align_expr) {
                EvalVal av = eval_lds_expr(lsec.align_expr.get(), env);
                if (av.ok) os.vma = align_up(os.vma, av.val);
            }
        } else {
            os.vma = align_up(env.dot, sec_align);
        }
        env.dot = os.vma;
        env.current_out_sec = oidx;

        out_secs.push_back(os);
        outsec_by_name[os.name] = oidx;

        if (lsec.lma_expr) {
            EvalVal lv = eval_lds_expr(lsec.lma_expr.get(), env);
            out_secs[oidx].lma = lv.val;
            last_lma_delta = out_secs[oidx].lma - out_secs[oidx].vma;
        } else {
            out_secs[oidx].lma = out_secs[oidx].vma + last_lma_delta;
        }

        for (size_t ci = 0; ci < lsec.cmds.size(); ++ci) {
            const auto& cmd = lsec.cmds[ci];
            if (cmd.kind == OutSecCmdKind::Assign) {
                apply_assign(cmd.assign, oidx);
            } else if (cmd.kind == OutSecCmdKind::Assert) {
                EvalVal ev = eval_lds_expr(cmd.assert_expr.get(), env);
                if (!ev.ok) deferred_asserts.push_back(cmd.assert_expr.get());
            } else if (cmd.kind == OutSecCmdKind::InputSpec) {
                size_t slot_id = slot_lookup[((uint64_t)si << 32) | (uint64_t)ci];
                for (int32_t ii : slots[slot_id].matched_insecs) {
                    InputSec& is = in_secs[ii];
                    uint64_t a = std::max(is.align, subalign);
                    env.dot = align_up(env.dot, a);
                    is.out_sec_idx = oidx;
                    is.out_vma = env.dot;
                    env.dot += is.size;

                    OutSec& cur = out_secs[oidx];
                    cur.sh_flags |= (is.sh_flags & (elf64::SHF_ALLOC | elf64::SHF_WRITE | elf64::SHF_EXECINSTR | elf64::SHF_TLS));
                    if (is.sh_type == SHT_NOTE_VAL) cur.has_note = true;
                    else if (is.sh_type == elf64::SHT_NOBITS) cur.has_nobits = true;
                    else cur.has_progbits = true;
                }
            }
        }

        OutSec& cur = out_secs[oidx];
        cur.size = env.dot - cur.vma;
        if (cur.is_info || cur.is_noload) cur.sh_flags &= ~elf64::SHF_ALLOC;
        if (cur.has_note) {
            cur.sh_type = SHT_NOTE_VAL;
            cur.sh_flags |= elf64::SHF_ALLOC;
        } else if (!cur.has_progbits && (cur.has_nobits || cur.size > 0)) {
            cur.sh_type = elf64::SHT_NOBITS;
            cur.sh_flags |= elf64::SHF_ALLOC | elf64::SHF_WRITE;
        } else {
            cur.sh_type = elf64::SHT_PROGBITS;
            if (!cur.is_info && !cur.is_noload && cur.size > 0) cur.sh_flags |= elf64::SHF_ALLOC;
        }

        if (!lsec.phdrs.empty()) active_phdrs = lsec.phdrs;
        if ((cur.sh_flags & elf64::SHF_ALLOC) && !cur.is_info && cur.size > 0) cur.phdrs = active_phdrs;
    }

    // Place orphan SHF_ALLOC and non-alloc (.debug_*) sections if any
    if (!orphan_insecs.empty()) {
        std::unordered_map<std::string_view, std::vector<int32_t>> orphan_groups;
        std::vector<std::string_view> orphan_order;
        std::unordered_map<std::string_view, std::vector<int32_t>> dbg_orphan_groups;
        std::vector<std::string_view> dbg_orphan_order;
        for (int32_t ii : orphan_insecs) {
            if ((in_secs[ii].sh_flags & elf64::SHF_ALLOC) == 0) {
                if (dbg_orphan_groups.find(in_secs[ii].name) == dbg_orphan_groups.end())
                    dbg_orphan_order.push_back(in_secs[ii].name);
                dbg_orphan_groups[in_secs[ii].name].push_back(ii);
            } else {
                if (orphan_groups.find(in_secs[ii].name) == orphan_groups.end())
                    orphan_order.push_back(in_secs[ii].name);
                orphan_groups[in_secs[ii].name].push_back(ii);
            }
        }
        for (std::string_view oname : orphan_order) {
            auto& vec = orphan_groups[oname];
            uint64_t al = 1;
            for (int32_t ii : vec) al = std::max(al, in_secs[ii].align);
            env.dot = align_up(env.dot, al);
            int32_t oidx = (int32_t)out_secs.size();
            OutSec os;
            os.name = std::string(oname);
            os.vma = env.dot; os.lma = env.dot + last_lma_delta; os.align = al;
            os.has_any_insec = true;
            for (int32_t ii : vec) {
                env.dot = align_up(env.dot, in_secs[ii].align);
                in_secs[ii].out_sec_idx = oidx;
                in_secs[ii].out_vma = env.dot;
                env.dot += in_secs[ii].size;
                os.sh_flags |= (in_secs[ii].sh_flags & (elf64::SHF_ALLOC | elf64::SHF_WRITE | elf64::SHF_EXECINSTR));
                if (in_secs[ii].sh_type == elf64::SHT_NOBITS) os.has_nobits = true;
                else os.has_progbits = true;
            }
            os.size = env.dot - os.vma;
            os.sh_type = (!os.has_progbits && os.has_nobits) ? elf64::SHT_NOBITS : elf64::SHT_PROGBITS;
            os.phdrs = active_phdrs;
            out_secs.push_back(std::move(os));
            outsec_by_name[std::string(oname)] = oidx;
        }
        for (std::string_view oname : dbg_orphan_order) {
            auto& vec = dbg_orphan_groups[oname];
            uint64_t al = 1;
            for (int32_t ii : vec) al = std::max(al, in_secs[ii].align);
            int32_t oidx = (int32_t)out_secs.size();
            OutSec os;
            os.name = std::string(oname);
            os.sh_type = elf64::SHT_PROGBITS;
            os.sh_flags = 0;
            os.vma = 0;
            os.lma = 0;
            os.align = al;
            os.has_progbits = true;
            os.has_any_insec = true;
            os.is_non_alloc_progbits = true;
            uint64_t local_dot = 0;
            for (int32_t ii : vec) {
                local_dot = align_up(local_dot, in_secs[ii].align);
                in_secs[ii].out_sec_idx = oidx;
                in_secs[ii].out_vma = local_dot;
                local_dot += in_secs[ii].size;
            }
            os.size = local_dot;
            out_secs.push_back(std::move(os));
            outsec_by_name[std::string(oname)] = oidx;
        }
    }

    // 8. Program Headers & File Offsets
    std::vector<Elf64Phdr> phdrs;
    uint64_t hdr_end = sizeof(elf64::Ehdr);
    uint64_t load_img_end = 0;

    if (!opts.compact_skip_section.empty()) {
        // Compact layout mode (used by fast_bzimage for compressed/vmlinux):
        // Pack non-skipped PROGBITS sections tightly in output buffer while preserving exact VMAs!
        uint64_t cur = 0;
        for (auto& os : out_secs) {
            if (!(os.sh_flags & elf64::SHF_ALLOC) || os.size == 0 || os.is_info || os.sh_type == elf64::SHT_NOBITS) continue;
            if (os.skipped_payload) { os.file_off = 0; continue; }
            cur = align_up(cur, 16);
            os.file_off = cur;
            cur += os.size;
        }
        load_img_end = align_up(cur, 16);
    } else if (!script.phdrs.empty()) {
        std::unordered_map<std::string, size_t> phdr_idx;
        for (size_t i = 0; i < script.phdrs.size(); ++i) phdr_idx[script.phdrs[i].name] = i;

        std::vector<std::vector<int32_t>> ph_members(script.phdrs.size());
        for (int32_t oi = 0; oi < (int32_t)out_secs.size(); ++oi) {
            const auto& os = out_secs[oi];
            if (!(os.sh_flags & elf64::SHF_ALLOC) || os.size == 0 || os.is_info) continue;
            for (const auto& pn : os.phdrs) {
                auto it = phdr_idx.find(pn);
                if (it != phdr_idx.end()) ph_members[it->second].push_back(oi);
            }
        }
        size_t active_ph_cnt = 0;
        for (size_t i = 0; i < script.phdrs.size(); ++i) if (!ph_members[i].empty()) ++active_ph_cnt;
        hdr_end = sizeof(elf64::Ehdr) + active_ph_cnt * sizeof(Elf64Phdr);
        uint64_t cur_foff = hdr_end;

        for (size_t i = 0; i < script.phdrs.size(); ++i) {
            if (ph_members[i].empty() || script.phdrs[i].type != 1) continue;
            const auto& lp = script.phdrs[i];
            const OutSec& first_s = out_secs[ph_members[i].front()];
            uint64_t p_align = opts.max_page_size;
            uint64_t vmod = first_s.vma % p_align;
            uint64_t foff = cur_foff;
            uint64_t fmod = foff % p_align;
            if (fmod <= vmod) foff += (vmod - fmod);
            else foff += (p_align - fmod) + vmod;
            if (foff == 0 && vmod == 0) foff = p_align;

            uint64_t filesz = 0, memsz = 0;
            for (int32_t oi : ph_members[i]) {
                OutSec& os = out_secs[oi];
                uint64_t rel = os.vma - first_s.vma;
                os.file_off = foff + rel;
                if (os.sh_type != elf64::SHT_NOBITS) filesz = std::max(filesz, rel + os.size);
                memsz = std::max(memsz, rel + os.size);
            }
            Elf64Phdr ph{};
            ph.p_type = 1;
            ph.p_flags = lp.has_flags ? lp.flags : 5u;
            ph.p_offset = foff; ph.p_vaddr = first_s.vma; ph.p_paddr = first_s.lma;
            ph.p_filesz = filesz; ph.p_memsz = memsz; ph.p_align = p_align;
            phdrs.push_back(ph);
            cur_foff = foff + filesz;
        }
        for (size_t i = 0; i < script.phdrs.size(); ++i) {
            if (ph_members[i].empty() || script.phdrs[i].type == 1) continue;
            const auto& lp = script.phdrs[i];
            const OutSec& first_s = out_secs[ph_members[i].front()];
            const OutSec& last_s = out_secs[ph_members[i].back()];
            Elf64Phdr ph{};
            ph.p_type = lp.type; ph.p_flags = lp.has_flags ? lp.flags : 0u;
            ph.p_offset = first_s.file_off; ph.p_vaddr = first_s.vma; ph.p_paddr = first_s.lma;
            ph.p_filesz = (last_s.vma + last_s.size) - first_s.vma;
            ph.p_memsz = ph.p_filesz; ph.p_align = first_s.align;
            phdrs.push_back(ph);
        }
        load_img_end = hdr_end;
        for (const auto& ph : phdrs) if (ph.p_type == 1) load_img_end = std::max(load_img_end, ph.p_offset + ph.p_filesz);
    } else {
        struct AutoSeg { bool writable = false; int64_t lma_delta = 0; std::vector<int32_t> secs; };
        std::vector<AutoSeg> asegs;
        for (int32_t oi = 0; oi < (int32_t)out_secs.size(); ++oi) {
            const auto& os = out_secs[oi];
            if (!(os.sh_flags & elf64::SHF_ALLOC) || os.size == 0 || os.is_info) continue;
            bool w = (os.sh_flags & elf64::SHF_WRITE) != 0;
            int64_t delta = (int64_t)(os.lma - os.vma);
            if (asegs.empty() || asegs.back().writable != w || asegs.back().lma_delta != delta)
                asegs.push_back({w, delta, {oi}});
            else
                asegs.back().secs.push_back(oi);
        }
        hdr_end = sizeof(elf64::Ehdr) + asegs.size() * sizeof(Elf64Phdr);
        uint64_t cur_foff = hdr_end;
        for (auto& as : asegs) {
            const OutSec& first_s = out_secs[as.secs.front()];
            uint64_t p_align = opts.max_page_size;
            uint64_t vmod = first_s.vma % p_align;
            uint64_t foff = cur_foff;
            uint64_t fmod = foff % p_align;
            if (fmod <= vmod) foff += (vmod - fmod);
            else foff += (p_align - fmod) + vmod;
            uint64_t filesz = 0, memsz = 0;
            uint32_t flags = 4u;
            for (int32_t oi : as.secs) {
                OutSec& os = out_secs[oi];
                uint64_t rel = os.vma - first_s.vma;
                os.file_off = foff + rel;
                if (os.sh_flags & elf64::SHF_WRITE) flags |= 2u;
                if (os.sh_flags & elf64::SHF_EXECINSTR) flags |= 1u;
                if (os.sh_type != elf64::SHT_NOBITS) filesz = std::max(filesz, rel + os.size);
                memsz = std::max(memsz, rel + os.size);
            }
            Elf64Phdr ph{};
            ph.p_type = 1; ph.p_flags = flags;
            ph.p_offset = foff; ph.p_vaddr = first_s.vma; ph.p_paddr = first_s.lma;
            ph.p_filesz = filesz; ph.p_memsz = memsz; ph.p_align = p_align;
            phdrs.push_back(ph);
            cur_foff = foff + filesz;
        }
        load_img_end = hdr_end;
        for (const auto& ph : phdrs) if (ph.p_type == 1) load_img_end = std::max(load_img_end, ph.p_offset + ph.p_filesz);
    }

    uint64_t img_file_end = load_img_end;
    if (any_debug_insec && opts.compact_skip_section.empty()) {
        for (auto& os : out_secs) {
            if (!os.is_non_alloc_progbits || os.size == 0) continue;
            img_file_end = align_up(img_file_end, os.align);
            os.file_off = img_file_end;
            img_file_end += os.size;
        }
    }

    for (auto& is : in_secs) {
        if (is.discarded || is.out_sec_idx < 0) continue;
        const OutSec& os = out_secs[is.out_sec_idx];
        is.out_file_off = os.file_off + (is.out_vma - os.vma);
    }

    // 9. Phase B: Finalize Global Symbol VMAs & Evaluate Deferred Linker Script Assignments/Asserts
    for (auto& gs : gsyms) {
        if (gs.is_abs) {
            gs.final_vma = gs.sec_off;
            gs.out_sec_idx = -1;
        } else if (gs.in_sec_idx >= 0 && !in_secs[gs.in_sec_idx].discarded && in_secs[gs.in_sec_idx].out_sec_idx >= 0) {
            const InputSec& is = in_secs[gs.in_sec_idx];
            gs.final_vma = is.out_vma + gs.sec_off;
            gs.out_sec_idx = is.out_sec_idx;
        }
    }

    env.lookup_sym = [&](const std::string& nm, uint64_t& val, bool& is_abs, int32_t& sidx) -> bool {
        auto it = script_syms.find(nm);
        if (it != script_syms.end()) {
            val = it->second.val; is_abs = it->second.is_abs; sidx = it->second.out_sec_idx;
            return true;
        }
        uint32_t gid = sym_map.find(nm);
        if (gid != FlatSymMap::kEmpty) {
            const GlobalSym& g = gsyms[gid];
            val = g.final_vma; is_abs = g.is_abs; sidx = g.out_sec_idx;
            return true;
        }
        return false;
    };

    for (const auto& a : script.post_assigns) deferred_assigns.push_back({&a, env.dot, -1});
    for (int pass = 0; pass < 4; ++pass) {
        bool progress = false;
        for (const auto& da : deferred_assigns) {
            const LdsAssign& a = *da.assign;
            if (a.kind == AssignKind::Provide || a.kind == AssignKind::ProvideHidden) {
                if (sym_map.find(a.name) != FlatSymMap::kEmpty) continue;
            }
            if (script_syms.find(a.name) != script_syms.end()) continue;
            env.dot = da.saved_dot;
            env.current_out_sec = da.saved_out_sec;
            EvalVal ev = eval_lds_expr(a.expr.get(), env);
            if (ev.ok) {
                int32_t owner = ev.is_abs ? -1 : (ev.sec_idx >= 0 ? ev.sec_idx : da.saved_out_sec);
                script_syms[a.name] = {ev.val, ev.is_abs, owner,
                                       a.kind == AssignKind::Provide || a.kind == AssignKind::ProvideHidden};
                progress = true;
            }
        }
        if (!progress) break;
    }

    for (const auto& kv : script_syms) {
        uint32_t* slot = sym_map.insert_or_get(kv.first);
        if (*slot != FlatSymMap::kEmpty) {
            if (kv.second.is_provide) continue;
            GlobalSym& g = gsyms[*slot];
            g.final_vma = kv.second.val;
            g.is_abs = kv.second.is_abs;
            g.out_sec_idx = kv.second.out_sec_idx;
            g.is_script = true;
        } else {
            uint32_t gid = (uint32_t)gsyms.size();
            GlobalSym g;
            g.name = kv.first;
            g.final_vma = kv.second.val;
            g.is_abs = kv.second.is_abs;
            g.out_sec_idx = kv.second.out_sec_idx;
            g.bind = elf64::STB_GLOBAL;
            g.type = elf64::STT_NOTYPE;
            g.is_script = true;
            gsyms.push_back(g);
            *slot = gid;
        }
    }

    for (const LdsExpr* ae : deferred_asserts) (void)eval_lds_expr(ae, env);
    for (const auto& ae : script.post_asserts) (void)eval_lds_expr(ae.get(), env);
    if (!env.assert_errors.empty()) {
        err = "Linker script ASSERT failed: " + env.assert_errors[0];
        return false;
    }

    uint64_t entry_vaddr = 0;
    if (!script.entry_sym.empty()) {
        uint32_t gid = sym_map.find(script.entry_sym);
        if (gid != FlatSymMap::kEmpty) entry_vaddr = gsyms[gid].final_vma;
    }

    res.timings.layout_ms = ms_since(t0);
    t0 = Clock::now();

    // 10. Stage Host-Only Payloads + Overlap GPU Fill/Scatter with CPU Relocation Prep!
    std::vector<int32_t> copy_insec_ids;      // sections needing host->d_stage upload
    std::vector<int32_t> all_copy_insec_ids;  // all sections (VRAM-direct + host-staged)
    copy_insec_ids.reserve(in_secs.size());
    all_copy_insec_ids.reserve(in_secs.size());

    uint64_t total_stage_bytes = 0;
    uint64_t b5_vram_secs = 0, b5_vram_bytes = 0;
    for (int32_t ii = 0; ii < (int32_t)in_secs.size(); ++ii) {
        InputSec& is = in_secs[ii];
        if (is.discarded || is.out_sec_idx < 0 || (!is.src_data && !is.dev_src_data) || is.size == 0) continue;
        const OutSec& os = out_secs[is.out_sec_idx];
        if (os.sh_type == elf64::SHT_NOBITS || os.skipped_payload) continue;
        all_copy_insec_ids.push_back(ii);
        if (!is.dev_src_data) {
            is.payload_stage_off = total_stage_bytes;
            total_stage_bytes = align_up(total_stage_bytes + is.size, 16);
            copy_insec_ids.push_back(ii);
        } else {
            b5_vram_secs++;
            b5_vram_bytes += is.size;
        }
    }

    // Order GPU section scatter after any producer completion events recorded on VramObjViews (0 CPU stall!)
    {
        void* last_ev = nullptr;
        for (const auto& o : objs) {
            if (!o.included || !o.view || !o.view->ready_event) continue;
            if (o.view->ready_event != last_ev) {
                last_ev = o.view->ready_event;
                cudaStreamWaitEvent(0, static_cast<cudaEvent_t>(last_ev), 0);
            }
        }
    }

    // Reserve d_out_img & d_stage immediately and kick off d_out_img zero + d_stage H2D + GPU fill/scatter
    // BEFORE CPU builds h_relas, so PCIe H2D + GPU section scatter overlap 100% with CPU relocation prep!
    auto t_b5_st0 = tr_g ? Clock::now() : Clock::time_point{};
    size_t out_reserve = img_file_end ? (img_file_end + (opts.keep_vmlinux_in_vram ? 131072ull : 0ull)) : 64ull;
    PooledDevBuf& out_dev_buf = opts.compact_skip_section.empty() ? pool.d_out_img : pool.d_comp_out_img;
    uint8_t* d_out_img = out_dev_buf.ensure<uint8_t>(out_reserve);
    uint8_t* d_stage = pool.d_stage.ensure<uint8_t>(total_stage_bytes ? total_stage_bytes : 64);
    cudaMemsetAsync(d_out_img, 0, img_file_end);

    uint8_t* h_stage = nullptr;
    if (total_stage_bytes > 0) {
        h_stage = pool.h_stage.ensure<uint8_t>(total_stage_bytes, cudaHostAllocWriteCombined);
        if (total_stage_bytes < 262144ull) {
            for (size_t k = 0; k < copy_insec_ids.size(); ++k) {
                const InputSec& is = in_secs[copy_insec_ids[k]];
                std::memcpy(h_stage + is.payload_stage_off, is.src_data, is.size);
            }
        } else {
            parallel_for(copy_insec_ids.size(), opts.num_threads, [&](size_t b, size_t e, int) {
                for (size_t k = b; k < e; ++k) {
                    const InputSec& is = in_secs[copy_insec_ids[k]];
                    std::memcpy(h_stage + is.payload_stage_off, is.src_data, is.size);
                }
            });
        }
        cudaMemcpyAsync(d_stage, h_stage, total_stage_bytes, cudaMemcpyHostToDevice);
    }

    std::vector<GpuFillDesc> h_fills;
    for (const auto& os : out_secs) {
        if (os.has_fill && os.size > 0 && os.sh_type != elf64::SHT_NOBITS && !os.skipped_payload && (os.sh_flags & elf64::SHF_ALLOC)) {
            h_fills.push_back({os.file_off, os.size, (uint32_t)os.fill_val, 0u});
        }
    }

    std::vector<GpuCopyDesc> copy_descs_small;
    std::vector<GpuCopyDesc> copy_descs_large;
    copy_descs_small.reserve(all_copy_insec_ids.size());
    for (int32_t ii : all_copy_insec_ids) {
        const InputSec& is = in_secs[ii];
        const uint8_t* src_p = is.dev_src_data ? is.dev_src_data : (d_stage + is.payload_stage_off);
        GpuCopyDesc cd{src_p, is.out_file_off, is.size};
        if (is.size > 65536ull) copy_descs_large.push_back(cd);
        else copy_descs_small.push_back(cd);
    }

    if (!h_fills.empty()) {
        GpuFillDesc* d_fills = pool.d_fills.ensure<GpuFillDesc>(h_fills.size());
        cudaMemcpyAsync(d_fills, h_fills.data(), h_fills.size() * sizeof(GpuFillDesc), cudaMemcpyHostToDevice);
        dim3 grid(256, (uint32_t)h_fills.size());
        k_fill_out_sections<<<grid, 256>>>(d_out_img, d_fills, (uint32_t)h_fills.size());
    }
    if (!copy_descs_small.empty()) {
        GpuCopyDesc* d_small = pool.d_small_copy.ensure<GpuCopyDesc>(copy_descs_small.size());
        cudaMemcpyAsync(d_small, copy_descs_small.data(), copy_descs_small.size() * sizeof(GpuCopyDesc), cudaMemcpyHostToDevice);
        uint32_t nwarps = (uint32_t)copy_descs_small.size();
        uint32_t grd = (nwarps + 7u) / 8u;
        k_scatter_sections_small<<<grd, 256>>>(d_out_img, d_small, nwarps);
    }
    if (!copy_descs_large.empty()) {
        GpuCopyDesc* d_large = pool.d_large_copy.ensure<GpuCopyDesc>(copy_descs_large.size());
        cudaMemcpyAsync(d_large, copy_descs_large.data(), copy_descs_large.size() * sizeof(GpuCopyDesc), cudaMemcpyHostToDevice);
        dim3 grid(128, (uint32_t)copy_descs_large.size());
        k_scatter_sections_large<<<grid, 256>>>(d_out_img, d_large, (uint32_t)copy_descs_large.size());
    }
    double b5_stage_launch_ms = tr_g ? ms_since(t_b5_st0) : 0.0;
    auto t_b5_rel0 = tr_g ? Clock::now() : Clock::time_point{};

    // Count exact kept relocations per object first (parallel), then write directly into pinned h_relas
    // WHILE GPU is already executing d_stage H2D + k_fill + k_scatter_sections!
    std::vector<uint32_t> obj_kept_off(objs.size() + 1, 0);
    parallel_for(objs.size(), opts.num_threads, [&](size_t b, size_t e, int) {
        for (size_t oi = b; oi < e; ++oi) {
            const auto& o = objs[oi];
            size_t nr = o.rela_count();
            if (!o.included || (nr == 0 && (!any_debug_insec || o.debug_relas.empty()))) continue;
            uint32_t kept = 0;
            if (o.use_view_relas && o.view) {
                const VramViewRelaDesc* vr = o.view->relas;
                for (size_t k = 0; k < nr; ++k) {
                    int32_t t_insec = o.sec_to_insec[vr[k].target_sec];
                    if (t_insec < 0 || in_secs[t_insec].discarded || in_secs[t_insec].out_sec_idx < 0) continue;
                    const OutSec& os = out_secs[in_secs[t_insec].out_sec_idx];
                    if (os.sh_type == elf64::SHT_NOBITS || os.skipped_payload) continue;
                    ++kept;
                }
            } else {
                for (const auto& r : o.relas) {
                    int32_t t_insec = o.sec_to_insec[r.target_sec];
                    if (t_insec < 0 || in_secs[t_insec].discarded || in_secs[t_insec].out_sec_idx < 0) continue;
                    const OutSec& os = out_secs[in_secs[t_insec].out_sec_idx];
                    if (os.sh_type == elf64::SHT_NOBITS || os.skipped_payload) continue;
                    ++kept;
                }
            }
            if (any_debug_insec && !o.debug_relas.empty()) {
                for (const auto& r : o.debug_relas) {
                    int32_t t_insec = o.sec_to_insec[r.target_sec];
                    if (t_insec < 0 || in_secs[t_insec].discarded || in_secs[t_insec].out_sec_idx < 0) continue;
                    const OutSec& os = out_secs[in_secs[t_insec].out_sec_idx];
                    if (os.sh_type == elf64::SHT_NOBITS || os.skipped_payload) continue;
                    ++kept;
                }
            }
            obj_kept_off[oi + 1] = kept;
        }
    });
    for (size_t i = 0; i < objs.size(); ++i) obj_kept_off[i + 1] += obj_kept_off[i];
    uint32_t total_kept_relas = obj_kept_off.back();

    GpuRelaWork* h_relas = pool.h_relas.ensure<GpuRelaWork>(total_kept_relas ? total_kept_relas : 1, cudaHostAllocWriteCombined);
    std::atomic<bool> undef_err_flag{false};
    std::string undef_err_msg;

    parallel_for(objs.size(), opts.num_threads, [&](size_t b, size_t e, int) {
        // Small sorted vector lookup for per-object global sym VMAs (avoids std::unordered_map allocs)
        std::vector<uint64_t> local_vmas;
        for (size_t oi = b; oi < e; ++oi) {
            if (obj_kept_off[oi] == obj_kept_off[oi + 1]) continue;
            const auto& o = objs[oi];
            const auto& refs = o.ref_global_sym_indices;
            local_vmas.resize(refs.size());
            if (o.view) {
                const VramObjView& v = *o.view;
                for (size_t ri = 0; ri < refs.size(); ++ri) {
                    uint32_t rsym = refs[ri];
                    const VramViewSymDesc& s = v.syms[rsym];
                    uint64_t vma = 0;
                    if (s.name_len > 0u && s.name_off < v.strtab_sz) {
                        uint32_t gid = sym_map.find(std::string_view(v.strtab + s.name_off, s.name_len));
                        if (gid != FlatSymMap::kEmpty) {
                            vma = gsyms[gid].final_vma;
                        } else if (s.bind == elf64::STB_WEAK) {
                            vma = 0;
                        } else if (s.shndx == SHN_ABS_VAL) {
                            vma = s.value;
                        } else if (s.shndx != 0u && s.shndx < o.sec_to_insec.size() && o.sec_to_insec[s.shndx] >= 0) {
                            vma = in_secs[o.sec_to_insec[s.shndx]].out_vma + s.value;
                        } else {
                            vma = UINT64_MAX;
                        }
                    }
                    local_vmas[ri] = vma;
                }
            } else {
                for (size_t ri = 0; ri < refs.size(); ++ri) {
                    uint32_t rsym = refs[ri];
                    const auto& s = o.syms[rsym];
                    uint64_t vma = 0;
                    uint32_t soff = s.st_name;
                    if (soff < o.strtab_sz && o.strtab[soff] != '\0') {
                        const char* nm = o.strtab + soff;
                        uint32_t gid = sym_map.find(std::string_view(nm, std::strlen(nm)));
                        if (gid != FlatSymMap::kEmpty) {
                            vma = gsyms[gid].final_vma;
                        } else if ((s.st_info >> 4) == elf64::STB_WEAK) {
                            vma = 0;
                        } else if (s.st_shndx != 0 && s.st_shndx < o.sec_to_insec.size() && o.sec_to_insec[s.st_shndx] >= 0) {
                            vma = in_secs[o.sec_to_insec[s.st_shndx]].out_vma + s.st_value;
                        } else {
                            vma = UINT64_MAX;
                        }
                    }
                    local_vmas[ri] = vma;
                }
            }

            uint32_t dst = obj_kept_off[oi];
            auto emit_one_rela = [&](uint32_t target_sec, uint32_t sym_idx, uint32_t r_type,
                                     uint64_t r_offset, int64_t r_addend) -> bool {
                int32_t t_insec = o.sec_to_insec[target_sec];
                if (t_insec < 0 || in_secs[t_insec].discarded || in_secs[t_insec].out_sec_idx < 0) return true;
                const InputSec& tis = in_secs[t_insec];
                const OutSec& tos = out_secs[tis.out_sec_idx];
                if (tos.sh_type == elf64::SHT_NOBITS || tos.skipped_payload) return true;

                uint64_t S = 0;
                if (sym_idx < o.sym_sh_info) {
                    uint16_t sym_shndx = o.view ? o.view->syms[sym_idx].shndx : o.syms[sym_idx].st_shndx;
                    uint64_t sym_val   = o.view ? o.view->syms[sym_idx].value : o.syms[sym_idx].st_value;
                    if (sym_shndx == SHN_ABS_VAL) {
                        S = sym_val;
                    } else if (sym_shndx < o.sec_to_insec.size() && o.sec_to_insec[sym_shndx] >= 0) {
                        int32_t sii = o.sec_to_insec[sym_shndx];
                        if (!in_secs[sii].discarded && in_secs[sii].out_sec_idx >= 0)
                            S = in_secs[sii].out_vma + sym_val;
                    }
                } else {
                    auto it = std::lower_bound(refs.begin(), refs.end(), sym_idx);
                    if (it != refs.end() && *it == sym_idx) {
                        uint64_t v = local_vmas[(size_t)(it - refs.begin())];
                        if (v == UINT64_MAX) {
                            std::string sname;
                            if (o.view) {
                                const auto& vs = o.view->syms[sym_idx];
                                sname.assign(o.view->strtab + vs.name_off, vs.name_len);
                            } else {
                                sname = (o.strtab + o.syms[sym_idx].st_name);
                            }
                            if (!undef_err_flag.exchange(true)) {
                                undef_err_msg = "Undefined symbol '" + sname + "' referenced from " + o.name;
                            }
                            return false;
                        }
                        S = v;
                    }
                }
                h_relas[dst++] = {tis.out_file_off + r_offset, tis.out_vma + r_offset,
                                  (uint64_t)((int64_t)S + r_addend), r_type, 0u};
                return true;
            };

            if (o.use_view_relas && o.view) {
                const VramViewRelaDesc* vr = o.view->relas;
                const uint32_t nr = o.view->num_relas;
                for (uint32_t k = 0; k < nr; ++k) {
                    if (!emit_one_rela(vr[k].target_sec, vr[k].sym_idx, vr[k].r_type, vr[k].r_offset, vr[k].r_addend))
                        return;
                }
            } else {
                for (const auto& r : o.relas) {
                    if (!emit_one_rela(r.target_sec, r.sym_idx, r.r_type, r.r_offset, r.r_addend))
                        return;
                }
            }
            if (any_debug_insec && !o.debug_relas.empty()) {
                for (const auto& r : o.debug_relas) {
                    int32_t t_insec = o.sec_to_insec[r.target_sec];
                    if (t_insec < 0 || in_secs[t_insec].discarded || in_secs[t_insec].out_sec_idx < 0) continue;
                    const InputSec& tis = in_secs[t_insec];
                    const OutSec& tos = out_secs[tis.out_sec_idx];
                    if (tos.sh_type == elf64::SHT_NOBITS || tos.skipped_payload) continue;

                    uint64_t S = 0;
                    bool dead_or_undef = false;
                    if (r.sym_idx < o.sym_sh_info) {
                        const auto& sym = o.syms[r.sym_idx];
                        if (sym.st_shndx == SHN_ABS_VAL) {
                            S = sym.st_value;
                        } else if (sym.st_shndx < o.sec_to_insec.size() && o.sec_to_insec[sym.st_shndx] >= 0) {
                            int32_t sii = o.sec_to_insec[sym.st_shndx];
                            if (!in_secs[sii].discarded && in_secs[sii].out_sec_idx >= 0)
                                S = in_secs[sii].out_vma + sym.st_value;
                            else
                                dead_or_undef = true;
                        } else {
                            dead_or_undef = true;
                        }
                    } else if (r.sym_idx < o.nsyms) {
                        const auto& sym = o.syms[r.sym_idx];
                        uint32_t soff = sym.st_name;
                        if (soff < o.strtab_sz && o.strtab[soff] != '\0') {
                            const char* nm = o.strtab + soff;
                            uint32_t gid = sym_map.find(std::string_view(nm, std::strlen(nm)));
                            if (gid != FlatSymMap::kEmpty) {
                                S = gsyms[gid].final_vma;
                            } else if (sym.st_shndx != 0 && sym.st_shndx < o.sec_to_insec.size() && o.sec_to_insec[sym.st_shndx] >= 0) {
                                int32_t sii = o.sec_to_insec[sym.st_shndx];
                                if (!in_secs[sii].discarded && in_secs[sii].out_sec_idx >= 0)
                                    S = in_secs[sii].out_vma + sym.st_value;
                                else
                                    dead_or_undef = true;
                            } else {
                                dead_or_undef = true;
                            }
                        } else {
                            dead_or_undef = true;
                        }
                    } else {
                        dead_or_undef = true;
                    }

                    if (dead_or_undef) {
                        h_relas[dst++] = {tis.out_file_off + r.r_offset, 0ULL, 0ULL, r.r_type, 0u};
                    } else {
                        h_relas[dst++] = {tis.out_file_off + r.r_offset, tis.out_vma + r.r_offset,
                                          (uint64_t)((int64_t)S + r.r_addend), r.r_type, 0u};
                    }
                }
            }
        }
    });
    if (undef_err_flag.load()) { err = undef_err_msg; return false; }

    GpuRelaWork* d_relas = nullptr;
    if (total_kept_relas > 0) {
        d_relas = pool.d_relas.ensure<GpuRelaWork>(total_kept_relas);
        cudaMemcpyAsync(d_relas, h_relas, (size_t)total_kept_relas * sizeof(GpuRelaWork), cudaMemcpyHostToDevice);
    }
    uint32_t* d_err = pool.d_err.ensure<uint32_t>(2);
    cudaMemsetAsync(d_err, 0, 2 * sizeof(uint32_t));

    res.timings.stage_h2d_ms = ms_since(t0);
    if (tr_g) {
        double rel_build_h2d_ms = ms_since(t_b5_rel0);
        fprintf(stderr,
            "[TRACE-G-B5] vram_direct_secs=%llu(%lluB) host_staged_secs=%zu(%lluB) | stage_launch_ms=%.3f | kept_relas=%u(%zuB) rel_build_h2d_ms=%.3f | stage_h2d_total=%.3fms\n",
            (unsigned long long)b5_vram_secs, (unsigned long long)b5_vram_bytes,
            copy_insec_ids.size(), (unsigned long long)total_stage_bytes,
            b5_stage_launch_ms, total_kept_relas, (size_t)total_kept_relas * sizeof(GpuRelaWork),
            rel_build_h2d_ms, res.timings.stage_h2d_ms);
        fflush(stderr);
    }
    t0 = Clock::now();

    // 11. GPU Relocations (runs on default stream right after already-queued scatter!)
    if (total_kept_relas > 0) {
        uint32_t grd = (total_kept_relas + 255u) / 256u;
        k_apply_relocs<<<grd, 256>>>(d_out_img, d_relas, total_kept_relas, d_err, d_err + 1);
    }

    uint32_t h_err[2] = {0, 0};
    cudaMemcpyAsync(h_err, d_err, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);

    // 12. Build Kallsyms input array directly into pinned pool.h_ks_syms IN PARALLEL while GPU executes copy+relocs!
    uint32_t final_ksym_cnt = 0;
    KallsymsSymInput* h_ks_pin = nullptr;
    if (do_kallsyms && ks_insec_idx >= 0) {
        uint64_t stext_v = 0, etext_v = 0, sinit_v = 0, einit_v = 0;
        uint64_t pcpu_s = UINT64_MAX, pcpu_e = 0;
        auto get_s = [&](const char* nm, uint64_t& dst) {
            uint32_t gid = sym_map.find(nm);
            if (gid != FlatSymMap::kEmpty) dst = gsyms[gid].final_vma;
        };
        get_s("_stext", stext_v);
        get_s("_etext", etext_v);
        get_s("_sinittext", sinit_v);
        get_s("_einittext", einit_v);
        if (sym_map.find("__per_cpu_start") != FlatSymMap::kEmpty) {
            get_s("__per_cpu_start", pcpu_s);
            get_s("__per_cpu_end", pcpu_e);
        }

        auto in_text_range = [&](uint64_t a, const char* nm) -> bool {
            if (opts.kallsyms_all_symbols) return true;
            if (std::strncmp(nm, "__start_", 8) == 0 || std::strncmp(nm, "__stop_", 7) == 0) return true;
            bool in_t = (a >= stext_v && a <= etext_v);
            bool in_i = (a >= sinit_v && a <= einit_v);
            if (!in_t && !in_i) return false;
            if (a == etext_v && std::strcmp(nm, "_etext") != 0) return false;
            if (a == einit_v && std::strcmp(nm, "_einittext") != 0) return false;
            return true;
        };

        h_ks_pin = pool.h_ks_syms.ensure<KallsymsSymInput>(ks_layout.reserved_num_syms + 64, cudaHostAllocWriteCombined);
        std::atomic<uint32_t> write_cursor{0};
        parallel_for(pending_obj_ksyms.size(), opts.num_threads, [&](size_t b, size_t e, int) {
            // Chunked atomic reservation -> zero contention + zero second compaction pass!
            KallsymsSymInput local_buf[256];
            uint32_t lcnt = 0;
            auto flush = [&]() {
                if (lcnt == 0) return;
                uint32_t dst = write_cursor.fetch_add(lcnt, std::memory_order_relaxed);
                std::memcpy(h_ks_pin + dst, local_buf, (size_t)lcnt * sizeof(KallsymsSymInput));
                lcnt = 0;
            };
            for (size_t i = b; i < e; ++i) {
                const auto& pk = pending_obj_ksyms[i];
                const InputSec& is = in_secs[pk.in_sec_idx];
                if (is.out_sec_idx < 0) continue;
                uint64_t addr = is.out_vma + pk.sec_off;
                const char* nm = ks_blob_ptr + pk.name_off;
                if (!in_text_range(addr, nm)) continue;
                const OutSec& osec = out_secs[is.out_sec_idx];
                bool is_pcpu = abs_percpu && (addr >= pcpu_s && addr <= pcpu_e);
                uint8_t tc = is_pcpu ? (uint8_t)'A' : nm_type_char(osec, pk.bind);
                uint8_t flags = (is_pcpu ? 1u : 0u) |
                                ((pk.bind == elf64::STB_WEAK) ? 2u : 0u) |
                                (pk.is_provide ? 4u : 0u);
                local_buf[lcnt++] = {addr, pk.name_off, pk.name_len, tc, flags};
                if (lcnt == 256) flush();
            }
            flush();
        });
        uint32_t cur_n = write_cursor.load(std::memory_order_relaxed);

        for (const auto& kv : script_syms) {
            if (kv.second.is_abs) continue;
            const std::string& nm = kv.first;
            if (kallsyms_is_ignored_name(nm.c_str(), nm.size())) continue;
            uint64_t addr = kv.second.val;
            if (!in_text_range(addr, nm.c_str())) continue;
            uint8_t tc = 'T';
            if (kv.second.out_sec_idx >= 0) tc = nm_type_char(out_secs[kv.second.out_sec_idx], elf64::STB_GLOBAL);
            bool is_pcpu = abs_percpu && (addr >= pcpu_s && addr <= pcpu_e);
            if (is_pcpu) tc = 'A';
            if (ks_blob_used + nm.size() + 1 <= ks_blob_cap && cur_n < ks_layout.reserved_num_syms) {
                uint32_t noff = (uint32_t)ks_blob_used;
                std::memcpy(ks_blob_ptr + noff, nm.data(), nm.size());
                ks_blob_ptr[noff + nm.size()] = '\0';
                ks_blob_used += nm.size() + 1;
                uint8_t flags = (is_pcpu ? 1u : 0u) |
                                (kallsyms_may_be_provide_symbol(nm.c_str(), nm.size()) ? 4u : 0u);
                h_ks_pin[cur_n++] = {addr, noff, (uint16_t)nm.size(), tc, flags};
            }
        }
        final_ksym_cnt = cur_n;
    }

    cudaStreamSynchronize(0);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("CUDA error in GPU copy/reloc: ") + cudaGetErrorString(ce);
        return false;
    }
    if (h_err[0] > 0) {
        const auto& br = h_relas[h_err[1]];
        err = "GPU relocation overflow/unsupported error (count=" + std::to_string(h_err[0]) +
              ", first r_type=" + std::to_string(br.r_type) + ", P=" + std::to_string(br.P) +
              ", S+A=" + std::to_string(br.S_plus_A) + ")";
        return false;
    }
    res.timings.gpu_reloc_ms = ms_since(t0);
    t0 = Clock::now();

    if (do_kallsyms && ks_insec_idx >= 0) {
        uint64_t ks_foff = in_secs[ks_insec_idx].out_file_off;
        if (!gpu_generate_kallsyms_raw(d_out_img, ks_foff, ks_layout,
                                       h_ks_pin, final_ksym_cnt,
                                       ks_blob_ptr, ks_blob_used,
                                       true, abs_percpu, err)) {
            return false;
        }
        cudaStreamSynchronize(0);
    }
    res.timings.gpu_kallsyms_ms = ms_since(t0);
    t0 = Clock::now();

    // 13. GPU Sorttable
    if (opts.enable_sorttable) {
        SorttableParams sp;
        auto ex_it = outsec_by_name.find("__ex_table");
        if (ex_it != outsec_by_name.end() && out_secs[ex_it->second].size >= 12) {
            sp.has_extable = true;
            sp.extable_file_off = out_secs[ex_it->second].file_off;
            sp.extable_size = out_secs[ex_it->second].size;
        }
        uint32_t sn_gid = sym_map.find("main_extable_sort_needed");
        if (sn_gid != FlatSymMap::kEmpty) {
            const GlobalSym& g = gsyms[sn_gid];
            if (g.out_sec_idx >= 0) {
                const OutSec& os = out_secs[g.out_sec_idx];
                if (os.sh_type != elf64::SHT_NOBITS && g.final_vma >= os.vma && (g.final_vma - os.vma) + 4 <= os.size) {
                    sp.has_sort_needed_flag = true;
                    sp.sort_needed_file_off = os.file_off + (g.final_vma - os.vma);
                }
            }
        }
        auto oip_it = outsec_by_name.find(".orc_unwind_ip");
        auto oun_it = outsec_by_name.find(".orc_unwind");
        if (oip_it != outsec_by_name.end() && oun_it != outsec_by_name.end() &&
            out_secs[oip_it->second].size >= 4 && out_secs[oun_it->second].size >= 6) {
            sp.has_orc = true;
            sp.orc_ip_file_off = out_secs[oip_it->second].file_off;
            sp.orc_ip_vaddr = out_secs[oip_it->second].vma;
            sp.orc_ip_size = out_secs[oip_it->second].size;
            sp.orc_unwind_file_off = out_secs[oun_it->second].file_off;
            sp.orc_unwind_size = out_secs[oun_it->second].size;
        }
        if (sp.has_extable || sp.has_orc || sp.has_sort_needed_flag) {
            if (!gpu_run_sorttable(d_out_img, sp, err)) return false;
            cudaStreamSynchronize(0);
        }
    }
    res.timings.gpu_sorttable_ms = ms_since(t0);
    t0 = Clock::now();

    // 14. Fast Pinned D2H + ELF64 Finalization
    res.d_elf_ptr = nullptr;
    res.d2h_async_pending = false;
    res.host_elf_materialized = true;
    res.host_elf_state = HostElfState::Ready;
    res.vmlinux_d2h_bytes = 0;

    if (!opts.compact_skip_section.empty()) {
        // Compact raw sections output (no ELF headers needed, caller reads via res.out_sections)
        if (opts.reuse_pinned_out) {
            uint8_t* h_out = pool.h_out_img.ensure<uint8_t>(load_img_end ? load_img_end : 64);
            if (load_img_end > 0) cudaMemcpy(h_out, d_out_img, load_img_end, cudaMemcpyDeviceToHost);
            res.elf_ptr = h_out;
            res.elf_size = load_img_end;
        } else {
            res.elf_bytes.resize(load_img_end);
            if (load_img_end > 0) cudaMemcpy(res.elf_bytes.data(), d_out_img, load_img_end, cudaMemcpyDeviceToHost);
            res.elf_ptr = res.elf_bytes.data();
            res.elf_size = res.elf_bytes.size();
        }
        res.vmlinux_d2h_bytes = load_img_end;
    } else {
        std::vector<elf64::Shdr> shdrs;
        shdrs.push_back({});
        std::string shstrtab(1, '\0');
        auto add_shstr = [&](const std::string& s) -> uint32_t {
            uint32_t off = (uint32_t)shstrtab.size();
            shstrtab.append(s);
            shstrtab.push_back('\0');
            return off;
        };

        for (auto& os : out_secs) {
            bool keep_alloc = (os.sh_flags & elf64::SHF_ALLOC) && !os.is_info;
            bool keep_dbg   = os.is_non_alloc_progbits;
            if ((!keep_alloc && !keep_dbg) || os.size == 0) continue;
            os.elf_shndx = (uint32_t)shdrs.size();
            elf64::Shdr sh{};
            sh.sh_name = add_shstr(os.name);
            sh.sh_type = os.sh_type;
            sh.sh_flags = os.sh_flags;
            sh.sh_addr = os.vma;
            sh.sh_offset = (os.sh_type == elf64::SHT_NOBITS) ? std::min(os.file_off, load_img_end) : os.file_off;
            sh.sh_size = os.size;
            sh.sh_addralign = os.align;
            shdrs.push_back(sh);
        }

        std::vector<elf64::Sym> out_symtab;
        std::string out_strtab(1, '\0');
        uint64_t symtab_off = 0, strtab_off = 0;
        uint64_t tail_off = img_file_end;
        const bool do_emit_symtab = opts.emit_symtab && !opts.strip_all;

        if (do_emit_symtab) {
            out_symtab.push_back({});
            out_symtab.reserve(gsyms.size() + 1);
            for (const auto& g : gsyms) {
                elf64::Sym s{};
                s.st_name = (uint32_t)out_strtab.size();
                out_strtab.append(g.name.data(), g.name.size());
                out_strtab.push_back('\0');
                s.st_info = (uint8_t)((g.bind << 4) | (g.type & 0xf));
                if (g.is_abs) s.st_shndx = SHN_ABS_VAL;
                else if (g.out_sec_idx >= 0 && out_secs[g.out_sec_idx].elf_shndx > 0)
                    s.st_shndx = (uint16_t)out_secs[g.out_sec_idx].elf_shndx;
                else s.st_shndx = SHN_ABS_VAL;
                s.st_value = g.final_vma;
                s.st_size = g.size;
                out_symtab.push_back(s);
            }
            symtab_off = align_up(tail_off, 8);
            tail_off = symtab_off + out_symtab.size() * sizeof(elf64::Sym);
            strtab_off = tail_off;
            tail_off = strtab_off + out_strtab.size();

            uint32_t sym_shndx = (uint32_t)shdrs.size();
            elf64::Shdr symsh{};
            symsh.sh_name = add_shstr(".symtab");
            symsh.sh_type = elf64::SHT_SYMTAB;
            symsh.sh_offset = symtab_off;
            symsh.sh_size = out_symtab.size() * sizeof(elf64::Sym);
            symsh.sh_link = sym_shndx + 1;
            symsh.sh_info = 1;
            symsh.sh_addralign = 8;
            symsh.sh_entsize = sizeof(elf64::Sym);
            shdrs.push_back(symsh);

            elf64::Shdr strsh{};
            strsh.sh_name = add_shstr(".strtab");
            strsh.sh_type = elf64::SHT_STRTAB;
            strsh.sh_offset = strtab_off;
            strsh.sh_size = out_strtab.size();
            strsh.sh_addralign = 1;
            shdrs.push_back(strsh);
        }

        uint64_t shstrtab_off = tail_off;
        uint32_t shstrndx = (uint32_t)shdrs.size();
        {
            elf64::Shdr sh{};
            sh.sh_name = add_shstr(".shstrtab");
            sh.sh_type = elf64::SHT_STRTAB;
            sh.sh_offset = shstrtab_off;
            sh.sh_size = shstrtab.size();
            sh.sh_addralign = 1;
            shdrs.push_back(sh);
        }
        uint64_t shoff = align_up(shstrtab_off + shstrtab.size(), 8);
        uint64_t total_elf_size = shoff + shdrs.size() * sizeof(elf64::Shdr);

        elf64::Ehdr eh{};
        eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
        eh.e_ident[4] = 2; eh.e_ident[5] = 1; eh.e_ident[6] = 1;
        eh.e_type = opts.is_pie ? 3 : 2;
        eh.e_machine = elf64::EM_X86_64;
        eh.e_version = 1;
        eh.e_entry = entry_vaddr;
        eh.e_phoff = sizeof(elf64::Ehdr);
        eh.e_shoff = shoff;
        eh.e_ehsize = sizeof(elf64::Ehdr);
        eh.e_phentsize = sizeof(Elf64Phdr);
        eh.e_phnum = (uint16_t)phdrs.size();
        eh.e_shentsize = sizeof(elf64::Shdr);
        eh.e_shnum = (uint16_t)shdrs.size();
        eh.e_shstrndx = (uint16_t)shstrndx;

        bool can_vram_bz = opts.keep_vmlinux_in_vram && opts.reuse_pinned_out &&
                           (total_elf_size <= out_dev_buf.cap);
        if (can_vram_bz && opts.skip_host_vmlinux_d2h && !any_debug_insec) {
            // Single-D2H writev path: patch ELF header + phdrs (~344 B) and tail shstrtab + shdrs (~3 KB)
            // directly into d_out_img in VRAM and skip the redundant ~42-51 MB load-region D2H!
            pool.ensure_streams();
            const size_t hdr_bytes = sizeof(eh) + phdrs.size() * sizeof(Elf64Phdr);
            const size_t tail_bytes = (total_elf_size > load_img_end) ? (size_t)(total_elf_size - load_img_end) : 0;
            uint8_t* h_patch = pool.h_out_img.ensure<uint8_t>(
                std::max<size_t>(hdr_bytes + tail_bytes, 4096u), cudaHostAllocDefault);

            std::memcpy(h_patch, &eh, sizeof(eh));
            if (!phdrs.empty()) std::memcpy(h_patch + sizeof(eh), phdrs.data(), phdrs.size() * sizeof(Elf64Phdr));
            cudaMemcpyAsync(d_out_img, h_patch, hdr_bytes, cudaMemcpyHostToDevice, 0);

            if (tail_bytes > 0) {
                uint8_t* h_tail = h_patch + hdr_bytes;
                std::memset(h_tail, 0, tail_bytes);
                if (do_emit_symtab) {
                    std::memcpy(h_tail + (symtab_off - load_img_end), out_symtab.data(), out_symtab.size() * sizeof(elf64::Sym));
                    std::memcpy(h_tail + (strtab_off - load_img_end), out_strtab.data(), out_strtab.size());
                }
                std::memcpy(h_tail + (shstrtab_off - load_img_end), shstrtab.data(), shstrtab.size());
                std::memcpy(h_tail + (shoff - load_img_end), shdrs.data(), shdrs.size() * sizeof(elf64::Shdr));
                cudaMemcpyAsync(d_out_img + load_img_end, h_tail, tail_bytes, cudaMemcpyHostToDevice, 0);
            }
            cudaEventRecord(pool.ev_vmlinux_ready, 0);
            res.elf_ptr = nullptr;
            res.elf_size = total_elf_size;
            res.d_elf_ptr = d_out_img;
            res.d2h_async_pending = false;
            res.host_elf_materialized = false;
            res.host_elf_state = HostElfState::VramOnly;
            res.vmlinux_d2h_bytes = 0;
        } else if (can_vram_bz) {
            // Patch ELF header + phdrs (~344 B) and tail shstrtab + shdrs (~3 KB) directly into d_out_img in VRAM!
            // Then kick off async D2H on stream_vmlinux so GPU bzImage can run IMMEDIATELY on stream_bzimage!
            uint8_t* h_pin = pool.h_out_img.ensure<uint8_t>(total_elf_size, cudaHostAllocDefault);
            pool.ensure_streams();
            size_t hdr_bytes = sizeof(eh) + phdrs.size() * sizeof(Elf64Phdr);
            std::memcpy(h_pin, &eh, sizeof(eh));
            if (!phdrs.empty()) std::memcpy(h_pin + sizeof(eh), phdrs.data(), phdrs.size() * sizeof(Elf64Phdr));
            cudaMemcpyAsync(d_out_img, h_pin, hdr_bytes, cudaMemcpyHostToDevice, 0);

            if (total_elf_size > img_file_end) {
                size_t tail_bytes = (size_t)(total_elf_size - img_file_end);
                std::memset(h_pin + img_file_end, 0, tail_bytes);
                if (do_emit_symtab) {
                    std::memcpy(h_pin + symtab_off, out_symtab.data(), out_symtab.size() * sizeof(elf64::Sym));
                    std::memcpy(h_pin + strtab_off, out_strtab.data(), out_strtab.size());
                }
                std::memcpy(h_pin + shstrtab_off, shstrtab.data(), shstrtab.size());
                std::memcpy(h_pin + shoff, shdrs.data(), shdrs.size() * sizeof(elf64::Shdr));
                cudaMemcpyAsync(d_out_img + img_file_end, h_pin + img_file_end, tail_bytes, cudaMemcpyHostToDevice, 0);
            }
            cudaEventRecord(pool.ev_vmlinux_ready, 0);
            cudaStreamWaitEvent(pool.stream_vmlinux, pool.ev_vmlinux_ready, 0);
            // Only need to D2H [hdr_bytes .. img_file_end) since h_pin already has [0..hdr_bytes) and [img_file_end..total)!
            uint64_t d2h_bytes = 0;
            if (img_file_end > hdr_bytes) {
                d2h_bytes = img_file_end - hdr_bytes;
                cudaMemcpyAsync(h_pin + hdr_bytes, d_out_img + hdr_bytes, d2h_bytes,
                                cudaMemcpyDeviceToHost, pool.stream_vmlinux);
            }
            cudaEventRecord(pool.ev_vmlinux_d2h, pool.stream_vmlinux);
            res.elf_ptr = h_pin;
            res.elf_size = total_elf_size;
            res.d_elf_ptr = d_out_img;
            res.d2h_async_pending = true;
            res.host_elf_materialized = false;
            res.host_elf_state = HostElfState::AsyncD2hPending;
            res.vmlinux_d2h_bytes = d2h_bytes;
        } else {
            // Pinned DMA D2H (~2.0 ms for 40 MB at 20 GB/s!)
            uint8_t* h_pin = pool.h_out_img.ensure<uint8_t>(total_elf_size, cudaHostAllocDefault);
            if (img_file_end > 0) {
                cudaMemcpy(h_pin, d_out_img, img_file_end, cudaMemcpyDeviceToHost);
            }
            if (total_elf_size > img_file_end) {
                std::memset(h_pin + img_file_end, 0, total_elf_size - img_file_end);
            }

            std::memcpy(h_pin, &eh, sizeof(eh));
            if (!phdrs.empty()) std::memcpy(h_pin + sizeof(eh), phdrs.data(), phdrs.size() * sizeof(Elf64Phdr));
            if (do_emit_symtab) {
                std::memcpy(h_pin + symtab_off, out_symtab.data(), out_symtab.size() * sizeof(elf64::Sym));
                std::memcpy(h_pin + strtab_off, out_strtab.data(), out_strtab.size());
            }
            std::memcpy(h_pin + shstrtab_off, shstrtab.data(), shstrtab.size());
            std::memcpy(h_pin + shoff, shdrs.data(), shdrs.size() * sizeof(elf64::Shdr));

            if (opts.reuse_pinned_out) {
                res.elf_ptr = h_pin;
                res.elf_size = total_elf_size;
            } else {
                res.elf_bytes.resize(total_elf_size);
                std::memcpy(res.elf_bytes.data(), h_pin, total_elf_size);
                res.elf_ptr = res.elf_bytes.data();
                res.elf_size = total_elf_size;
            }
            res.host_elf_materialized = true;
            res.host_elf_state = HostElfState::Ready;
            res.vmlinux_d2h_bytes = img_file_end;
        }
    }

    res.entry_vaddr = entry_vaddr;
    res.num_objects = included_obj_count;
    res.num_input_sections = (uint32_t)in_secs.size();
    res.num_relocs = total_kept_relas;
    res.num_kallsyms = final_ksym_cnt;
    res.out_sections.clear();
    for (const auto& os : out_secs) {
        if (!(os.sh_flags & elf64::SHF_ALLOC) || os.size == 0 || os.is_info) continue;
        res.out_sections.push_back({os.name, os.sh_type, os.sh_flags, os.vma, os.lma, os.file_off, os.size, os.skipped_payload});
    }

    static const char* kExportSyms[] = {
        "_text", "_stext", "_etext", "__start_rodata", "__end_rodata",
        "__bss_start", "_end", "_head", "_ehead", "_data", "_edata",
        "startup_32", "startup_64", "phys_startup_64",
        "input_data", "input_data_end", "input_len", "output_len",
        "z_input_len", "z_output_len", "kernel_info",
        "kernel_text_size", "kernel_total_size",
        "__per_cpu_start", "__per_cpu_end", "__per_cpu_load",
        "kallsyms_num_syms", "kallsyms_names", "kallsyms_offsets", "kallsyms_relative_base"
    };
    res.symbols.clear();
    for (const char* nm : kExportSyms) {
        uint32_t gid = sym_map.find(nm);
        if (gid != FlatSymMap::kEmpty) res.symbols[nm] = gsyms[gid].final_vma;
    }

    // Optional: capture persistent incremental link plan (GPUCC_EXPERIMENTS=patch; zero cost when nullptr!)
    // Cleanly skip plan capture when DWARF .debug_* sections are active so patch falls back to full GPU link!
    if (opts.capture_plan_out && any_debug_insec) {
        opts.capture_plan_out->clear();
    }
    if (opts.capture_plan_out && opts.compact_skip_section.empty() && !any_debug_insec) {
        IncrementalLinkPlan& plan = *opts.capture_plan_out;
        plan.clear();
        bool lds_ok = false;
        klink_hash_lds_128(opts, plan.lds_hash_lo, plan.lds_hash_hi, lds_ok);
        if (lds_ok) {
            plan.valid = true;
            plan.max_page_size = opts.max_page_size;
            plan.is_pie = opts.is_pie;
            plan.build_id_sha1 = opts.build_id_sha1;
            plan.enable_kallsyms = opts.enable_kallsyms;
            plan.kallsyms_all_symbols = opts.kallsyms_all_symbols;
            plan.kallsyms_absolute_percpu = opts.kallsyms_absolute_percpu;
            plan.enable_sorttable = opts.enable_sorttable;
            plan.emit_symtab = opts.emit_symtab;
            plan.strip_debug = opts.strip_debug;
            plan.strip_all = opts.strip_all;
            plan.do_kallsyms = do_kallsyms;
            plan.has_lazy_archives = has_lazy_archives;
            plan.included_obj_count = included_obj_count;
            plan.total_r_hint = total_r_hint;
            if (opts.build_id_sha1 && !has_input_build_id && !in_secs.empty() &&
                !in_secs[0].discarded && in_secs[0].out_sec_idx >= 0) {
                plan.has_synthesized_build_id = true;
                plan.build_id_file_off = in_secs[0].out_file_off;
            }
            plan.entry_vaddr = entry_vaddr;
            plan.load_img_end = load_img_end;
            plan.total_elf_size = res.elf_size;
            plan.out_sections = res.out_sections;
            plan.exported_symbols = res.symbols;

            plan.global_sym_vma.reserve(gsyms.size() * 2);
            for (const auto& g : gsyms) {
                if (!g.name.empty()) {
                    plan.global_sym_vma[std::string(g.name)] = g.final_vma;
                }
            }

            plan.objs.resize(objs.size());
            struct CapTupleHash {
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

            parallel_for(objs.size(), opts.num_threads, [&](size_t b, size_t e, int) {
                for (size_t oi = b; oi < e; ++oi) {
                    const auto& o = objs[oi];
                    auto& rec = plan.objs[oi];
                    rec.name = o.name;
                    rec.whole_archive = tasks[oi].whole_archive;
                    rec.group_id = tasks[oi].group_id;
                    rec.included = o.included;
                    rec.obj_size = o.size;
                    if (o.data && o.size > 0) {
                        klink_hash_bytes_128(o.data, o.size, rec.obj_hash_lo, rec.obj_hash_hi);
                    }
                    rec.rela_count = o.relas.size();

                    CapTupleHash gdh, kch;
                    for (const auto& d : o.global_defs) {
                        rec.global_defs_count++;
                        gdh.mix_sv(d.name);
                        gdh.mix_u64(((uint64_t)d.shndx << 16) | ((uint64_t)d.bind << 8) | d.type);
                        gdh.mix_u64(d.value);
                        gdh.mix_u64(d.size);
                        if (d.name == "main_extable_sort_needed") rec.touches_sorttable = true;
                    }
                    rec.global_defs_hash_lo = gdh.lo;
                    rec.global_defs_hash_hi = gdh.hi;

                    if (do_kallsyms) {
                        for (const auto& c : o.ksym_cands) {
                            rec.ksym_cands_count++;
                            kch.mix_sv(c.name);
                            kch.mix_u64(((uint64_t)c.shndx << 16) | ((uint64_t)c.bind << 8) | c.type);
                            kch.mix_u64(c.value);
                        }
                        rec.ksym_cands_hash_lo = kch.lo;
                        rec.ksym_cands_hash_hi = kch.hi;
                    }

                    if (o.included && o.shdrs) {
                        rec.alloc_secs.reserve(8);
                        for (uint32_t si = 1; si < o.shnum; ++si) {
                            const auto& sh = o.shdrs[si];
                            if (!(sh.sh_flags & elf64::SHF_ALLOC)) continue;
                            const char* sn = (o.shstrtab && sh.sh_name < o.shstrtab_sz) ? (o.shstrtab + sh.sh_name) : "";
                            if (std::strcmp(sn, ".note.gnu.build-id") == 0) rec.has_input_build_id = true;
                            int32_t ii = (si < o.sec_to_insec.size()) ? o.sec_to_insec[si] : -1;
                            RetainedSecRecord sr;
                            sr.sec_idx = si;
                            sr.name = sn;
                            sr.sh_type = sh.sh_type;
                            sr.sh_flags = sh.sh_flags;
                            sr.size = sh.sh_size;
                            sr.align = sh.sh_addralign ? sh.sh_addralign : 1;
                            if (ii >= 0) {
                                const InputSec& is = in_secs[ii];
                                sr.discarded = is.discarded;
                                sr.out_sec_idx = is.out_sec_idx;
                                sr.out_vma = is.out_vma;
                                sr.out_file_off = is.out_file_off;
                                if (is.out_sec_idx >= 0) {
                                    const OutSec& os = out_secs[is.out_sec_idx];
                                    sr.out_is_nobits = (os.sh_type == elf64::SHT_NOBITS);
                                    sr.out_is_skipped = os.skipped_payload;
                                    if (os.name == "__ex_table" || os.name == ".orc_unwind_ip" || os.name == ".orc_unwind") {
                                        rec.touches_sorttable = true;
                                    }
                                }
                            }
                            rec.alloc_secs.push_back(std::move(sr));
                        }
                    }
                }
            });
        }
    }

    res.timings.d2h_finalize_ms = ms_since(t0);
    res.timings.total_ms = ms_since(t_total);
    return true;
}

bool materialize_vmlinux_to_host(KernelLinkResult& res, std::string& err) {
    if (res.host_elf_state == HostElfState::Ready && res.elf_ptr != nullptr) {
        res.host_elf_materialized = true;
        res.d2h_async_pending = false;
        return true;
    }
    auto& pool = KernelLinkPool::instance();
    if (res.host_elf_state == HostElfState::AsyncD2hPending) {
        if (pool.ev_vmlinux_d2h) {
            cudaError_t ce = cudaEventSynchronize(pool.ev_vmlinux_d2h);
            if (ce != cudaSuccess) {
                err = std::string("materialize_vmlinux_to_host: ev_vmlinux_d2h sync failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        res.d2h_async_pending = false;
        res.host_elf_materialized = true;
        res.host_elf_state = HostElfState::Ready;
        return true;
    }
    // HostElfState::VramOnly: wait for ev_vmlinux_ready (which guarantees H2D patches from h_out_img finished),
    // then synchronously D2H full d_elf_ptr[0..elf_size) into host pinned memory.
    if (!res.d_elf_ptr) {
        err = "materialize_vmlinux_to_host: d_elf_ptr is null in VramOnly state";
        return false;
    }
    if (pool.ev_vmlinux_ready) {
        cudaError_t ce = cudaEventSynchronize(pool.ev_vmlinux_ready);
        if (ce != cudaSuccess) {
            err = std::string("materialize_vmlinux_to_host: ev_vmlinux_ready sync failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    uint8_t* h_pin = pool.h_out_img.ensure<uint8_t>(res.elf_size ? res.elf_size : 64u, cudaHostAllocDefault);
    if (!h_pin) {
        err = "materialize_vmlinux_to_host: failed to allocate pinned host buffer";
        return false;
    }
    if (res.elf_size > 0) {
        cudaError_t ce = cudaMemcpy(h_pin, res.d_elf_ptr, res.elf_size, cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
            err = std::string("materialize_vmlinux_to_host: D2H copy failed: ") + cudaGetErrorString(ce);
            return false;
        }
        res.vmlinux_d2h_bytes += res.elf_size;
    }
    res.elf_ptr = h_pin;
    res.d2h_async_pending = false;
    res.host_elf_materialized = true;
    res.host_elf_state = HostElfState::Ready;
    return true;
}

bool verify_vram_view_against_elf64(
    const VramObjView& view,
    const uint8_t* elf_data,
    size_t elf_size,
    const std::string& obj_name,
    bool check_gpu_payloads,
    std::string& err)
{
    if (!view.valid || view.version != VRAM_OBJ_VIEW_VERSION) {
        err = "[VIEWS-VERIFY] invalid VramObjView header on " + obj_name;
        return false;
    }
    ParsedObj eo;
    eo.name = obj_name;
    eo.data = elf_data;
    eo.size = elf_size;
    if (!parse_elf_object(eo, true, false, err)) {
        err = "[VIEWS-VERIFY] parse_elf_object failed on " + obj_name + ": " + err;
        return false;
    }
    ParsedObj vo;
    vo.name = obj_name;
    if (!ingest_vram_view(vo, view, true, err)) {
        err = "[VIEWS-VERIFY] ingest_vram_view failed on " + obj_name + ": " + err;
        return false;
    }

    // 1. Compare normalized SHF_ALLOC section tuples + VRAM payload bytes
    std::vector<uint32_t> elf_alloc_secs;
    for (uint32_t si = 1; si < eo.shnum; ++si) {
        if (eo.shdrs[si].sh_flags & elf64::SHF_ALLOC) elf_alloc_secs.push_back(si);
    }
    std::vector<uint32_t> view_alloc_secs;
    for (uint32_t si = 1; si < view.num_secs; ++si) {
        if (view.secs[si].sh_flags & elf64::SHF_ALLOC) view_alloc_secs.push_back(si);
    }
    if (elf_alloc_secs != view_alloc_secs) {
        err = "[VIEWS-VERIFY] SHF_ALLOC section ordinal mismatch on " + obj_name +
              " (elf=" + std::to_string(elf_alloc_secs.size()) +
              " view=" + std::to_string(view_alloc_secs.size()) + ")";
        return false;
    }
    std::vector<uint8_t> tmp_pay;
    for (uint32_t si : elf_alloc_secs) {
        const auto& sh = eo.shdrs[si];
        const auto& sc = view.secs[si];
        std::string_view en(eo.shstrtab + sh.sh_name);
        std::string_view vn(view.shstrtab + sc.name_off, sc.name_len);
        uint64_t ealign = sh.sh_addralign ? sh.sh_addralign : 1;
        uint64_t valign = sc.sh_align ? sc.sh_align : 1;
        if (en != vn || sh.sh_type != sc.sh_type || sh.sh_flags != sc.sh_flags ||
            sh.sh_size != sc.sh_size || ealign != valign) {
            err = "[VIEWS-VERIFY] section mismatch on " + obj_name + " sec#" + std::to_string(si) +
                  " elf=(" + std::string(en) + ",t=" + std::to_string(sh.sh_type) + ",f=" + std::to_string(sh.sh_flags) +
                  ",sz=" + std::to_string(sh.sh_size) + ",al=" + std::to_string(ealign) + ")" +
                  " view=(" + std::string(vn) + ",t=" + std::to_string(sc.sh_type) + ",f=" + std::to_string(sc.sh_flags) +
                  ",sz=" + std::to_string(sc.sh_size) + ",al=" + std::to_string(valign) + ")";
            return false;
        }
        if (sc.sh_type == elf64::SHT_NOBITS || sc.sh_size == 0) {
            if (sc.d_ptr != nullptr) {
                err = "[VIEWS-VERIFY] non-null d_ptr on SHT_NOBITS/empty section " + std::string(vn) + " in " + obj_name;
                return false;
            }
        } else {
            if (sc.d_ptr == nullptr) {
                err = "[VIEWS-VERIFY] null d_ptr on non-empty PROGBITS section " + std::string(vn) + " in " + obj_name;
                return false;
            }
            if (check_gpu_payloads) {
                tmp_pay.resize((size_t)sc.sh_size);
                cudaError_t ce = cudaMemcpy(tmp_pay.data(), sc.d_ptr, (size_t)sc.sh_size, cudaMemcpyDeviceToHost);
                if (ce != cudaSuccess) {
                    err = "[VIEWS-VERIFY] cudaMemcpy failed reading payload of " + std::string(vn) + " in " + obj_name +
                          ": " + cudaGetErrorString(ce);
                    return false;
                }
                if (std::memcmp(tmp_pay.data(), elf_data + sh.sh_offset, (size_t)sc.sh_size) != 0) {
                    err = "[VIEWS-VERIFY] section payload byte mismatch on " + std::string(vn) + " in " + obj_name;
                    return false;
                }
            }
        }
    }

    // 2. Compare normalized symbol tuples (exact ordering, STB_LOCAL before global, duplicate local names)
    if (view.num_syms != eo.nsyms || view.sym_local_cnt != eo.sym_sh_info) {
        err = "[VIEWS-VERIFY] symtab count mismatch on " + obj_name +
              " elf=(" + std::to_string(eo.nsyms) + ",loc=" + std::to_string(eo.sym_sh_info) + ")" +
              " view=(" + std::to_string(view.num_syms) + ",loc=" + std::to_string(view.sym_local_cnt) + ")";
        return false;
    }
    for (uint32_t j = 0; j < eo.nsyms; ++j) {
        const auto& es = eo.syms[j];
        const auto& vs = view.syms[j];
        std::string_view enm = (es.st_name < eo.strtab_sz) ? std::string_view(eo.strtab + es.st_name) : std::string_view();
        std::string_view vnm = (vs.name_off < view.strtab_sz) ? std::string_view(view.strtab + vs.name_off, vs.name_len) : std::string_view();
        uint8_t ebind = es.st_info >> 4;
        uint8_t etype = es.st_info & 0xf;
        if (enm != vnm || ebind != vs.bind || etype != vs.type || es.st_other != vs.other ||
            es.st_shndx != vs.shndx || es.st_value != vs.value || es.st_size != vs.size) {
            err = "[VIEWS-VERIFY] symbol mismatch on " + obj_name + " sym#" + std::to_string(j) +
                  " elf=(" + std::string(enm) + ",b=" + std::to_string(ebind) + ",t=" + std::to_string(etype) +
                  ",sh=" + std::to_string(es.st_shndx) + ",v=" + std::to_string(es.st_value) + ",sz=" + std::to_string(es.st_size) + ")" +
                  " view=(" + std::string(vnm) + ",b=" + std::to_string(vs.bind) + ",t=" + std::to_string(vs.type) +
                  ",sh=" + std::to_string(vs.shndx) + ",v=" + std::to_string(vs.value) + ",sz=" + std::to_string(vs.size) + ")";
            return false;
        }
    }

    // 3. Compare normalized relocation tuples (exact order, signed r_addend)
    size_t v_rcnt = vo.rela_count();
    if (v_rcnt != eo.relas.size()) {
        err = "[VIEWS-VERIFY] rela count mismatch on " + obj_name +
              " elf=" + std::to_string(eo.relas.size()) + " view=" + std::to_string(v_rcnt);
        return false;
    }
    for (size_t k = 0; k < eo.relas.size(); ++k) {
        const auto& er = eo.relas[k];
        uint32_t vt = vo.use_view_relas ? view.relas[k].target_sec : vo.relas[k].target_sec;
        uint32_t vs = vo.use_view_relas ? view.relas[k].sym_idx    : vo.relas[k].sym_idx;
        uint32_t vy = vo.use_view_relas ? view.relas[k].r_type     : vo.relas[k].r_type;
        uint64_t vo_off = vo.use_view_relas ? view.relas[k].r_offset : vo.relas[k].r_offset;
        int64_t  va = vo.use_view_relas ? view.relas[k].r_addend   : vo.relas[k].r_addend;
        if (er.target_sec != vt || er.sym_idx != vs || er.r_type != vy ||
            er.r_offset != vo_off || er.r_addend != va) {
            err = "[VIEWS-VERIFY] rela mismatch on " + obj_name + " rela#" + std::to_string(k) +
                  " elf=(sec=" + std::to_string(er.target_sec) + ",sym=" + std::to_string(er.sym_idx) +
                  ",t=" + std::to_string(er.r_type) + ",off=" + std::to_string(er.r_offset) + ",add=" + std::to_string(er.r_addend) + ")" +
                  " view=(sec=" + std::to_string(vt) + ",sym=" + std::to_string(vs) +
                  ",t=" + std::to_string(vy) + ",off=" + std::to_string(vo_off) + ",add=" + std::to_string(va) + ")";
            return false;
        }
    }

    // 4. Compare derived linker sets (global_defs, ksym_cands, ref_global_sym_indices)
    if (eo.global_defs.size() != vo.global_defs.size()) {
        err = "[VIEWS-VERIFY] global_defs size mismatch on " + obj_name;
        return false;
    }
    for (size_t k = 0; k < eo.global_defs.size(); ++k) {
        const auto& a = eo.global_defs[k];
        const auto& b = vo.global_defs[k];
        if (a.name != b.name || a.sym_idx != b.sym_idx || a.shndx != b.shndx ||
            a.bind != b.bind || a.type != b.type || a.value != b.value || a.size != b.size) {
            err = "[VIEWS-VERIFY] global_defs mismatch at #" + std::to_string(k) + " on " + obj_name;
            return false;
        }
    }
    if (eo.ksym_cands.size() != vo.ksym_cands.size()) {
        err = "[VIEWS-VERIFY] ksym_cands size mismatch on " + obj_name;
        return false;
    }
    for (size_t k = 0; k < eo.ksym_cands.size(); ++k) {
        const auto& a = eo.ksym_cands[k];
        const auto& b = vo.ksym_cands[k];
        if (a.name != b.name || a.shndx != b.shndx || a.bind != b.bind || a.type != b.type || a.value != b.value) {
            err = "[VIEWS-VERIFY] ksym_cands mismatch at #" + std::to_string(k) + " on " + obj_name;
            return false;
        }
    }
    if (eo.ref_global_sym_indices != vo.ref_global_sym_indices) {
        err = "[VIEWS-VERIFY] ref_global_sym_indices mismatch on " + obj_name;
        return false;
    }
    return true;
}

} // namespace gpucc::klink
