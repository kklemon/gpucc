#include "linker/elf_archive_loader.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gpu_linker {

namespace {

inline bool has_sys_prefix(const std::string& p, const char* pfx, size_t plen) {
    return p.size() > plen && memcmp(p.data(), pfx, plen) == 0 && p[plen] == '/';
}

inline bool is_immutable_sys_lib_path(const std::string& p) {
    if (p.empty() || p[0] != '/') return false;
    return has_sys_prefix(p, "/usr/lib", 8) ||
           has_sys_prefix(p, "/usr/lib64", 10) ||
           has_sys_prefix(p, "/lib", 4) ||
           has_sys_prefix(p, "/lib64", 6);
}

struct CachedFileSig {
    dev_t  dev        = 0;
    ino_t  ino        = 0;
    off_t  size       = 0;
    time_t mtime_sec  = 0;
    long   mtime_nsec = 0;

    static bool capture(const std::string& p, CachedFileSig& out) {
        struct stat st{};
        if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
        out.dev        = st.st_dev;
        out.ino        = st.st_ino;
        out.size       = st.st_size;
        out.mtime_sec  = st.st_mtim.tv_sec;
        out.mtime_nsec = st.st_mtim.tv_nsec;
        return true;
    }
    bool equals(const CachedFileSig& o) const {
        return dev == o.dev && ino == o.ino && size == o.size &&
               mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec;
    }
};

struct CachedLinkArtifact {
    enum Kind : uint8_t { NONE = 0, REL_OBJ, DSO, ARCHIVE, LD_SCRIPT };
    Kind                                      kind = NONE;
    CachedFileSig                             sig{};
    std::shared_ptr<MappedFile>               mf;
    std::shared_ptr<const CachedObjSyms>      obj_syms;
    std::shared_ptr<const ParsedDsoData>      dso;
    std::shared_ptr<const ParsedArchiveData>  archive;
    std::vector<std::string>                  script_toks;
};

struct UserspaceLinkerCache {
    std::mutex mtx;
    bool       toolchain_inited = false;
    SystemToolchainPaths toolchain;
    std::unordered_map<std::string, CachedLinkArtifact> files;
    std::unordered_map<std::string, std::string>        sys_lib_lookup; // key: (is_static?"S:":"D:") + lib_name
};

UserspaceLinkerCache& get_userspace_linker_cache() {
    static UserspaceLinkerCache* s_cache = new UserspaceLinkerCache();
    return *s_cache;
}

std::vector<std::string> tokenize_ld_script(const uint8_t* data, size_t size) {
    std::vector<std::string> toks;
    size_t i = 0;
    while (i < size) {
        unsigned char c = data[i];
        if (std::isspace(c) || c == ',') { i++; continue; }
        if (c == '/' && i + 1 < size && data[i + 1] == '*') {
            i += 2;
            while (i + 1 < size && !(data[i] == '*' && data[i + 1] == '/')) i++;
            i = (i + 1 < size) ? i + 2 : size;
            continue;
        }
        if (c == '#') {
            while (i < size && data[i] != '\n') i++;
            continue;
        }
        if (c == '(' || c == ')' || c == ';') {
            toks.emplace_back(1, (char)c);
            i++;
            continue;
        }
        if (c == '"') {
            i++;
            size_t start = i;
            while (i < size && data[i] != '"') i++;
            toks.emplace_back(reinterpret_cast<const char*>(data + start), i - start);
            if (i < size) i++;
            continue;
        }
        size_t start = i;
        while (i < size) {
            unsigned char d = data[i];
            if (std::isspace(d) || d == '(' || d == ')' || d == ',' || d == ';') break;
            i++;
        }
        toks.emplace_back(reinterpret_cast<const char*>(data + start), i - start);
    }
    return toks;
}

inline bool file_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline bool dir_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

inline std::string dirname_of(const std::string& p) {
    size_t pos = p.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return p.substr(0, pos);
}

inline std::string basename_of(const std::string& p) {
    size_t pos = p.find_last_of('/');
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

inline uint32_t read_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

inline uint64_t read_be64(const uint8_t* p) {
    return ((uint64_t)read_be32(p) << 32) | (uint64_t)read_be32(p + 4);
}

inline uint64_t parse_ar_decimal(const char* s, size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (uint64_t)(s[i] - '0');
        } else if (s[i] == ' ') {
            break;
        }
    }
    return v;
}

inline bool is_elf_magic(const uint8_t* p, size_t sz) {
    return sz >= sizeof(elf64::Ehdr) &&
           p[0] == 0x7f && p[1] == 'E' && p[2] == 'L' && p[3] == 'F';
}

inline bool is_ar_magic(const uint8_t* p, size_t sz) {
    return sz >= 8 && memcmp(p, "!<arch>\n", 8) == 0;
}

inline bool is_thin_ar_magic(const uint8_t* p, size_t sz) {
    return sz >= 8 && memcmp(p, "!<thin>\n", 8) == 0;
}

std::string find_gcc_lib_dir() {
    const char* bases[] = {
        "/usr/lib/gcc/x86_64-linux-gnu",
        "/usr/lib64/gcc/x86_64-linux-gnu",
        "/usr/lib/gcc/x86_64-pc-linux-gnu",
        "/usr/lib/gcc/x86_64-redhat-linux",
    };
    int best_ver = -1;
    std::string best_dir;
    for (const char* base : bases) {
        DIR* d = ::opendir(base);
        if (!d) continue;
        while (struct dirent* e = ::readdir(d)) {
            if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
            int v = std::atoi(e->d_name);
            std::string cand = std::string(base) + "/" + e->d_name;
            if (file_exists(cand + "/crtbegin.o") && v > best_ver) {
                best_ver = v;
                best_dir = cand;
            }
        }
        ::closedir(d);
        if (!best_dir.empty()) break;
    }
    return best_dir;
}

} // namespace

// ============================================================
// MappedFile
// ============================================================
MappedFile::~MappedFile() {
    if (data && size > 0) {
        ::munmap(const_cast<uint8_t*>(data), size);
    }
    if (fd >= 0) {
        ::close(fd);
    }
}

MappedFile::MappedFile(MappedFile&& o) noexcept
    : path(std::move(o.path)), data(o.data), size(o.size), fd(o.fd) {
    o.data = nullptr;
    o.size = 0;
    o.fd   = -1;
}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
    if (this != &o) {
        if (data && size > 0) ::munmap(const_cast<uint8_t*>(data), size);
        if (fd >= 0) ::close(fd);
        path = std::move(o.path);
        data = o.data;
        size = o.size;
        fd   = o.fd;
        o.data = nullptr;
        o.size = 0;
        o.fd   = -1;
    }
    return *this;
}

bool MappedFile::open_readonly(const std::string& p, std::string& err) {
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open file '" + p + "'";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = "cannot stat file '" + p + "'";
        ::close(fd);
        fd = -1;
        return false;
    }
    path = p;
    size = (size_t)st.st_size;
    if (size == 0) {
        data = nullptr;
        return true;
    }
    void* mapped = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        err = "mmap failed for '" + p + "'";
        ::close(fd);
        fd = -1;
        return false;
    }
    data = static_cast<const uint8_t*>(mapped);
    return true;
}

// ============================================================
// System Toolchain Discovery (cached once per process!)
// ============================================================
SystemToolchainPaths discover_system_toolchain() {
    auto& cache = get_userspace_linker_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mtx);
        if (cache.toolchain_inited) return cache.toolchain;
    }

    SystemToolchainPaths sys;
    std::string gcc_dir = find_gcc_lib_dir();

    const char* crt_dirs[] = {
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/lib/x86_64-linux-gnu",
        "/lib64",
    };
    auto find_in = [](const char* const* dirs, size_t n, const char* fname) -> std::string {
        for (size_t i = 0; i < n; i++) {
            std::string cand = std::string(dirs[i]) + "/" + fname;
            if (file_exists(cand)) return cand;
        }
        return {};
    };

    sys.crt1  = find_in(crt_dirs, 5, "crt1.o");
    sys.Scrt1 = find_in(crt_dirs, 5, "Scrt1.o");
    if (sys.Scrt1.empty()) sys.Scrt1 = sys.crt1;
    sys.crti  = find_in(crt_dirs, 5, "crti.o");
    sys.crtn  = find_in(crt_dirs, 5, "crtn.o");

    if (!gcc_dir.empty()) {
        if (file_exists(gcc_dir + "/crtbegin.o"))  sys.crtbegin  = gcc_dir + "/crtbegin.o";
        if (file_exists(gcc_dir + "/crtbeginS.o")) sys.crtbeginS = gcc_dir + "/crtbeginS.o";
        if (file_exists(gcc_dir + "/crtbeginT.o")) sys.crtbeginT = gcc_dir + "/crtbeginT.o";
        if (file_exists(gcc_dir + "/crtend.o"))    sys.crtend    = gcc_dir + "/crtend.o";
        if (file_exists(gcc_dir + "/crtendS.o"))   sys.crtendS   = gcc_dir + "/crtendS.o";
    }
    if (sys.crtbegin.empty())  sys.crtbegin  = find_in(crt_dirs, 5, "crtbegin.o");
    if (sys.crtbeginS.empty()) sys.crtbeginS = find_in(crt_dirs, 5, "crtbeginS.o");
    if (sys.crtbeginS.empty()) sys.crtbeginS = sys.crtbegin;
    if (sys.crtbeginT.empty()) sys.crtbeginT = sys.crtbegin;
    if (sys.crtend.empty())    sys.crtend    = find_in(crt_dirs, 5, "crtend.o");
    if (sys.crtendS.empty())   sys.crtendS   = find_in(crt_dirs, 5, "crtendS.o");
    if (sys.crtendS.empty())   sys.crtendS   = sys.crtend;

    const char* ld_cands[] = {
        "/lib64/ld-linux-x86-64.so.2",
        "/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
    };
    for (const char* c : ld_cands) {
        if (file_exists(c)) { sys.dynamic_linker = c; break; }
    }
    if (sys.dynamic_linker.empty()) sys.dynamic_linker = "/lib64/ld-linux-x86-64.so.2";

    if (!gcc_dir.empty() && dir_exists(gcc_dir)) sys.sys_lib_dirs.push_back(gcc_dir);
    for (const char* d : crt_dirs) {
        if (dir_exists(d)) sys.sys_lib_dirs.push_back(d);
    }

    {
        std::lock_guard<std::mutex> lk(cache.mtx);
        cache.toolchain        = sys;
        cache.toolchain_inited = true;
    }
    return sys;
}

// ============================================================
// Quick Host ET_REL Symbol Scanner (for lazy archive closure)
// ============================================================
bool scan_et_rel_symbols_host(
    const uint8_t*            buf,
    size_t                    size,
    std::vector<std::string>& out_defined,
    std::vector<std::string>& out_undef_strong,
    std::vector<std::string>& out_undef_weak)
{
    if (!is_elf_magic(buf, size)) return false;
    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(buf);
    if (eh->e_type != ET_REL || eh->e_machine != elf64::EM_X86_64) return false;
    if (eh->e_shoff == 0 || eh->e_shoff >= size) return false;

    const auto* sh = reinterpret_cast<const elf64::Shdr*>(buf + eh->e_shoff);
    uint32_t nsh = eh->e_shnum;
    if (nsh == 0 && eh->e_shoff + sizeof(elf64::Shdr) <= size) {
        nsh = (uint32_t)sh[0].sh_size;
    }
    if (eh->e_shoff + (size_t)nsh * sizeof(elf64::Shdr) > size) return false;

    int symtab_idx = -1;
    int shndx_ext_idx = -1;
    for (uint32_t i = 0; i < nsh; i++) {
        if (sh[i].sh_type == elf64::SHT_SYMTAB) symtab_idx = (int)i;
        else if (sh[i].sh_type == SHT_SYMTAB_SHNDX) shndx_ext_idx = (int)i;
    }
    if (symtab_idx < 0) return true;
    const auto& sym_sh = sh[symtab_idx];
    if (sym_sh.sh_offset + sym_sh.sh_size > size) return false;
    if (sym_sh.sh_link >= nsh) return false;
    const auto& str_sh = sh[sym_sh.sh_link];
    if (str_sh.sh_offset + str_sh.sh_size > size) return false;

    const auto* syms = reinterpret_cast<const elf64::Sym*>(buf + sym_sh.sh_offset);
    uint32_t nsyms = (uint32_t)(sym_sh.sh_size / sizeof(elf64::Sym));
    const char* strtab = reinterpret_cast<const char*>(buf + str_sh.sh_offset);
    size_t strtab_sz = (size_t)str_sh.sh_size;
    const uint32_t* xshndx = nullptr;
    if (shndx_ext_idx >= 0 && sh[shndx_ext_idx].sh_offset + sh[shndx_ext_idx].sh_size <= size) {
        xshndx = reinterpret_cast<const uint32_t*>(buf + sh[shndx_ext_idx].sh_offset);
    }

    // Determine which symbols are actually referenced by relocations in SHF_ALLOC sections
    std::vector<uint8_t> sym_ref(nsyms, 0);
    for (uint32_t i = 0; i < nsh; i++) {
        if (sh[i].sh_type != elf64::SHT_RELA) continue;
        uint32_t target = sh[i].sh_info;
        if (target >= nsh) continue;
        if ((sh[target].sh_flags & elf64::SHF_ALLOC) == 0) continue;
        if (sh[i].sh_offset + sh[i].sh_size > size) continue;
        const auto* rels = reinterpret_cast<const elf64::Rela*>(buf + sh[i].sh_offset);
        uint32_t nr = (uint32_t)(sh[i].sh_size / sizeof(elf64::Rela));
        for (uint32_t r = 0; r < nr; r++) {
            uint32_t si = (uint32_t)(rels[r].r_info >> 32);
            if (si < nsyms) sym_ref[si] = 1;
        }
    }

    for (uint32_t i = 1; i < nsyms; i++) {
        const auto& s = syms[i];
        uint8_t bind = s.st_info >> 4;
        if (bind == elf64::STB_LOCAL) continue;
        if (s.st_name == 0 || s.st_name >= strtab_sz) continue;
        const char* nm = strtab + s.st_name;
        if (!nm[0]) continue;
        uint32_t shndx = s.st_shndx;
        if (shndx == SHN_XINDEX && xshndx) shndx = xshndx[i];

        if (shndx != elf64::SHN_UNDEF) {
            out_defined.emplace_back(nm);
        } else if (bind == elf64::STB_GLOBAL) {
            // Standard ELF/GNU ld rule: any STB_GLOBAL SHN_UNDEF triggers archive extraction
            // (required by glibc static libc.a e.g. stdio.o -> _IO_file_doallocate).
            out_undef_strong.emplace_back(nm);
        } else if (sym_ref[i]) {
            out_undef_weak.emplace_back(nm);
        }
    }
    return true;
}

// ============================================================
// InputLoader
// ============================================================
InputLoader::InputLoader(const GpuLinkRequest& req) : req_(req) {
    sys_ = discover_system_toolchain();
    for (const auto& d : req_.library_paths) {
        search_dirs_.push_back(d);
    }
    for (const auto& d : sys_.sys_lib_dirs) {
        search_dirs_.push_back(d);
    }
}

std::string InputLoader::find_library_file(const std::string& lib_name) const {
    if (!lib_name.empty() && lib_name[0] == ':') {
        std::string exact = lib_name.substr(1);
        if (file_exists(exact)) return exact;
        for (const auto& d : search_dirs_) {
            std::string cand = d + "/" + exact;
            if (file_exists(cand)) return cand;
        }
        return {};
    }
    if (req_.library_paths.empty()) {
        std::string lkey = (req_.is_static ? "S:" : "D:") + lib_name;
        auto& cache = get_userspace_linker_cache();
        {
            std::lock_guard<std::mutex> lk(cache.mtx);
            auto it = cache.sys_lib_lookup.find(lkey);
            if (it != cache.sys_lib_lookup.end()) return it->second;
        }
        std::string found;
        for (const auto& d : search_dirs_) {
            if (!req_.is_static) {
                std::string so_cand = d + "/lib" + lib_name + ".so";
                if (file_exists(so_cand)) { found = std::move(so_cand); break; }
            }
            std::string a_cand = d + "/lib" + lib_name + ".a";
            if (file_exists(a_cand)) { found = std::move(a_cand); break; }
        }
        if (!found.empty() && is_immutable_sys_lib_path(found)) {
            std::lock_guard<std::mutex> lk(cache.mtx);
            cache.sys_lib_lookup.emplace(std::move(lkey), found);
        }
        return found;
    }
    for (const auto& d : search_dirs_) {
        if (!req_.is_static) {
            std::string so_cand = d + "/lib" + lib_name + ".so";
            if (file_exists(so_cand)) return so_cand;
        }
        std::string a_cand = d + "/lib" + lib_name + ".a";
        if (file_exists(a_cand)) return a_cand;
    }
    return {};
}

bool InputLoader::parse_archive_data(
    std::shared_ptr<MappedFile> mf,
    bool                        is_thin,
    ParsedArchiveData&          ar,
    std::string&                err)
{
    ar.path    = mf->path;
    ar.dir     = dirname_of(mf->path);
    ar.is_thin = is_thin;
    ar.file    = mf;

    const uint8_t* data = mf->data;
    size_t         size = mf->size;
    if (size <= 8) return true; // Empty archive (e.g., Ubuntu's 8-byte libpthread.a!)

    const uint8_t* symtab_ptr = nullptr;
    size_t         symtab_sz  = 0;
    bool           symtab_64  = false;
    const char*    longnames  = nullptr;
    size_t         longnames_sz = 0;

    std::unordered_map<uint64_t, uint32_t> off_to_member;

    size_t pos = 8;
    while (pos + 60 <= size) {
        if (pos & 1u) pos++;
        if (pos + 60 > size) break;
        const char* hdr = reinterpret_cast<const char*>(data + pos);
        if (hdr[58] != '`' || hdr[59] != '\n') {
            err = "malformed ar member header in '" + ar.path + "'";
            return false;
        }
        uint64_t mem_hdr_off = pos;
        uint64_t mem_size = parse_ar_decimal(hdr + 48, 10);
        size_t payload_off = pos + 60;

        bool is_symtab   = (hdr[0] == '/' && hdr[1] == ' ');
        bool is_symtab64 = (memcmp(hdr, "/SYM64/", 7) == 0);
        bool is_strtab   = (hdr[0] == '/' && hdr[1] == '/' && hdr[2] == ' ');

        if (is_symtab || is_symtab64) {
            if (payload_off + mem_size > size) break;
            if (!symtab_ptr) {
                symtab_ptr = data + payload_off;
                symtab_sz  = (size_t)mem_size;
                symtab_64  = is_symtab64;
            }
            pos = payload_off + (size_t)mem_size;
            continue;
        }
        if (is_strtab) {
            if (payload_off + mem_size > size) break;
            longnames    = reinterpret_cast<const char*>(data + payload_off);
            longnames_sz = (size_t)mem_size;
            pos = payload_off + (size_t)mem_size;
            continue;
        }

        // Decode member name
        std::string mname;
        if (hdr[0] == '/' && hdr[1] >= '0' && hdr[1] <= '9' && longnames) {
            uint64_t noff = parse_ar_decimal(hdr + 1, 15);
            if (noff < longnames_sz) {
                size_t end = (size_t)noff;
                while (end < longnames_sz && longnames[end] != '\n' && longnames[end] != '\0') {
                    end++;
                }
                if (end > (size_t)noff && longnames[end - 1] == '/') end--;
                mname.assign(longnames + noff, end - (size_t)noff);
            }
        } else {
            size_t len = 16;
            while (len > 0 && hdr[len - 1] == ' ') len--;
            if (len > 0 && hdr[len - 1] == '/') len--;
            mname.assign(hdr, len);
        }

        ArchiveMember m;
        m.raw_name  = mname;
        m.name      = basename_of(ar.path) + "(" + mname + ")";
        m.data_off  = payload_off;
        m.data_size = mem_size;
        m.is_thin   = is_thin;

        uint32_t midx = (uint32_t)ar.members.size();
        ar.members.push_back(std::move(m));
        off_to_member[mem_hdr_off] = midx;

        if (is_thin) {
            pos = payload_off;
        } else {
            if (payload_off + mem_size > size) break;
            pos = payload_off + (size_t)mem_size;
        }
    }

    // Parse GNU symbol table index ('/' or '/SYM64/') for O(1) lookup
    if (symtab_ptr && symtab_sz >= (symtab_64 ? 8 : 4)) {
        uint64_t nsyms = symtab_64 ? read_be64(symtab_ptr) : read_be32(symtab_ptr);
        size_t ent_sz = symtab_64 ? 8 : 4;
        size_t offs_end = ent_sz + (size_t)nsyms * ent_sz;
        if (offs_end <= symtab_sz) {
            ar.sym_to_member.reserve((size_t)nsyms);
            const char* names_cur = reinterpret_cast<const char*>(symtab_ptr + offs_end);
            const char* names_end = reinterpret_cast<const char*>(symtab_ptr + symtab_sz);
            for (uint64_t i = 0; i < nsyms && names_cur < names_end; i++) {
                uint64_t moff = symtab_64
                                    ? read_be64(symtab_ptr + 8 + i * 8)
                                    : (uint64_t)read_be32(symtab_ptr + 4 + i * 4);
                const char* nul = static_cast<const char*>(
                    memchr(names_cur, '\0', (size_t)(names_end - names_cur)));
                size_t nlen = nul ? (size_t)(nul - names_cur) : (size_t)(names_end - names_cur);
                auto it = off_to_member.find(moff);
                if (it != off_to_member.end() && nlen > 0) {
                    ar.sym_to_member.emplace(std::string(names_cur, nlen), it->second);
                }
                names_cur = nul ? (nul + 1) : names_end;
            }
        }
    } else if (!ar.members.empty()) {
        // Fallback: archive without '/' index — scan member symbol tables directly
        for (uint32_t mi = 0; mi < ar.members.size(); mi++) {
            const ArchiveMember& m = ar.members[mi];
            const uint8_t* mptr = nullptr;
            size_t msz = 0;
            std::shared_ptr<MappedFile> tf;
            if (m.is_thin) {
                std::string full_path = m.raw_name;
                if (full_path.empty() || full_path[0] != '/') full_path = ar.dir + "/" + full_path;
                tf = std::make_shared<MappedFile>();
                std::string tmp_err;
                if (!tf->open_readonly(full_path, tmp_err)) continue;
                mptr = tf->data; msz = tf->size;
            } else if (m.data_off + m.data_size <= ar.file->size) {
                mptr = ar.file->data + m.data_off; msz = (size_t)m.data_size;
            }
            if (!mptr || msz == 0) continue;
            std::vector<std::string> defs, us, uw;
            if (scan_et_rel_symbols_host(mptr, msz, defs, us, uw)) {
                for (auto& d : defs) ar.sym_to_member.emplace(std::move(d), mi);
            }
        }
    }
    return true;
}

bool InputLoader::extract_archive_member(
    LoadedArchive& ar,
    uint32_t       mem_idx,
    LoadedObj&     out_obj,
    std::string&   err)
{
    if (!ar.data || mem_idx >= ar.data->members.size()) return false;
    const ArchiveMember& m = ar.data->members[mem_idx];
    out_obj.name    = m.name;
    out_obj.d_bytes = nullptr;
    out_obj.is_crt  = false;

    if (m.is_thin) {
        std::string full_path = m.raw_name;
        if (full_path.empty() || full_path[0] != '/') {
            full_path = ar.data->dir + "/" + full_path;
        }
        auto tf = std::make_shared<MappedFile>();
        if (!tf->open_readonly(full_path, err)) return false;
        out_obj.h_bytes = tf->data;
        out_obj.size    = tf->size;
        ar.thin_files.push_back(tf);
        return true;
    }

    if (m.data_off + m.data_size > ar.data->file->size) {
        err = "archive member out of bounds: " + m.name;
        return false;
    }
    out_obj.h_bytes = ar.data->file->data + m.data_off;
    out_obj.size    = (size_t)m.data_size;
    return true;
}

bool InputLoader::parse_dso_data(
    const MappedFile& mf,
    ParsedDsoData&    dso,
    std::string&      err)
{
    const uint8_t* buf = mf.data;
    size_t         sz  = mf.size;
    if (!is_elf_magic(buf, sz)) {
        err = "not a valid ELF shared object: " + mf.path;
        return false;
    }
    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(buf);
    if (eh->e_shoff == 0 || eh->e_shoff >= sz) {
        err = "shared object missing section headers: " + mf.path;
        return false;
    }
    const auto* sh = reinterpret_cast<const elf64::Shdr*>(buf + eh->e_shoff);
    uint32_t nsh = eh->e_shnum;
    if (nsh == 0 && eh->e_shoff + sizeof(elf64::Shdr) <= sz) nsh = (uint32_t)sh[0].sh_size;
    if (eh->e_shoff + (size_t)nsh * sizeof(elf64::Shdr) > sz) {
        err = "truncated section headers in " + mf.path;
        return false;
    }

    dso.path   = mf.path;
    dso.soname = basename_of(mf.path);

    int dynsym_idx = -1;
    int versym_idx = -1;
    int dynamic_idx = -1;
    for (uint32_t i = 0; i < nsh; i++) {
        if (sh[i].sh_type == SHT_DYNSYM)          dynsym_idx  = (int)i;
        else if (sh[i].sh_type == SHT_GNU_VERSYM) versym_idx  = (int)i;
        else if (sh[i].sh_type == SHT_DYNAMIC)    dynamic_idx = (int)i;
    }

    // Read DT_SONAME, DT_NEEDED, DT_RPATH / DT_RUNPATH from SHT_DYNAMIC
    if (dynamic_idx >= 0 && sh[dynamic_idx].sh_link < nsh) {
        const auto& dyn_sh = sh[dynamic_idx];
        const auto& dstr_sh = sh[dyn_sh.sh_link];
        if (dyn_sh.sh_offset + dyn_sh.sh_size <= sz &&
            dstr_sh.sh_offset + dstr_sh.sh_size <= sz) {
            const auto* dyns = reinterpret_cast<const Elf64_Dyn*>(buf + dyn_sh.sh_offset);
            size_t ndyn = (size_t)(dyn_sh.sh_size / sizeof(Elf64_Dyn));
            const char* dstr = reinterpret_cast<const char*>(buf + dstr_sh.sh_offset);
            auto split_colon = [&](const std::string& s) {
                size_t pos = 0;
                while (pos <= s.size()) {
                    size_t c = s.find(':', pos);
                    std::string tok = (c == std::string::npos) ? s.substr(pos) : s.substr(pos, c - pos);
                    if (!tok.empty()) dso.rpaths.push_back(std::move(tok));
                    if (c == std::string::npos) break;
                    pos = c + 1;
                }
            };
            for (size_t i = 0; i < ndyn; i++) {
                if (dyns[i].d_tag == DT_NULL) break;
                if (dyns[i].d_tag == DT_SONAME && dyns[i].d_val < dstr_sh.sh_size) {
                    dso.soname = dstr + dyns[i].d_val;
                } else if (dyns[i].d_tag == DT_NEEDED && dyns[i].d_val < dstr_sh.sh_size) {
                    dso.needed.emplace_back(dstr + dyns[i].d_val);
                } else if ((dyns[i].d_tag == DT_RPATH || dyns[i].d_tag == DT_RUNPATH) &&
                           dyns[i].d_val < dstr_sh.sh_size) {
                    split_colon(dstr + dyns[i].d_val);
                }
            }
        }
    }

    if (dynsym_idx < 0 || sh[dynsym_idx].sh_link >= nsh) return true;
    const auto& sym_sh = sh[dynsym_idx];
    const auto& str_sh = sh[sym_sh.sh_link];
    if (sym_sh.sh_offset + sym_sh.sh_size > sz ||
        str_sh.sh_offset + str_sh.sh_size > sz) return false;

    const auto* syms = reinterpret_cast<const elf64::Sym*>(buf + sym_sh.sh_offset);
    uint32_t nsyms = (uint32_t)(sym_sh.sh_size / sizeof(elf64::Sym));
    const char* strtab = reinterpret_cast<const char*>(buf + str_sh.sh_offset);
    size_t strtab_sz = (size_t)str_sh.sh_size;

    const uint16_t* versyms = nullptr;
    if (versym_idx >= 0 &&
        sh[versym_idx].sh_offset + (size_t)nsyms * sizeof(uint16_t) <= sz) {
        versyms = reinterpret_cast<const uint16_t*>(buf + sh[versym_idx].sh_offset);
    }

    dso.exports.reserve(nsyms);
    for (uint32_t i = 1; i < nsyms; i++) {
        const auto& s = syms[i];
        uint8_t bind = s.st_info >> 4;
        uint8_t type = s.st_info & 0xf;
        uint8_t vis  = s.st_other & 0x3;
        if (bind != elf64::STB_GLOBAL && bind != elf64::STB_WEAK) continue;
        if (s.st_name == 0 || s.st_name >= strtab_sz) continue;
        const char* nm = strtab + s.st_name;
        if (!nm[0]) continue;
        if (s.st_shndx == elf64::SHN_UNDEF) {
            dso.undefs.emplace(nm);
            continue;
        }
        if (vis == STV_HIDDEN || vis == STV_INTERNAL) continue;

        bool is_default = true;
        if (versyms) {
            uint16_t v = versyms[i];
            if (v == 0) continue;
            if (v & 0x8000u) is_default = false;
        }

        DsoExportSym exp;
        exp.name           = nm;
        exp.st_value       = s.st_value;
        exp.st_size        = s.st_size;
        exp.st_shndx       = s.st_shndx;
        exp.st_type        = type;
        exp.st_bind        = bind;
        exp.is_default_ver = is_default;

        auto it = dso.exports.find(exp.name);
        if (it == dso.exports.end()) {
            dso.exports.emplace(exp.name, exp);
        } else {
            bool better = (!it->second.is_default_ver && exp.is_default_ver) ||
                          (it->second.is_default_ver == exp.is_default_ver &&
                           it->second.st_bind == elf64::STB_WEAK && exp.st_bind == elf64::STB_GLOBAL);
            if (better) it->second = exp;
        }

        if (type == elf64::STT_OBJECT && s.st_size > 0 && is_default) {
            uint64_t akey = ((uint64_t)s.st_shndx << 48) ^ s.st_value;
            auto& vec = dso.obj_addr_aliases[akey];
            if (std::find(vec.begin(), vec.end(), exp.name) == vec.end()) {
                vec.push_back(exp.name);
            }
        }
    }
    return true;
}

bool InputLoader::parse_ld_script_tokens(
    const std::string&              script_path,
    const std::vector<std::string>& toks,
    bool                            whole_archive,
    bool                            as_needed,
    int32_t                         parent_group_id,
    std::vector<LoadedObj>&         direct_objs,
    std::vector<GpuLinkDiag>&       diags)
{
    std::string sdir = dirname_of(script_path);
    auto resolve_script_entry = [&](const std::string& tok) -> std::string {
        if (tok.size() > 2 && tok[0] == '-' && tok[1] == 'l') {
            return find_library_file(tok.substr(2));
        }
        if (!tok.empty() && tok[0] == '/') {
            if (is_immutable_sys_lib_path(tok)) {
                auto& cache = get_userspace_linker_cache();
                std::lock_guard<std::mutex> lk(cache.mtx);
                if (cache.files.count(tok)) return tok;
            }
            if (file_exists(tok)) return tok;
        }
        std::string rel = sdir + "/" + tok;
        if (file_exists(rel)) return rel;
        for (const auto& d : search_dirs_) {
            std::string cand = d + "/" + tok;
            if (file_exists(cand)) return cand;
        }
        return tok;
    };

    bool recognized = false;
    size_t pos = 0;
    auto parse_list = [&](auto&& self, bool cur_as_needed, int32_t cur_group) -> bool {
        if (pos >= toks.size() || toks[pos] != "(") return false;
        pos++; // skip '('
        while (pos < toks.size() && toks[pos] != ")") {
            const std::string& t = toks[pos];
            if (t == "AS_NEEDED") {
                pos++;
                if (!self(self, true, cur_group)) return false;
                continue;
            }
            pos++;
            std::string resolved = resolve_script_entry(t);
            if (resolved.empty()) {
                diags.push_back({GpuLinkDiag::ERROR,
                    "cannot find '" + t + "' referenced by linker script '" + script_path + "'",
                    script_path, "", 0, ""});
                return false;
            }
            if (!process_file_path(resolved, whole_archive, cur_as_needed, cur_group, false, direct_objs, diags)) {
                return false;
            }
        }
        if (pos < toks.size() && toks[pos] == ")") pos++;
        return true;
    };

    while (pos < toks.size()) {
        const std::string& kw = toks[pos++];
        if (kw == "OUTPUT_FORMAT" || kw == "OUTPUT_ARCH" || kw == "ENTRY") {
            recognized = true;
            if (pos < toks.size() && toks[pos] == "(") {
                int depth = 0;
                do {
                    if (toks[pos] == "(") depth++;
                    else if (toks[pos] == ")") depth--;
                    pos++;
                } while (pos < toks.size() && depth > 0);
            }
        } else if (kw == "GROUP") {
            recognized = true;
            int32_t gid = (parent_group_id >= 0) ? parent_group_id : next_group_id_++;
            if (!parse_list(parse_list, as_needed, gid)) return false;
        } else if (kw == "INPUT") {
            recognized = true;
            if (!parse_list(parse_list, as_needed, parent_group_id)) return false;
        }
    }

    if (!recognized) {
        diags.push_back({GpuLinkDiag::ERROR,
            "unrecognized file format (not ELF64, ar archive, or GROUP/INPUT script): '" + script_path + "'",
            script_path, "", 0, ""});
        return false;
    }
    return true;
}

bool InputLoader::process_file_path(
    const std::string&        path,
    bool                      whole_archive,
    bool                      as_needed,
    int32_t                   group_id,
    bool                      is_crt,
    std::vector<LoadedObj>&   direct_objs,
    std::vector<GpuLinkDiag>& diags)
{
    const bool sys_immut = is_immutable_sys_lib_path(path);
    auto& cache = get_userspace_linker_cache();

    CachedLinkArtifact art;
    bool cache_hit = false;
    CachedFileSig disk_sig{};
    bool have_sig = false;

    {
        std::lock_guard<std::mutex> lk(cache.mtx);
        auto it = cache.files.find(path);
        if (it != cache.files.end()) {
            if (sys_immut) {
                art = it->second;
                cache_hit = true;
            } else {
                if (CachedFileSig::capture(path, disk_sig)) {
                    have_sig = true;
                    if (it->second.sig.equals(disk_sig)) {
                        art = it->second;
                        cache_hit = true;
                    }
                }
            }
        }
    }

    if (!cache_hit) {
        if (!have_sig && !CachedFileSig::capture(path, disk_sig)) {
            diags.push_back({GpuLinkDiag::ERROR, "cannot open file '" + path + "'", path, "", 0, ""});
            return false;
        }
        auto mf = std::make_shared<MappedFile>();
        std::string err;
        if (!mf->open_readonly(path, err)) {
            diags.push_back({GpuLinkDiag::ERROR, err, path, "", 0, ""});
            return false;
        }
        art.sig = disk_sig;
        art.mf  = mf;

        if (is_elf_magic(mf->data, mf->size)) {
            const auto* eh = reinterpret_cast<const elf64::Ehdr*>(mf->data);
            if (eh->e_type == ET_REL) {
                art.kind = CachedLinkArtifact::REL_OBJ;
                if (is_crt || sys_immut) {
                    auto syms = std::make_shared<CachedObjSyms>();
                    scan_et_rel_symbols_host(mf->data, mf->size, syms->defined, syms->undef_strong, syms->undef_weak);
                    art.obj_syms = std::move(syms);
                }
            } else if (eh->e_type == ET_DYN) {
                auto dso_data = std::make_shared<ParsedDsoData>();
                if (!parse_dso_data(*mf, *dso_data, err)) {
                    diags.push_back({GpuLinkDiag::ERROR, err, path, "", 0, ""});
                    return false;
                }
                art.kind = CachedLinkArtifact::DSO;
                art.dso  = std::move(dso_data);
                art.mf.reset(); // Parsed DSO tables no longer need mmap open
            } else {
                diags.push_back({GpuLinkDiag::ERROR,
                    "unsupported ELF file type " + std::to_string(eh->e_type) + " in '" + path + "'",
                    path, "", 0, ""});
                return false;
            }
        } else if (is_ar_magic(mf->data, mf->size) || is_thin_ar_magic(mf->data, mf->size)) {
            bool is_thin = is_thin_ar_magic(mf->data, mf->size);
            auto ar_data = std::make_shared<ParsedArchiveData>();
            if (!parse_archive_data(mf, is_thin, *ar_data, err)) {
                diags.push_back({GpuLinkDiag::ERROR, err, path, "", 0, ""});
                return false;
            }
            art.kind    = CachedLinkArtifact::ARCHIVE;
            art.archive = std::move(ar_data);
        } else {
            art.kind        = CachedLinkArtifact::LD_SCRIPT;
            art.script_toks = tokenize_ld_script(mf->data, mf->size);
            art.mf.reset();
        }

        // Cache system libraries/CRTs/DSOs/archives/scripts (and user DSOs/non-thin archives validated by mtime+size+ino)
        if (sys_immut || art.kind == CachedLinkArtifact::DSO ||
            (art.kind == CachedLinkArtifact::ARCHIVE && art.archive && !art.archive->is_thin) ||
            art.kind == CachedLinkArtifact::LD_SCRIPT) {
            std::lock_guard<std::mutex> lk(cache.mtx);
            cache.files[path] = art;
        }
    }

    if (art.kind == CachedLinkArtifact::REL_OBJ) {
        owned_files_.push_back(art.mf);
        LoadedObj obj;
        obj.name        = path;
        obj.h_bytes     = art.mf->data;
        obj.size        = art.mf->size;
        obj.is_crt      = is_crt;
        obj.cached_syms = art.obj_syms;
        uint32_t oidx   = (uint32_t)direct_objs.size();
        direct_objs.push_back(std::move(obj));
        items_.push_back({InputItem::OBJ_DIRECT, oidx, false, group_id});
        return true;
    }
    if (art.kind == CachedLinkArtifact::DSO) {
        auto it = dso_path_to_idx_.find(path);
        if (it != dso_path_to_idx_.end()) {
            if (!as_needed) {
                dsos_[it->second].is_needed = true;
                dsos_[it->second].is_transitive = false;
            }
            items_.push_back({InputItem::DSO, it->second, false, group_id});
            return true;
        }
        LoadedDso dso;
        dso.data      = art.dso;
        dso.as_needed = as_needed;
        dso.is_needed = !as_needed;
        dso.is_transitive = false;
        uint32_t didx = (uint32_t)dsos_.size();
        dso_path_to_idx_[path] = didx;
        if (art.dso && !art.dso->soname.empty()) loaded_dso_sonames_.insert(art.dso->soname);
        dsos_.push_back(std::move(dso));
        items_.push_back({InputItem::DSO, didx, false, group_id});
        return true;
    }
    if (art.kind == CachedLinkArtifact::ARCHIVE) {
        LoadedArchive ar;
        ar.data = art.archive;
        ar.extracted.assign(art.archive->members.size(), 0u);
        uint32_t aidx = (uint32_t)archives_.size();
        archives_.push_back(std::move(ar));
        items_.push_back({InputItem::ARCHIVE, aidx, whole_archive, group_id});
        return true;
    }
    return parse_ld_script_tokens(path, art.script_toks, whole_archive, as_needed, group_id, direct_objs, diags);
}

std::string InputLoader::find_transitive_dso_file(const std::string& soname, const ParsedDsoData& parent) const {
    if (soname.empty()) return {};
    if (soname[0] == '/') return file_exists(soname) ? soname : std::string{};
    std::string pdir = dirname_of(parent.path);
    auto expand_origin = [&](const std::string& rp) -> std::string {
        std::string out = rp;
        size_t pos = 0;
        while ((pos = out.find("${ORIGIN}", pos)) != std::string::npos) {
            out.replace(pos, 9, pdir);
            pos += pdir.size();
        }
        pos = 0;
        while ((pos = out.find("$ORIGIN", pos)) != std::string::npos) {
            out.replace(pos, 7, pdir);
            pos += pdir.size();
        }
        return out;
    };
    auto try_dirs = [&](const std::vector<std::string>& dirs, bool expand) -> std::string {
        for (const auto& d : dirs) {
            if (d.empty()) continue;
            std::string dir = expand ? expand_origin(d) : d;
            std::string cand = dir + "/" + soname;
            if (file_exists(cand)) return cand;
        }
        return {};
    };
    std::string r;
    if (!(r = try_dirs(req_.rpath_links, false)).empty()) return r;
    if (!(r = try_dirs(req_.rpaths, true)).empty()) return r;
    if (!(r = try_dirs(parent.rpaths, true)).empty()) return r;
    if (!(r = try_dirs(search_dirs_, false)).empty()) return r;
    std::string sibling = pdir + "/" + soname;
    if (file_exists(sibling)) return sibling;
    return {};
}

void InputLoader::load_transitive_dsos(uint32_t root_dso_idx) {
    std::vector<uint32_t> queue;
    queue.push_back(root_dso_idx);
    auto& cache = get_userspace_linker_cache();

    for (size_t qi = 0; qi < queue.size(); qi++) {
        uint32_t cur_idx = queue[qi];
        if (cur_idx >= dsos_.size() || !dsos_[cur_idx].data) continue;
        // Copy shared_ptr so push_back on dsos_ never invalidates reference!
        std::shared_ptr<const ParsedDsoData> parent = dsos_[cur_idx].data;
        for (const auto& dep_soname : parent->needed) {
            if (dep_soname.empty() || loaded_dso_sonames_.count(dep_soname)) continue;
            std::string dep_path = find_transitive_dso_file(dep_soname, *parent);
            if (dep_path.empty()) continue;
            if (dso_path_to_idx_.count(dep_path)) {
                loaded_dso_sonames_.insert(dep_soname);
                continue;
            }

            const bool sys_immut = is_immutable_sys_lib_path(dep_path);
            std::shared_ptr<const ParsedDsoData> dep_data;
            CachedFileSig disk_sig{};
            bool have_sig = false;
            {
                std::lock_guard<std::mutex> lk(cache.mtx);
                auto it = cache.files.find(dep_path);
                if (it != cache.files.end() && it->second.kind == CachedLinkArtifact::DSO) {
                    if (sys_immut) {
                        dep_data = it->second.dso;
                    } else if (CachedFileSig::capture(dep_path, disk_sig)) {
                        have_sig = true;
                        if (it->second.sig.equals(disk_sig)) dep_data = it->second.dso;
                    }
                }
            }
            if (!dep_data) {
                if (!have_sig && !CachedFileSig::capture(dep_path, disk_sig)) continue;
                MappedFile mf;
                std::string err;
                if (!mf.open_readonly(dep_path, err)) continue;
                if (!is_elf_magic(mf.data, mf.size)) continue;
                const auto* eh = reinterpret_cast<const elf64::Ehdr*>(mf.data);
                if (eh->e_type != ET_DYN) continue;
                auto parsed = std::make_shared<ParsedDsoData>();
                if (!parse_dso_data(mf, *parsed, err)) continue;
                CachedLinkArtifact art;
                art.kind = CachedLinkArtifact::DSO;
                art.sig  = disk_sig;
                art.dso  = parsed;
                {
                    std::lock_guard<std::mutex> lk(cache.mtx);
                    cache.files[dep_path] = std::move(art);
                }
                dep_data = std::move(parsed);
            }
            LoadedDso td;
            td.data          = dep_data;
            td.as_needed     = true;
            td.is_needed     = false;
            td.is_transitive = true;
            uint32_t tidx    = (uint32_t)dsos_.size();
            dso_path_to_idx_[dep_path] = tidx;
            loaded_dso_sonames_.insert(dep_soname);
            if (!dep_data->soname.empty()) loaded_dso_sonames_.insert(dep_data->soname);
            dsos_.push_back(std::move(td));
            queue.push_back(tidx);
        }
    }
}

bool InputLoader::ingest_inputs(
    std::vector<LoadedObj>&   out_objs,
    std::vector<LoadedDso>&   out_dsos,
    std::string&              out_interp_path,
    std::vector<GpuLinkDiag>& diags,
    uint32_t&                 out_archive_pulled)
{
    if (req_.relocatable) {
        out_interp_path.clear();
    } else if (req_.is_shared) {
        out_interp_path = req_.dynamic_linker;
    } else {
        out_interp_path = req_.dynamic_linker.empty() ? sys_.dynamic_linker : req_.dynamic_linker;
    }
    out_archive_pulled = 0;

    std::vector<LoadedObj> direct_objs;

    // 1. Pre-CRT objects
    //    - -r (relocatable): none
    //    - -shared: crti.o, crtbeginS.o (NEVER crt1.o / Scrt1.o!)
    //    - -pie: Scrt1.o, crti.o, crtbeginS.o
    //    - normal exec: crt1.o, crti.o, crtbegin.o (or crtbeginT.o for -static)
    bool use_startfiles  = !req_.nostdlib && !req_.nostartfiles && !req_.relocatable;
    bool use_defaultlibs = !req_.nostdlib && !req_.nodefaultlibs && !req_.relocatable;

    if (use_startfiles) {
        std::vector<std::string> pre_crts;
        if (req_.is_shared) {
            pre_crts = {sys_.crti, sys_.crtbeginS};
        } else if (req_.is_pie) {
            pre_crts = {sys_.Scrt1, sys_.crti, sys_.crtbeginS};
        } else {
            const std::string& crtbegin = req_.is_static ? sys_.crtbeginT : sys_.crtbegin;
            pre_crts = {sys_.crt1, sys_.crti, crtbegin};
        }
        for (const auto& p : pre_crts) {
            if (!p.empty()) {
                if (!process_file_path(p, false, false, -1, true, direct_objs, diags)) return false;
            }
        }
    }

    // 2. Build unified ordered argument list
    std::vector<GpuLinkArg> eff_args = req_.args;
    if (eff_args.empty()) {
        for (uint32_t i = 0; i < req_.in_mem_objs.size(); i++) {
            GpuLinkArg a;
            a.kind        = GpuLinkArg::OBJ_MEM;
            a.mem_obj_idx = i;
            eff_args.push_back(a);
        }
        for (const auto& p : req_.input_paths) {
            eff_args.push_back({GpuLinkArg::FILE_PATH, p, 0});
        }
        for (const auto& l : req_.libs) {
            eff_args.push_back({GpuLinkArg::LIB_NAME, l, 0});
        }
    }

    // Append default libraries (libc, libgcc)
    if (use_defaultlibs) {
        if (req_.is_static) {
            eff_args.push_back({GpuLinkArg::START_GROUP, "", 0});
            eff_args.push_back({GpuLinkArg::LIB_NAME, "gcc", 0});
            eff_args.push_back({GpuLinkArg::LIB_NAME, "gcc_eh", 0});
            eff_args.push_back({GpuLinkArg::LIB_NAME, "c", 0});
            eff_args.push_back({GpuLinkArg::END_GROUP, "", 0});
        } else {
            eff_args.push_back({GpuLinkArg::LIB_NAME, "gcc", 0});
            eff_args.push_back({GpuLinkArg::AS_NEEDED_ON, "", 0});
            eff_args.push_back({GpuLinkArg::LIB_NAME, "gcc_s", 0});
            eff_args.push_back({GpuLinkArg::AS_NEEDED_OFF, "", 0});
            eff_args.push_back({GpuLinkArg::LIB_NAME, "c", 0});
            eff_args.push_back({GpuLinkArg::LIB_NAME, "gcc", 0});
            eff_args.push_back({GpuLinkArg::AS_NEEDED_ON, "", 0});
            eff_args.push_back({GpuLinkArg::LIB_NAME, "gcc_s", 0});
            eff_args.push_back({GpuLinkArg::AS_NEEDED_OFF, "", 0});
        }
    }

    // 3. Process ordered args
    bool whole_archive = false;
    bool as_needed     = false;
    int32_t cur_group  = -1;

    for (const auto& a : eff_args) {
        switch (a.kind) {
            case GpuLinkArg::OBJ_MEM: {
                if (a.mem_obj_idx >= req_.in_mem_objs.size()) continue;
                const auto& m = req_.in_mem_objs[a.mem_obj_idx];
                LoadedObj obj;
                obj.name    = m.name.empty() ? ("<mem_obj_" + std::to_string(a.mem_obj_idx) + ">") : m.name;
                obj.d_bytes = m.d_elf_bytes;
                obj.h_bytes = m.h_elf_bytes;
                obj.size    = m.size;
                uint32_t oidx = (uint32_t)direct_objs.size();
                direct_objs.push_back(std::move(obj));
                items_.push_back({InputItem::OBJ_DIRECT, oidx, false, cur_group});
                break;
            }
            case GpuLinkArg::FILE_PATH:
                if (!process_file_path(a.value, whole_archive, as_needed, cur_group, false, direct_objs, diags)) {
                    return false;
                }
                break;
            case GpuLinkArg::LIB_NAME: {
                std::string p = find_library_file(a.value);
                if (p.empty()) {
                    diags.push_back({GpuLinkDiag::ERROR,
                        "cannot find -l" + a.value, "", "", 0, ""});
                    return false;
                }
                if (!process_file_path(p, whole_archive, as_needed, cur_group, false, direct_objs, diags)) {
                    return false;
                }
                break;
            }
            case GpuLinkArg::WHOLE_ARCHIVE_ON:  whole_archive = true; break;
            case GpuLinkArg::WHOLE_ARCHIVE_OFF: whole_archive = false; break;
            case GpuLinkArg::START_GROUP:       cur_group = next_group_id_++; break;
            case GpuLinkArg::END_GROUP:         cur_group = -1; break;
            case GpuLinkArg::AS_NEEDED_ON:      as_needed = true; break;
            case GpuLinkArg::AS_NEEDED_OFF:     as_needed = false; break;
        }
    }

    // 4. Post-CRT objects (crtend.o/crtendS.o, crtn.o) MUST come LAST so .fini/.init/.tm_clone_table close properly!
    std::vector<LoadedObj> post_crt_objs;
    if (use_startfiles) {
        auto& cache = get_userspace_linker_cache();
        const std::string& crtend_path = (req_.is_shared || req_.is_pie) ? sys_.crtendS : sys_.crtend;
        for (const auto& p : {crtend_path, sys_.crtn}) {
            if (p.empty()) continue;
            CachedLinkArtifact art;
            bool hit = false;
            {
                std::lock_guard<std::mutex> lk(cache.mtx);
                auto it = cache.files.find(p);
                if (it != cache.files.end() && it->second.kind == CachedLinkArtifact::REL_OBJ) {
                    art = it->second;
                    hit = true;
                }
            }
            if (!hit) {
                auto mf = std::make_shared<MappedFile>();
                std::string err;
                if (!mf->open_readonly(p, err)) {
                    diags.push_back({GpuLinkDiag::ERROR, err, p, "", 0, ""});
                    return false;
                }
                art.kind = CachedLinkArtifact::REL_OBJ;
                CachedFileSig::capture(p, art.sig);
                art.mf = mf;
                auto syms = std::make_shared<CachedObjSyms>();
                scan_et_rel_symbols_host(mf->data, mf->size, syms->defined, syms->undef_strong, syms->undef_weak);
                art.obj_syms = std::move(syms);
                if (is_immutable_sys_lib_path(p)) {
                    std::lock_guard<std::mutex> lk(cache.mtx);
                    cache.files[p] = art;
                }
            }
            owned_files_.push_back(art.mf);
            LoadedObj obj;
            obj.name        = p;
            obj.h_bytes     = art.mf->data;
            obj.size        = art.mf->size;
            obj.is_crt      = true;
            obj.cached_syms = art.obj_syms;
            post_crt_objs.push_back(std::move(obj));
        }
    }

    // 5. Perform GNU-compatible left-to-right + group fixed-point lazy archive resolution
    //    for all host-resident objects! (In-VRAM objects will be indexed on GPU and any
    //    extra undefs pulled via pull_archive_members_for_undefs()!)
    std::unordered_set<std::string> defined_syms;
    std::unordered_set<std::string> undef_strong;
    std::unordered_set<std::string> undef_weak;

    for (const auto& u : req_.undef_syms) undef_strong.insert(u);
    if (!req_.relocatable && (!req_.is_shared || req_.entry_explicit) && !req_.entry_symbol.empty()) {
        undef_strong.insert(req_.entry_symbol);
    }

    auto absorb_host_obj = [&](const LoadedObj& obj) {
        if (obj.cached_syms) {
            for (const auto& d : obj.cached_syms->defined) {
                defined_syms.insert(d);
                undef_strong.erase(d);
                undef_weak.erase(d);
            }
            for (const auto& u : obj.cached_syms->undef_strong) {
                if (defined_syms.find(u) == defined_syms.end()) undef_strong.insert(u);
            }
            for (const auto& u : obj.cached_syms->undef_weak) {
                if (defined_syms.find(u) == defined_syms.end()) undef_weak.insert(u);
            }
            return;
        }
        if (!obj.h_bytes || obj.size == 0) return;
        std::vector<std::string> defs, us, uw;
        if (scan_et_rel_symbols_host(obj.h_bytes, obj.size, defs, us, uw)) {
            for (const auto& d : defs) {
                defined_syms.insert(d);
                undef_strong.erase(d);
                undef_weak.erase(d);
            }
            for (const auto& u : us) {
                if (defined_syms.find(u) == defined_syms.end()) undef_strong.insert(u);
            }
            for (const auto& u : uw) {
                if (defined_syms.find(u) == defined_syms.end()) undef_weak.insert(u);
            }
        }
    };

    // Absorb post-CRT defined symbols (e.g., __TMC_END__ in crtend.o)
    for (const auto& obj : post_crt_objs) absorb_host_obj(obj);

    // Track symbols already provided by earlier DSOs (so libc.so.6 satisfies printf before libc_nonshared.a)
    std::unordered_set<std::string> dso_provided_syms;

    auto scan_archive_once = [&](LoadedArchive& ar, bool whole) -> bool {
        if (!ar.data) return false;
        bool pulled_any = false;
        std::string err;
        if (whole) {
            for (uint32_t mi = 0; mi < ar.data->members.size(); mi++) {
                if (ar.extracted[mi]) continue;
                ar.extracted[mi] = 1u;
                LoadedObj obj;
                if (!extract_archive_member(ar, mi, obj, err)) {
                    diags.push_back({GpuLinkDiag::ERROR, err, ar.data->path, "", 0, ""});
                    return false;
                }
                absorb_host_obj(obj);
                out_objs.push_back(std::move(obj));
                out_archive_pulled++;
                pulled_any = true;
            }
            return pulled_any;
        }
        bool local_progress = true;
        while (local_progress) {
            local_progress = false;
            std::vector<uint32_t> to_pull;
            for (const auto& sym : undef_strong) {
                if (defined_syms.count(sym)) continue;
                if (dso_provided_syms.count(sym)) continue;
                auto it = ar.data->sym_to_member.find(sym);
                if (it != ar.data->sym_to_member.end() && !ar.extracted[it->second]) {
                    to_pull.push_back(it->second);
                }
            }
            std::sort(to_pull.begin(), to_pull.end());
            to_pull.erase(std::unique(to_pull.begin(), to_pull.end()), to_pull.end());
            for (uint32_t mi : to_pull) {
                if (ar.extracted[mi]) continue;
                ar.extracted[mi] = 1u;
                LoadedObj obj;
                if (!extract_archive_member(ar, mi, obj, err)) {
                    diags.push_back({GpuLinkDiag::ERROR, err, ar.data->path, "", 0, ""});
                    return false;
                }
                absorb_host_obj(obj);
                out_objs.push_back(std::move(obj));
                out_archive_pulled++;
                local_progress = true;
                pulled_any = true;
            }
        }
        return pulled_any;
    };

    size_t idx = 0;
    while (idx < items_.size()) {
        int32_t gid = items_[idx].group_id;
        if (gid >= 0) {
            size_t g_end = idx;
            while (g_end < items_.size() && items_[g_end].group_id == gid) g_end++;
            for (size_t k = idx; k < g_end; k++) {
                if (items_[k].kind == InputItem::OBJ_DIRECT) {
                    LoadedObj& o = direct_objs[items_[k].idx];
                    absorb_host_obj(o);
                    out_objs.push_back(std::move(o));
                }
            }
            bool progress = true;
            while (progress) {
                progress = false;
                for (size_t k = idx; k < g_end; k++) {
                    if (items_[k].kind == InputItem::DSO) {
                        const auto& dso = dsos_[items_[k].idx];
                        for (const auto& u : undef_strong) {
                            if (dso.data->exports.count(u)) dso_provided_syms.insert(u);
                        }
                    } else if (items_[k].kind == InputItem::ARCHIVE) {
                        if (scan_archive_once(archives_[items_[k].idx], items_[k].whole_archive)) {
                            progress = true;
                        }
                        if (!diags.empty()) return false;
                    }
                }
            }
            idx = g_end;
        } else {
            const auto& it = items_[idx++];
            if (it.kind == InputItem::OBJ_DIRECT) {
                LoadedObj& o = direct_objs[it.idx];
                absorb_host_obj(o);
                out_objs.push_back(std::move(o));
            } else if (it.kind == InputItem::DSO) {
                const auto& dso = dsos_[it.idx];
                for (const auto& u : undef_strong) {
                    if (dso.data->exports.count(u)) dso_provided_syms.insert(u);
                }
            } else if (it.kind == InputItem::ARCHIVE) {
                scan_archive_once(archives_[it.idx], it.whole_archive);
                if (!diags.empty()) return false;
            }
        }
    }

    // Append post-CRT objects (crtend.o/crtendS.o, crtn.o) at the VERY END!
    for (auto& o : post_crt_objs) {
        out_objs.push_back(std::move(o));
    }

    // Load transitive DT_NEEDED DSOs (as secondary/as-needed providers; never pollute DT_NEEDED unless referenced)
    if (!req_.is_static && !req_.relocatable) {
        uint32_t num_direct_dsos = (uint32_t)dsos_.size();
        for (uint32_t di = 0; di < num_direct_dsos; di++) {
            load_transitive_dsos(di);
        }
    }

    out_dsos = dsos_;
    return true;
}

bool InputLoader::pull_archive_members_for_undefs(
    const std::vector<std::string>&  undef_names,
    std::unordered_set<std::string>& defined_set,
    std::vector<LoadedObj>&          out_new_objs,
    std::vector<GpuLinkDiag>&        diags,
    uint32_t&                        out_archive_pulled)
{
    if (archives_.empty() || undef_names.empty()) return true;

    auto is_dso_sym = [&](const std::string& sym) -> bool {
        for (const auto& dso : dsos_) {
            if (dso.data && dso.data->exports.count(sym)) return true;
        }
        return false;
    };

    std::unordered_set<std::string> pending;
    for (const auto& u : undef_names) {
        if (!defined_set.count(u) && !is_dso_sym(u)) pending.insert(u);
    }
    if (pending.empty()) return true;

    std::string err;
    bool progress = true;
    while (progress && !pending.empty()) {
        progress = false;
        for (auto& ar : archives_) {
            if (!ar.data) continue;
            std::vector<uint32_t> to_pull;
            for (const auto& sym : pending) {
                auto it = ar.data->sym_to_member.find(sym);
                if (it != ar.data->sym_to_member.end() && !ar.extracted[it->second]) {
                    to_pull.push_back(it->second);
                }
            }
            std::sort(to_pull.begin(), to_pull.end());
            to_pull.erase(std::unique(to_pull.begin(), to_pull.end()), to_pull.end());
            for (uint32_t mi : to_pull) {
                ar.extracted[mi] = 1u;
                LoadedObj obj;
                if (!extract_archive_member(ar, mi, obj, err)) {
                    diags.push_back({GpuLinkDiag::ERROR, err, ar.data->path, "", 0, ""});
                    return false;
                }
                std::vector<std::string> defs, us, uw;
                if (scan_et_rel_symbols_host(obj.h_bytes, obj.size, defs, us, uw)) {
                    for (const auto& d : defs) {
                        defined_set.insert(d);
                        pending.erase(d);
                    }
                    for (const auto& u : us) {
                        if (!defined_set.count(u) && !is_dso_sym(u)) pending.insert(u);
                    }
                }
                out_new_objs.push_back(std::move(obj));
                out_archive_pulled++;
                progress = true;
            }
        }
    }
    return true;
}

} // namespace gpu_linker
