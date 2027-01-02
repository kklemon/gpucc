#include "host/elf/elf_merge.hpp"
#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>

namespace host_elf {
namespace {

using namespace elf64;

struct ParsedElf {
    const uint8_t* buf = nullptr;
    size_t sz = 0;
    const Ehdr* eh = nullptr;
    const Shdr* sh = nullptr;
    uint32_t nsh = 0;
    const char* shstr = nullptr;
    size_t shstr_sz = 0;
    int symtab_idx = -1;
    const Sym* syms = nullptr;
    uint32_t nsyms = 0;
    const char* strtab = nullptr;
    size_t strtab_sz = 0;

    bool parse(const uint8_t* data, size_t len) {
        buf = data; sz = len;
        if (len < sizeof(Ehdr)) return false;
        eh = reinterpret_cast<const Ehdr*>(data);
        if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' ||
            eh->e_ident[2] != 'L'  || eh->e_ident[3] != 'F') return false;
        if (eh->e_shoff + (size_t)eh->e_shnum * sizeof(Shdr) > len) return false;
        sh = reinterpret_cast<const Shdr*>(data + eh->e_shoff);
        nsh = eh->e_shnum;
        if (eh->e_shstrndx >= nsh) return false;
        shstr = reinterpret_cast<const char*>(data + sh[eh->e_shstrndx].sh_offset);
        shstr_sz = (size_t)sh[eh->e_shstrndx].sh_size;
        for (uint32_t i = 0; i < nsh; i++) {
            if (sh[i].sh_type == SHT_SYMTAB) {
                symtab_idx = (int)i;
                syms = reinterpret_cast<const Sym*>(data + sh[i].sh_offset);
                nsyms = (uint32_t)(sh[i].sh_size / sizeof(Sym));
                if (sh[i].sh_link < nsh) {
                    strtab = reinterpret_cast<const char*>(data + sh[sh[i].sh_link].sh_offset);
                    strtab_sz = (size_t)sh[sh[i].sh_link].sh_size;
                }
                break;
            }
        }
        return (symtab_idx >= 0 && strtab != nullptr);
    }

    const char* sec_name(uint32_t i) const {
        if (i >= nsh || sh[i].sh_name >= shstr_sz) return "";
        return shstr + sh[i].sh_name;
    }
    const char* sym_name(uint32_t i) const {
        if (i >= nsyms || syms[i].st_name >= strtab_sz) return "";
        return strtab + syms[i].st_name;
    }
};

struct MergedSec {
    std::string_view name;
    uint32_t sh_type = 0;
    uint64_t sh_flags = 0;
    uint64_t sh_addralign = 1;
    uint64_t sh_entsize = 0;
    uint64_t nobits_size = 0;
    const uint8_t* a_ptr = nullptr;
    size_t         a_len = 0;
    size_t         b_pad = 0;
    const uint8_t* b_ptr = nullptr;
    size_t         b_len = 0;
    std::vector<Rela> relas;

    size_t total_data_size() const { return a_len + b_pad + b_len; }
};

struct FlatSvU32Map {
    struct Slot {
        uint64_t h;
        const char* p;
        uint32_t len;
        uint32_t val;
    };
    std::vector<Slot> tab;
    uint32_t mask = 0;

    static inline uint64_t hash_sv(std::string_view s) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < s.size(); i++) {
            h ^= (uint8_t)s[i];
            h *= 1099511628211ULL;
        }
        return h ? h : 1ULL;
    }

    void init(size_t expected) {
        uint32_t cap = 32;
        size_t need = expected * 2 + 8;
        while (cap < need) cap <<= 1;
        tab.assign(cap, Slot{0, nullptr, 0, 0});
        mask = cap - 1;
    }

    inline bool find(std::string_view s, uint32_t& out) const {
        uint64_t h = hash_sv(s);
        uint32_t idx = (uint32_t)h & mask;
        while (true) {
            const Slot& sl = tab[idx];
            if (sl.h == 0) return false;
            if (sl.h == h && sl.len == s.size() && memcmp(sl.p, s.data(), sl.len) == 0) {
                out = sl.val;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline void set(std::string_view s, uint32_t v) {
        uint64_t h = hash_sv(s);
        uint32_t idx = (uint32_t)h & mask;
        while (true) {
            Slot& sl = tab[idx];
            if (sl.h == 0) {
                sl.h = h; sl.p = s.data(); sl.len = (uint32_t)s.size(); sl.val = v;
                return;
            }
            if (sl.h == h && sl.len == s.size() && memcmp(sl.p, s.data(), sl.len) == 0) {
                sl.val = v;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct OutSym {
    std::string_view name;
    uint8_t  bind;
    uint8_t  type;
    uint8_t  other;
    uint16_t shndx;
    uint64_t value;
    uint64_t size;
};

struct MergeCtx {
    std::vector<MergedSec> msecs;
    std::vector<uint32_t>  map_sec_A;
    std::vector<uint32_t>  map_sec_B;
    std::vector<uint64_t>  b_delta;
    uint32_t msec_rodata = 0;
    uint32_t msec_data   = 0;
    uint32_t msec_bss    = 0;

    std::vector<OutSym>   locals;
    std::vector<OutSym>   globals;
    std::vector<uint32_t> a_sym_tag;
    std::vector<uint32_t> b_sym_tag;
    std::vector<int64_t>  b_sym_addend_delta;
};

static bool is_meta_sec(const Shdr& s, const char* nm) {
    if (s.sh_type == SHT_NULL || s.sh_type == SHT_SYMTAB ||
        s.sh_type == SHT_STRTAB || s.sh_type == SHT_RELA) return true;
    return strcmp(nm, ".note.GNU-stack") == 0;
}

static void merge_content_sections(const ParsedElf& A, const ParsedElf& B, MergeCtx& ctx) {
    ctx.msecs.reserve(A.nsh + B.nsh);
    ctx.msecs.push_back(MergedSec{}); // index 0 = SHT_NULL
    ctx.map_sec_A.assign(A.nsh, 0);
    ctx.map_sec_B.assign(B.nsh, 0);
    ctx.b_delta.assign(B.nsh, 0);

    for (uint32_t i = 1; i < A.nsh; i++) {
        const char* nm = A.sec_name(i);
        if (is_meta_sec(A.sh[i], nm)) continue;
        uint32_t midx = (uint32_t)ctx.msecs.size();
        MergedSec ms;
        ms.name = nm;
        ms.sh_type = A.sh[i].sh_type;
        ms.sh_flags = A.sh[i].sh_flags;
        ms.sh_addralign = A.sh[i].sh_addralign ? A.sh[i].sh_addralign : 1;
        ms.sh_entsize = A.sh[i].sh_entsize;
        if (ms.sh_type == SHT_NOBITS) {
            ms.nobits_size = A.sh[i].sh_size;
        } else if (A.sh[i].sh_size > 0) {
            ms.a_ptr = A.buf + A.sh[i].sh_offset;
            ms.a_len = (size_t)A.sh[i].sh_size;
        }
        ctx.msecs.push_back(std::move(ms));
        ctx.map_sec_A[i] = midx;
        if (strcmp(nm, ".rodata") == 0) ctx.msec_rodata = midx;
        else if (strcmp(nm, ".data") == 0) ctx.msec_data = midx;
        else if (strcmp(nm, ".bss") == 0) ctx.msec_bss = midx;
    }

    for (uint32_t i = 1; i < B.nsh; i++) {
        const char* nm = B.sec_name(i);
        if (is_meta_sec(B.sh[i], nm)) continue;
        if (B.sh[i].sh_size == 0 && (strcmp(nm, ".data") == 0 || strcmp(nm, ".bss") == 0)) {
            if (strcmp(nm, ".data") == 0 && ctx.msec_data) {
                ctx.map_sec_B[i] = ctx.msec_data;
                ctx.b_delta[i] = ctx.msecs[ctx.msec_data].total_data_size();
                continue;
            }
            if (strcmp(nm, ".bss") == 0 && ctx.msec_bss) {
                ctx.map_sec_B[i] = ctx.msec_bss;
                ctx.b_delta[i] = ctx.msecs[ctx.msec_bss].nobits_size;
                continue;
            }
        }
        uint32_t found = 0;
        for (uint32_t m = 1; m < ctx.msecs.size(); m++) {
            if (ctx.msecs[m].name == nm && ctx.msecs[m].sh_type == B.sh[i].sh_type) {
                found = m;
                break;
            }
        }
        if (found != 0) {
            MergedSec& ms = ctx.msecs[found];
            uint64_t bal = B.sh[i].sh_addralign ? B.sh[i].sh_addralign : 1;
            const bool is_dwarf = (ms.name.size() >= 7 && memcmp(ms.name.data(), ".debug_", 7) == 0);
            if (is_dwarf) {
                // DWARF CUs must concatenate with zero interior gap bytes (except .debug_frame CIE/FDE 8B alignment)
                bal = (ms.name == ".debug_frame") ? 8 : 1;
            } else if ((ms.sh_flags & SHF_EXECINSTR) && bal < 16) {
                bal = 16;
            }
            if (bal > ms.sh_addralign) ms.sh_addralign = bal;
            ms.sh_flags |= B.sh[i].sh_flags;
            if (ms.sh_type == SHT_NOBITS) {
                uint64_t off = align_up64(ms.nobits_size, bal);
                ctx.b_delta[i] = off;
                ms.nobits_size = off + B.sh[i].sh_size;
            } else {
                uint64_t off = align_up64(ms.a_len, bal);
                ctx.b_delta[i] = off;
                ms.b_pad = (size_t)(off - ms.a_len);
                if (B.sh[i].sh_size > 0) {
                    ms.b_ptr = B.buf + B.sh[i].sh_offset;
                    ms.b_len = (size_t)B.sh[i].sh_size;
                }
            }
            ctx.map_sec_B[i] = found;
        } else {
            uint32_t midx = (uint32_t)ctx.msecs.size();
            MergedSec ms;
            ms.name = nm;
            ms.sh_type = B.sh[i].sh_type;
            ms.sh_flags = B.sh[i].sh_flags;
            ms.sh_addralign = B.sh[i].sh_addralign ? B.sh[i].sh_addralign : 1;
            ms.sh_entsize = B.sh[i].sh_entsize;
            if (ms.sh_type == SHT_NOBITS) {
                ms.nobits_size = B.sh[i].sh_size;
            } else if (B.sh[i].sh_size > 0) {
                ms.b_ptr = B.buf + B.sh[i].sh_offset;
                ms.b_len = (size_t)B.sh[i].sh_size;
            }
            ctx.msecs.push_back(std::move(ms));
            ctx.map_sec_B[i] = midx;
            ctx.b_delta[i] = 0;
        }
    }
}

static inline uint8_t merge_st_other(uint8_t a, uint8_t b) {
    auto rank = [](uint8_t v) -> uint8_t {
        switch (v & 3u) {
            case 1u: return 3u; // STV_INTERNAL
            case 2u: return 2u; // STV_HIDDEN
            case 3u: return 1u; // STV_PROTECTED
            default: return 0u; // STV_DEFAULT
        }
    };
    uint8_t va = a & 3u, vb = b & 3u;
    return (rank(vb) > rank(va)) ? vb : va;
}

static void build_unified_symtab(const ParsedElf& A, const ParsedElf& B, MergeCtx& ctx) {
    ctx.locals.reserve(A.nsyms + B.nsyms);
    ctx.globals.reserve(A.nsyms + B.nsyms);
    ctx.a_sym_tag.assign(A.nsyms, 0);
    ctx.b_sym_tag.assign(B.nsyms, 0);
    ctx.b_sym_addend_delta.assign(B.nsyms, 0);

    FlatSvU32Map b_def_by_name;
    b_def_by_name.init(B.nsyms);
    for (uint32_t i = 1; i < B.nsyms; i++) {
        const Sym& s = B.syms[i];
        uint8_t stt = s.st_info & 0xf;
        if (stt == STT_SECTION || s.st_shndx == SHN_UNDEF) continue;
        const char* nm = B.sym_name(i);
        if (!nm[0] || (nm[0] == '.' && nm[1] == 'L')) continue;
        b_def_by_name.set(std::string_view(nm), i);
    }

    auto enc_loc = [](uint32_t idx) -> uint32_t { return (1u << 30) | idx; };
    auto enc_glb = [](uint32_t idx) -> uint32_t { return (2u << 30) | idx; };

    FlatSvU32Map a_def_tag, ext_sym_tag;
    a_def_tag.init(A.nsyms);
    ext_sym_tag.init(A.nsyms + B.nsyms);
    std::vector<uint8_t> b_def_emitted(B.nsyms, 0);

    for (uint32_t i = 1; i < A.nsyms; i++) {
        const Sym& s = A.syms[i];
        uint8_t bind = s.st_info >> 4;
        uint8_t stt  = s.st_info & 0xf;
        if (stt == STT_SECTION) {
            if (s.st_shndx < A.nsh && ctx.map_sec_A[s.st_shndx] != 0)
                ctx.a_sym_tag[i] = ctx.map_sec_A[s.st_shndx];
            continue;
        }
        std::string_view nsv(A.sym_name(i));
        if (s.st_shndx != SHN_UNDEF) {
            uint16_t msh = (s.st_shndx >= SHN_LORESERVE) ? s.st_shndx : (uint16_t)ctx.map_sec_A[s.st_shndx];
            OutSym os{nsv, bind, stt, s.st_other, msh, s.st_value, s.st_size};
            uint32_t tag = (bind == STB_LOCAL)
                               ? (ctx.locals.push_back(os), enc_loc((uint32_t)ctx.locals.size() - 1))
                               : (ctx.globals.push_back(os), enc_glb((uint32_t)ctx.globals.size() - 1));
            ctx.a_sym_tag[i] = tag;
            if (!nsv.empty()) a_def_tag.set(nsv, tag);
        } else {
            uint32_t bi = 0;
            if (!nsv.empty() && b_def_by_name.find(nsv, bi)) {
                if (b_def_emitted[bi]) {
                    uint32_t tag = ctx.b_sym_tag[bi];
                    ctx.a_sym_tag[i] = tag;
                    if ((tag >> 30) == 2u) {
                        uint32_t gi = tag & 0x3FFFFFFFu;
                        ctx.globals[gi].other = merge_st_other(ctx.globals[gi].other, s.st_other);
                    }
                } else {
                    const Sym& bs = B.syms[bi];
                    uint8_t bbind = bs.st_info >> 4;
                    uint8_t bstt  = bs.st_info & 0xf;
                    uint16_t msh = (bs.st_shndx >= SHN_LORESERVE) ? bs.st_shndx : (uint16_t)ctx.map_sec_B[bs.st_shndx];
                    uint64_t val = bs.st_value + ((bs.st_shndx < B.nsh) ? ctx.b_delta[bs.st_shndx] : 0ULL);
                    uint8_t merged_other = (bbind == STB_LOCAL) ? 0u : merge_st_other(s.st_other, bs.st_other);
                    OutSym os{nsv, bbind, bstt, merged_other, msh, val, bs.st_size};
                    uint32_t tag = (bbind == STB_LOCAL)
                                       ? (ctx.locals.push_back(os), enc_loc((uint32_t)ctx.locals.size() - 1))
                                       : (ctx.globals.push_back(os), enc_glb((uint32_t)ctx.globals.size() - 1));
                    ctx.a_sym_tag[i] = tag;
                    ctx.b_sym_tag[bi] = tag;
                    b_def_emitted[bi] = 1;
                }
            } else {
                uint32_t etag = 0;
                if (!nsv.empty() && ext_sym_tag.find(nsv, etag)) {
                    ctx.a_sym_tag[i] = etag;
                    if ((etag >> 30) == 2u) {
                        uint32_t gi = etag & 0x3FFFFFFFu;
                        ctx.globals[gi].other = merge_st_other(ctx.globals[gi].other, s.st_other);
                    }
                } else {
                    uint8_t ebind = (bind == STB_WEAK) ? STB_WEAK : STB_GLOBAL;
                    OutSym os{nsv, ebind, 0, s.st_other, SHN_UNDEF, 0, 0};
                    uint32_t tag = enc_glb((uint32_t)ctx.globals.size());
                    ctx.globals.push_back(os);
                    ctx.a_sym_tag[i] = tag;
                    if (!nsv.empty()) ext_sym_tag.set(nsv, tag);
                }
            }
        }
    }

    for (uint32_t i = 1; i < B.nsyms; i++) {
        if (b_def_emitted[i]) continue;
        const Sym& bs = B.syms[i];
        uint8_t bbind = bs.st_info >> 4;
        uint8_t bstt  = bs.st_info & 0xf;
        if (bstt == STT_SECTION) {
            if (bs.st_shndx < B.nsh && ctx.map_sec_B[bs.st_shndx] != 0) {
                ctx.b_sym_tag[i] = ctx.map_sec_B[bs.st_shndx];
                ctx.b_sym_addend_delta[i] = (int64_t)ctx.b_delta[bs.st_shndx];
            }
            continue;
        }
        std::string_view nsv(B.sym_name(i));
        if (bs.st_shndx == SHN_UNDEF) {
            if (nsv == "__gpucc_rodata" && ctx.msec_rodata) { ctx.b_sym_tag[i] = ctx.msec_rodata; continue; }
            if (nsv == "__gpucc_data"   && ctx.msec_data)   { ctx.b_sym_tag[i] = ctx.msec_data;   continue; }
            if (nsv == "__gpucc_bss"    && ctx.msec_bss)    { ctx.b_sym_tag[i] = ctx.msec_bss;    continue; }
            uint32_t ftag = 0;
            if (!nsv.empty() && a_def_tag.find(nsv, ftag)) {
                ctx.b_sym_tag[i] = ftag;
                if ((ftag >> 30) == 2u) {
                    uint32_t gi = ftag & 0x3FFFFFFFu;
                    ctx.globals[gi].other = merge_st_other(ctx.globals[gi].other, bs.st_other);
                }
                continue;
            }
            if (!nsv.empty() && ext_sym_tag.find(nsv, ftag)) {
                ctx.b_sym_tag[i] = ftag;
                if ((ftag >> 30) == 2u) {
                    uint32_t gi = ftag & 0x3FFFFFFFu;
                    ctx.globals[gi].other = merge_st_other(ctx.globals[gi].other, bs.st_other);
                }
                continue;
            }
            uint8_t ebind = (bbind == STB_WEAK) ? STB_WEAK : STB_GLOBAL;
            OutSym os{nsv, ebind, 0, bs.st_other, SHN_UNDEF, 0, 0};
            uint32_t tag = enc_glb((uint32_t)ctx.globals.size());
            ctx.globals.push_back(os);
            ctx.b_sym_tag[i] = tag;
            if (!nsv.empty()) ext_sym_tag.set(nsv, tag);
        } else {
            uint16_t msh = (bs.st_shndx >= SHN_LORESERVE) ? bs.st_shndx : (uint16_t)ctx.map_sec_B[bs.st_shndx];
            uint64_t val = bs.st_value + ((bs.st_shndx < B.nsh) ? ctx.b_delta[bs.st_shndx] : 0ULL);
            OutSym os{nsv, bbind, bstt, bs.st_other, msh, val, bs.st_size};
            uint32_t tag = (bbind == STB_LOCAL)
                               ? (ctx.locals.push_back(os), enc_loc((uint32_t)ctx.locals.size() - 1))
                               : (ctx.globals.push_back(os), enc_glb((uint32_t)ctx.globals.size() - 1));
            ctx.b_sym_tag[i] = tag;
            b_def_emitted[i] = 1;
        }
    }
}

static void merge_relocations(const ParsedElf& A, const ParsedElf& B, MergeCtx& ctx) {
    uint32_t num_content_secs = (uint32_t)ctx.msecs.size() - 1;
    uint32_t local_base = 1 + num_content_secs;
    uint32_t first_global = local_base + (uint32_t)ctx.locals.size();
    auto resolve_tag = [&](uint32_t tag) -> uint32_t {
        uint32_t kind = tag >> 30;
        uint32_t idx  = tag & 0x3FFFFFFFu;
        if (kind == 0) return idx;
        if (kind == 1) return local_base + idx;
        return first_global + idx;
    };

    for (uint32_t i = 1; i < A.nsh; i++) {
        if (A.sh[i].sh_type != SHT_RELA) continue;
        uint32_t target_a = A.sh[i].sh_info;
        if (target_a >= A.nsh || ctx.map_sec_A[target_a] == 0) continue;
        MergedSec& ms = ctx.msecs[ctx.map_sec_A[target_a]];
        uint32_t nr = (uint32_t)(A.sh[i].sh_size / sizeof(Rela));
        const Rela* rels = reinterpret_cast<const Rela*>(A.buf + A.sh[i].sh_offset);
        ms.relas.reserve(ms.relas.size() + nr);
        for (uint32_t r = 0; r < nr; r++) {
            uint32_t osym = (uint32_t)(rels[r].r_info >> 32);
            uint32_t rtype = (uint32_t)(rels[r].r_info & 0xFFFFFFFFULL);
            uint32_t nsym = (osym < A.nsyms) ? resolve_tag(ctx.a_sym_tag[osym]) : 0u;
            ms.relas.push_back(Rela{rels[r].r_offset, ((uint64_t)nsym << 32) | rtype, rels[r].r_addend});
        }
    }
    for (uint32_t i = 1; i < B.nsh; i++) {
        if (B.sh[i].sh_type != SHT_RELA) continue;
        uint32_t target_b = B.sh[i].sh_info;
        if (target_b >= B.nsh || ctx.map_sec_B[target_b] == 0) continue;
        MergedSec& ms = ctx.msecs[ctx.map_sec_B[target_b]];
        uint64_t off_shift = ctx.b_delta[target_b];
        uint32_t nr = (uint32_t)(B.sh[i].sh_size / sizeof(Rela));
        const Rela* rels = reinterpret_cast<const Rela*>(B.buf + B.sh[i].sh_offset);
        ms.relas.reserve(ms.relas.size() + nr);
        for (uint32_t r = 0; r < nr; r++) {
            uint32_t osym = (uint32_t)(rels[r].r_info >> 32);
            uint32_t rtype = (uint32_t)(rels[r].r_info & 0xFFFFFFFFULL);
            uint32_t nsym = (osym < B.nsyms) ? resolve_tag(ctx.b_sym_tag[osym]) : 0u;
            int64_t  add  = rels[r].r_addend + ((osym < B.nsyms) ? ctx.b_sym_addend_delta[osym] : 0LL);
            ms.relas.push_back(Rela{rels[r].r_offset + off_shift, ((uint64_t)nsym << 32) | rtype, add});
        }
    }
}

static void serialize_merged_elf(const MergeCtx& ctx, size_t est_bytes, std::vector<uint8_t>& out) {
    uint32_t num_content_secs = (uint32_t)ctx.msecs.size() - 1;
    uint32_t local_base = 1 + num_content_secs;
    uint32_t first_global = local_base + (uint32_t)ctx.locals.size();
    uint32_t total_syms = first_global + (uint32_t)ctx.globals.size();

    std::vector<Sym> esyms(total_syms);
    memset(esyms.data(), 0, esyms.size() * sizeof(Sym));
    std::string strtab;
    strtab.reserve(total_syms * 18 + 64);
    strtab.push_back('\0');

    for (uint32_t s = 1; s <= num_content_secs; s++) {
        esyms[s].st_info  = STT_SECTION;
        esyms[s].st_shndx = (uint16_t)s;
    }
    auto emit_sym = [&](uint32_t idx, const OutSym& os) {
        uint32_t noff = 0;
        if (!os.name.empty()) {
            noff = (uint32_t)strtab.size();
            strtab.append(os.name.data(), os.name.size());
            strtab.push_back('\0');
        }
        esyms[idx].st_name  = noff;
        esyms[idx].st_info  = (uint8_t)((os.bind << 4) | (os.type & 0xf));
        esyms[idx].st_other = os.other;
        esyms[idx].st_shndx = os.shndx;
        esyms[idx].st_value = os.value;
        esyms[idx].st_size  = os.size;
    };
    for (uint32_t i = 0; i < ctx.locals.size(); i++)  emit_sym(local_base + i, ctx.locals[i]);
    for (uint32_t i = 0; i < ctx.globals.size(); i++) emit_sym(first_global + i, ctx.globals[i]);

    uint32_t symtab_shndx = num_content_secs + 1;
    uint32_t strtab_shndx = num_content_secs + 2;
    uint32_t shstr_shndx  = num_content_secs + 3;
    uint32_t gnustk_shndx = num_content_secs + 4;

    std::string shstrtab;
    shstrtab.reserve(num_content_secs * 24 + 128);
    shstrtab.push_back('\0');
    auto add_shstr = [&](std::string_view s) -> uint32_t {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(s.data(), s.size());
        shstrtab.push_back('\0');
        return off;
    };
    auto add_rela_shstr = [&](std::string_view s) -> uint32_t {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(".rela", 5);
        shstrtab.append(s.data(), s.size());
        shstrtab.push_back('\0');
        return off;
    };

    std::vector<uint32_t> sec_shname(num_content_secs + 1, 0);
    std::vector<uint32_t> rela_shname(num_content_secs + 1, 0);
    uint32_t num_rela_secs = 0;
    for (uint32_t s = 1; s <= num_content_secs; s++) {
        sec_shname[s] = add_shstr(ctx.msecs[s].name);
        if (!ctx.msecs[s].relas.empty()) {
            rela_shname[s] = add_rela_shstr(ctx.msecs[s].name);
            num_rela_secs++;
        }
    }
    uint32_t nm_symtab = add_shstr(".symtab");
    uint32_t nm_strtab = add_shstr(".strtab");
    uint32_t nm_shstr  = add_shstr(".shstrtab");
    uint32_t nm_gnustk = add_shstr(".note.GNU-stack");
    uint32_t total_shdrs = gnustk_shndx + 1 + num_rela_secs;

    out.clear();
    out.reserve(est_bytes);
    out.resize(sizeof(Ehdr), 0);

    auto pad_to = [&](uint64_t al) -> uint64_t {
        uint64_t pos = align_up64(out.size(), al);
        if (pos > out.size()) out.resize(pos, 0);
        return pos;
    };
    auto append_raw = [&](const void* ptr, size_t n) {
        if (n == 0) return;
        size_t pos = out.size();
        out.resize(pos + n);
        memcpy(out.data() + pos, ptr, n);
    };

    std::vector<Shdr> shdrs(total_shdrs);
    memset(shdrs.data(), 0, shdrs.size() * sizeof(Shdr));

    for (uint32_t s = 1; s <= num_content_secs; s++) {
        const MergedSec& ms = ctx.msecs[s];
        shdrs[s].sh_name = sec_shname[s];
        shdrs[s].sh_type = ms.sh_type;
        shdrs[s].sh_flags = ms.sh_flags;
        shdrs[s].sh_addralign = ms.sh_addralign;
        shdrs[s].sh_entsize = ms.sh_entsize;
        if (ms.sh_type == SHT_NOBITS) {
            shdrs[s].sh_offset = pad_to(16);
            shdrs[s].sh_size = ms.nobits_size;
        } else {
            uint64_t al = ms.sh_addralign;
            if (al < 16) al = 16;
            if (al > 4096) al = 4096;
            shdrs[s].sh_offset = pad_to(al);
            shdrs[s].sh_size = ms.total_data_size();
            if (ms.a_len) append_raw(ms.a_ptr, ms.a_len);
            if (ms.b_pad) out.resize(out.size() + ms.b_pad, 0);
            if (ms.b_len) append_raw(ms.b_ptr, ms.b_len);
        }
    }

    shdrs[symtab_shndx].sh_name = nm_symtab;
    shdrs[symtab_shndx].sh_type = SHT_SYMTAB;
    shdrs[symtab_shndx].sh_offset = pad_to(16);
    shdrs[symtab_shndx].sh_size = esyms.size() * sizeof(Sym);
    shdrs[symtab_shndx].sh_link = strtab_shndx;
    shdrs[symtab_shndx].sh_info = first_global;
    shdrs[symtab_shndx].sh_addralign = 8;
    shdrs[symtab_shndx].sh_entsize = sizeof(Sym);
    append_raw(esyms.data(), esyms.size() * sizeof(Sym));

    shdrs[strtab_shndx].sh_name = nm_strtab;
    shdrs[strtab_shndx].sh_type = SHT_STRTAB;
    shdrs[strtab_shndx].sh_offset = pad_to(16);
    shdrs[strtab_shndx].sh_size = strtab.size();
    shdrs[strtab_shndx].sh_addralign = 1;
    append_raw(strtab.data(), strtab.size());

    shdrs[shstr_shndx].sh_name = nm_shstr;
    shdrs[shstr_shndx].sh_type = SHT_STRTAB;
    shdrs[shstr_shndx].sh_offset = pad_to(16);
    shdrs[shstr_shndx].sh_size = shstrtab.size();
    shdrs[shstr_shndx].sh_addralign = 1;
    append_raw(shstrtab.data(), shstrtab.size());

    shdrs[gnustk_shndx].sh_name = nm_gnustk;
    shdrs[gnustk_shndx].sh_type = SHT_PROGBITS;
    shdrs[gnustk_shndx].sh_offset = pad_to(16);
    shdrs[gnustk_shndx].sh_size = 0;
    shdrs[gnustk_shndx].sh_addralign = 1;

    uint32_t ridx = gnustk_shndx + 1;
    for (uint32_t s = 1; s <= num_content_secs; s++) {
        if (ctx.msecs[s].relas.empty()) continue;
        shdrs[ridx].sh_name = rela_shname[s];
        shdrs[ridx].sh_type = SHT_RELA;
        shdrs[ridx].sh_flags = SHF_INFO_LINK;
        shdrs[ridx].sh_offset = pad_to(16);
        shdrs[ridx].sh_size = ctx.msecs[s].relas.size() * sizeof(Rela);
        shdrs[ridx].sh_link = symtab_shndx;
        shdrs[ridx].sh_info = s;
        shdrs[ridx].sh_addralign = 8;
        shdrs[ridx].sh_entsize = sizeof(Rela);
        append_raw(ctx.msecs[s].relas.data(), ctx.msecs[s].relas.size() * sizeof(Rela));
        ridx++;
    }

    uint64_t shoff = pad_to(16);
    append_raw(shdrs.data(), shdrs.size() * sizeof(Shdr));

    Ehdr eh{};
    eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2; eh.e_ident[5] = 1; eh.e_ident[6] = 1;
    eh.e_type = ET_REL;
    eh.e_machine = EM_X86_64;
    eh.e_version = 1;
    eh.e_shoff = shoff;
    eh.e_ehsize = sizeof(Ehdr);
    eh.e_shentsize = sizeof(Shdr);
    eh.e_shnum = (uint16_t)total_shdrs;
    eh.e_shstrndx = (uint16_t)shstr_shndx;
    memcpy(out.data(), &eh, sizeof(Ehdr));
}

} // namespace

bool merge_elf64_objs(
    const uint8_t* a_buf, size_t a_sz,
    const uint8_t* b_buf, size_t b_sz,
    std::vector<uint8_t>& out)
{
    ParsedElf A, B;
    if (!A.parse(a_buf, a_sz) || !B.parse(b_buf, b_sz)) return false;

    MergeCtx ctx;
    merge_content_sections(A, B, ctx);
    build_unified_symtab(A, B, ctx);
    merge_relocations(A, B, ctx);
    serialize_merged_elf(ctx, a_sz + b_sz + 4096, out);
    return true;
}

} // namespace host_elf
