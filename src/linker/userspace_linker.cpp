#include "linker/gpu_linker.hpp"
#include "linker/elf_archive_loader.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace gpu_linker {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint64_t align_up(uint64_t v, uint64_t a) {
    if (a <= 1) return v;
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline void write_le16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

inline void write_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

inline void write_le64(uint8_t* p, uint64_t v) {
    write_le32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    write_le32(p + 4, (uint32_t)(v >> 32));
}

inline uint64_t host_fnv1a_hash(const char* s, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint32_t host_strnlen_safe(const char* s, uint64_t max_len) {
    uint32_t n = 0;
    while ((uint64_t)n < max_len && s[n] != '\0') n++;
    return n;
}

// ============================================================
// Exact 1:1 Small-Link Host Fast Path (<= 32 objs, <= 8 MB total)
// Eliminates ~15 cudaMalloc/cudaMemcpy/cudaFree syncs on tiny userspace links!
// ============================================================
bool host_elf_index_objects(
    const std::vector<const uint8_t*>& host_ptrs,
    const std::vector<size_t>&         obj_sizes,
    GpuIndexOutput&                    out,
    std::string&                       err_msg)
{
    out.release_device();
    uint32_t num_objs = (uint32_t)host_ptrs.size();
    out.num_objs = num_objs;
    out.h_objs.resize(num_objs);
    if (num_objs == 0) {
        out.total_secs = out.total_syms = out.total_relocs = 0;
        out.h_in_secs.clear(); out.h_in_syms.clear(); out.h_relocs.clear();
        return true;
    }

    uint32_t sec_acc = 0, sym_acc = 0, rel_acc = 0;
    for (uint32_t oi = 0; oi < num_objs; oi++) {
        GpuObjMeta m;
        memset(&m, 0, sizeof(m));
        m.buf_off         = 0;
        m.buf_size        = obj_sizes[oi];
        m.symtab_shndx    = INVALID_U32;
        m.strtab_shndx    = INVALID_U32;
        m.shstr_shndx     = INVALID_U32;
        m.shndx_ext_shndx = INVALID_U32;

        const uint8_t* buf = host_ptrs[oi];
        if (!buf || m.buf_size < sizeof(elf64::Ehdr)) {
            err_msg = "invalid or unsupported ELF64 relocatable object at index " + std::to_string(oi);
            return false;
        }
        const auto* eh = reinterpret_cast<const elf64::Ehdr*>(buf);
        if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' ||
            eh->e_ident[2] != 'L'  || eh->e_ident[3] != 'F' ||
            eh->e_type != ET_REL   || eh->e_machine != elf64::EM_X86_64) {
            err_msg = "invalid or unsupported ELF64 relocatable object at index " + std::to_string(oi);
            return false;
        }
        if (eh->e_shoff == 0 || eh->e_shoff + sizeof(elf64::Shdr) > m.buf_size) {
            err_msg = "invalid or unsupported ELF64 relocatable object at index " + std::to_string(oi);
            return false;
        }
        const auto* sh = reinterpret_cast<const elf64::Shdr*>(buf + eh->e_shoff);
        uint32_t nsh = eh->e_shnum;
        if (nsh == 0) nsh = (uint32_t)sh[0].sh_size;
        if (eh->e_shoff + (uint64_t)nsh * sizeof(elf64::Shdr) > m.buf_size) {
            err_msg = "invalid or unsupported ELF64 relocatable object at index " + std::to_string(oi);
            return false;
        }
        uint32_t shstrndx = eh->e_shstrndx;
        if (shstrndx == SHN_XINDEX) shstrndx = sh[0].sh_link;

        m.num_secs    = nsh;
        m.shstr_shndx = (shstrndx < nsh) ? shstrndx : INVALID_U32;
        if (m.shstr_shndx != INVALID_U32 &&
            sh[m.shstr_shndx].sh_offset + sh[m.shstr_shndx].sh_size <= m.buf_size) {
            m.shstr_off  = sh[m.shstr_shndx].sh_offset;
            m.shstr_size = sh[m.shstr_shndx].sh_size;
        }
        uint32_t reloc_sum = 0;
        for (uint32_t i = 0; i < nsh; i++) {
            uint32_t st = sh[i].sh_type;
            if (st == elf64::SHT_SYMTAB) {
                m.symtab_shndx = i;
                if (sh[i].sh_offset + sh[i].sh_size <= m.buf_size) {
                    m.symtab_off = sh[i].sh_offset;
                    m.num_syms   = (uint32_t)(sh[i].sh_size / sizeof(elf64::Sym));
                }
                if (sh[i].sh_link < nsh) {
                    m.strtab_shndx = sh[i].sh_link;
                    const auto& str_sh = sh[m.strtab_shndx];
                    if (str_sh.sh_offset + str_sh.sh_size <= m.buf_size) {
                        m.strtab_off  = str_sh.sh_offset;
                        m.strtab_size = str_sh.sh_size;
                    }
                }
            } else if (st == SHT_SYMTAB_SHNDX) {
                m.shndx_ext_shndx = i;
                if (sh[i].sh_offset + sh[i].sh_size <= m.buf_size) {
                    m.shndx_ext_off = sh[i].sh_offset;
                }
            } else if (st == elf64::SHT_RELA) {
                if (sh[i].sh_offset + sh[i].sh_size <= m.buf_size) {
                    reloc_sum += (uint32_t)(sh[i].sh_size / sizeof(elf64::Rela));
                }
            }
        }
        m.num_relocs = reloc_sum;
        m.sec_base   = sec_acc;
        m.sym_base   = sym_acc;
        m.reloc_base = rel_acc;
        sec_acc += m.num_secs;
        sym_acc += m.num_syms;
        rel_acc += m.num_relocs;
        out.h_objs[oi] = m;
    }

    out.total_secs   = sec_acc;
    out.total_syms   = sym_acc;
    out.total_relocs = rel_acc;
    out.h_in_secs.resize(sec_acc);
    out.h_in_syms.resize(sym_acc);
    out.h_relocs.resize(rel_acc);

    for (uint32_t oi = 0; oi < num_objs; oi++) {
        const GpuObjMeta& obj = out.h_objs[oi];
        const uint8_t* buf = host_ptrs[oi];
        const auto* eh = reinterpret_cast<const elf64::Ehdr*>(buf);
        const auto* sh = reinterpret_cast<const elf64::Shdr*>(buf + eh->e_shoff);

        // Sections
        for (uint32_t si = 0; si < obj.num_secs; si++) {
            const auto& s = sh[si];
            GpuInSec& dst = out.h_in_secs[obj.sec_base + si];
            memset(&dst, 0, sizeof(dst));
            dst.obj_idx        = oi;
            dst.shndx          = si;
            dst.sh_type        = s.sh_type;
            dst.name_off       = s.sh_name;
            dst.merged_sec_idx = INVALID_U32;
            dst.sh_flags       = s.sh_flags;
            dst.sh_offset      = s.sh_offset;
            dst.sh_size        = s.sh_size;
            dst.sh_addralign   = (s.sh_addralign > 0) ? s.sh_addralign : 1ULL;
            dst.out_file_off   = INVALID_U64;
            if (obj.shstr_size > 0 && (uint64_t)s.sh_name < obj.shstr_size) {
                const char* nm = reinterpret_cast<const char*>(buf + obj.shstr_off + s.sh_name);
                dst.name_len = host_strnlen_safe(nm, obj.shstr_size - s.sh_name);
            }
        }

        // Symbols
        if (obj.num_syms > 0) {
            const auto* syms = reinterpret_cast<const elf64::Sym*>(buf + obj.symtab_off);
            const uint32_t* xtab = (obj.shndx_ext_shndx != INVALID_U32)
                                       ? reinterpret_cast<const uint32_t*>(buf + obj.shndx_ext_off)
                                       : nullptr;
            for (uint32_t syi = 0; syi < obj.num_syms; syi++) {
                const auto& s = syms[syi];
                GpuInSym& dst = out.h_in_syms[obj.sym_base + syi];
                memset(&dst, 0, sizeof(dst));
                dst.obj_idx        = oi;
                dst.sym_idx        = syi;
                dst.name_off       = s.st_name;
                dst.st_value       = s.st_value;
                dst.st_size        = s.st_size;
                dst.st_bind        = s.st_info >> 4;
                dst.st_type        = s.st_info & 0xf;
                dst.st_other       = s.st_other;
                dst.global_sym_idx = -1;
                uint32_t shndx_full = s.st_shndx;
                if (shndx_full == SHN_XINDEX && xtab) shndx_full = xtab[syi];
                dst.st_shndx_full = shndx_full;
                if (obj.strtab_size > 0 && s.st_name > 0 && (uint64_t)s.st_name < obj.strtab_size) {
                    const char* nm = reinterpret_cast<const char*>(buf + obj.strtab_off + s.st_name);
                    uint32_t nlen = host_strnlen_safe(nm, obj.strtab_size - s.st_name);
                    dst.name_len  = nlen;
                    dst.name_hash = (nlen > 0) ? host_fnv1a_hash(nm, nlen) : 0ULL;
                }
            }
        }

        // Relocations
        uint32_t cursor = obj.reloc_base;
        for (uint32_t si = 0; si < obj.num_secs; si++) {
            if (sh[si].sh_type != elf64::SHT_RELA) continue;
            if (sh[si].sh_offset + sh[si].sh_size > obj.buf_size) continue;
            uint32_t nr = (uint32_t)(sh[si].sh_size / sizeof(elf64::Rela));
            if (nr == 0) continue;
            uint32_t target_sec = (sh[si].sh_info < obj.num_secs) ? (obj.sec_base + sh[si].sh_info) : INVALID_U32;
            const auto* rels = reinterpret_cast<const elf64::Rela*>(buf + sh[si].sh_offset);
            for (uint32_t r = 0; r < nr; r++) {
                const auto& re = rels[r];
                uint32_t sym_local = (uint32_t)(re.r_info >> 32);
                uint32_t r_type    = (uint32_t)(re.r_info & 0xFFFFFFFFULL);
                GpuRelocWork& w = out.h_relocs[cursor + r];
                w.obj_idx           = oi;
                w.target_in_sec_idx = target_sec;
                w.in_sym_idx        = (sym_local < obj.num_syms) ? (obj.sym_base + sym_local) : INVALID_U32;
                w.r_type            = r_type;
                w.r_offset          = re.r_offset;
                w.r_addend          = re.r_addend;
            }
            cursor += nr;
        }
    }
    return true;
}

inline uint32_t host_vis_constrain_rank(uint8_t st_other) {
    uint8_t v = st_other & 3u;
    if (v == 0u) return 0u; // STV_DEFAULT
    if (v == 3u) return 1u; // STV_PROTECTED
    if (v == 2u) return 2u; // STV_HIDDEN
    return 3u;              // STV_INTERNAL
}

inline uint8_t host_rank_to_vis(uint32_t r) {
    if (r == 3u) return STV_INTERNAL;
    if (r == 2u) return STV_HIDDEN;
    if (r == 1u) return STV_PROTECTED;
    return STV_DEFAULT;
}

bool host_sym_resolve_all(
    const std::vector<const uint8_t*>& host_ptrs,
    GpuIndexOutput&                    idx,
    const uint8_t*                     sec_live,
    GpuSymResolveOutput&               out)
{
    out.release_device();
    out.num_global_syms = 0;
    out.h_global_syms.clear();
    uint32_t total_syms   = idx.total_syms;
    uint32_t total_relocs = idx.total_relocs;
    if (total_syms == 0) return true;

    auto sym_rank = [&](const GpuInSym& s, const GpuObjMeta& obj) -> uint32_t {
        if (s.st_shndx_full == elf64::SHN_UNDEF) return (s.st_bind == elf64::STB_WEAK) ? 1u : 2u;
        if (s.st_shndx_full == SHN_COMMON) return 3u;
        if (s.st_shndx_full == SHN_ABS) return (s.st_bind == elf64::STB_WEAK) ? 4u : 5u;
        if (s.st_shndx_full < obj.num_secs && sec_live[obj.sec_base + s.st_shndx_full] == 0) {
            return (s.st_bind == elf64::STB_WEAK) ? 1u : 2u;
        }
        return (s.st_bind == elf64::STB_WEAK) ? 4u : 5u;
    };

    std::unordered_map<std::string_view, uint32_t> sv_to_gid;
    sv_to_gid.reserve(total_syms);
    std::vector<uint64_t> best_key;
    std::vector<uint64_t> common_size;
    std::vector<uint64_t> common_align;
    std::vector<uint32_t> vis_rank;
    best_key.reserve(total_syms / 2 + 16);
    common_size.reserve(total_syms / 2 + 16);
    common_align.reserve(total_syms / 2 + 16);
    vis_rank.reserve(total_syms / 2 + 16);

    for (uint32_t i = 0; i < total_syms; i++) {
        auto& s = idx.h_in_syms[i];
        if (s.st_bind == elf64::STB_LOCAL || s.name_len == 0 || s.name_hash == 0ULL ||
            s.st_type == elf64::STT_SECTION || s.st_type == STT_FILE) {
            s.global_sym_idx = -1;
            continue;
        }
        const auto& obj = idx.h_objs[s.obj_idx];
        std::string_view sv(reinterpret_cast<const char*>(host_ptrs[s.obj_idx] + obj.strtab_off + s.name_off), s.name_len);
        auto [it, ins] = sv_to_gid.emplace(sv, (uint32_t)best_key.size());
        uint32_t gid = it->second;
        if (ins) {
            best_key.push_back(0ULL);
            common_size.push_back(0ULL);
            common_align.push_back(0ULL);
            vis_rank.push_back(0u);
        }
        s.global_sym_idx = (int32_t)gid;
        uint32_t vr = host_vis_constrain_rank(s.st_other);
        if (vr > vis_rank[gid]) vis_rank[gid] = vr;
        uint32_t rank = sym_rank(s, obj);
        uint64_t key = ((uint64_t)rank << 32) | (uint64_t)(0xFFFFFFFFu - i);
        if (key > best_key[gid]) best_key[gid] = key;
        if (rank == 3u) {
            if (s.st_size > common_size[gid]) common_size[gid] = s.st_size;
            uint64_t al = (s.st_value > 0) ? s.st_value : 1ULL;
            if (al > common_align[gid]) common_align[gid] = al;
        }
    }

    uint32_t num_gsyms = (uint32_t)best_key.size();
    out.num_global_syms = num_gsyms;
    out.h_global_syms.resize(num_gsyms);
    for (uint32_t g = 0; g < num_gsyms; g++) {
        GpuGlobalSym z;
        memset(&z, 0, sizeof(z));
        z.name_obj_idx        = INVALID_U32;
        z.def_obj_idx         = INVALID_U32;
        z.def_in_sec_idx      = INVALID_U32;
        z.def_sym_idx         = INVALID_U32;
        z.dso_idx             = INVALID_U32;
        z.dup_obj_idx         = INVALID_U32;
        z.first_ref_reloc_idx = INVALID_U32;
        z.st_other            = host_rank_to_vis(vis_rank[g]);
        out.h_global_syms[g]  = z;
    }

    for (uint32_t i = 0; i < total_syms; i++) {
        const auto& s = idx.h_in_syms[i];
        if (s.global_sym_idx < 0) continue;
        uint32_t gid = (uint32_t)s.global_sym_idx;
        const auto& obj = idx.h_objs[s.obj_idx];
        uint32_t rank = sym_rank(s, obj);
        uint64_t key = ((uint64_t)rank << 32) | (uint64_t)(0xFFFFFFFFu - i);
        auto& g = out.h_global_syms[gid];
        if (key == best_key[gid]) {
            g.name_hash    = s.name_hash;
            g.name_obj_idx = s.obj_idx;
            g.name_off     = s.name_off;
            g.name_len     = s.name_len;
            g.st_type      = s.st_type;
            g.st_bind      = s.st_bind;
            if (rank == 5u || rank == 4u) {
                g.state       = (rank == 5u) ? SYM_STRONG_DEF : SYM_WEAK_DEF;
                g.def_obj_idx = s.obj_idx;
                g.def_sym_idx = i;
                g.st_value    = s.st_value;
                g.st_size     = s.st_size;
                if (s.st_shndx_full == SHN_ABS) {
                    g.def_in_sec_idx = INVALID_U32;
                    g.is_abs         = 1;
                } else {
                    g.def_in_sec_idx = obj.sec_base + s.st_shndx_full;
                    g.is_abs         = 0;
                }
                if (s.st_type == elf64::STT_TLS) g.flags |= GSYM_IS_TLS;
                if (s.st_type == STT_GNU_IFUNC)  g.flags |= GSYM_IS_IFUNC;
            } else if (rank == 3u) {
                g.state          = SYM_COMMON;
                g.def_obj_idx    = s.obj_idx;
                g.def_in_sec_idx = INVALID_U32;
                g.def_sym_idx    = i;
                g.st_value       = common_align[gid];
                g.st_size        = common_size[gid];
                g.st_type        = elf64::STT_OBJECT;
            } else {
                g.state          = (rank == 1u) ? SYM_WEAK_UNDEF : SYM_UNDEF;
                g.def_obj_idx    = INVALID_U32;
                g.def_in_sec_idx = INVALID_U32;
                g.def_sym_idx    = INVALID_U32;
                g.st_value       = 0;
                g.st_size        = 0;
            }
        } else if (rank == 5u) {
            if (s.obj_idx < g.dup_obj_idx) g.dup_obj_idx = s.obj_idx;
        }
    }

    for (uint32_t r = 0; r < total_relocs; r++) {
        const auto& w = idx.h_relocs[r];
        if (w.r_type == R_X86_64_NONE) continue;
        if (w.target_in_sec_idx == INVALID_U32 || sec_live[w.target_in_sec_idx] == 0) continue;
        if (w.in_sym_idx == INVALID_U32) continue;

        auto& sym = idx.h_in_syms[w.in_sym_idx];
        uint32_t rt = w.r_type;
        bool is_got_reloc   = (rt == R_X86_64_GOTPCREL || rt == R_X86_64_GOTPCRELX ||
                               rt == R_X86_64_REX_GOTPCRELX || rt == R_X86_64_GOT32 ||
                               rt == R_X86_64_GOT64 || rt == R_X86_64_GOTPCREL64);
        bool is_gottpoff    = (rt == R_X86_64_GOTTPOFF);
        bool is_plt_reloc   = (rt == R_X86_64_PLT32 || rt == R_X86_64_PLTOFF64);
        bool is_direct_addr = (rt == R_X86_64_64 || rt == R_X86_64_PC32 || rt == R_X86_64_32 ||
                               rt == R_X86_64_32S || rt == R_X86_64_PC64 ||
                               rt == R_X86_64_16 || rt == R_X86_64_PC16 ||
                               rt == R_X86_64_8  || rt == R_X86_64_PC8);

        if (sym.global_sym_idx < 0) {
            if (is_got_reloc) sym.local_flags |= 1u;
            if (is_gottpoff)  sym.local_flags |= 2u;
            continue;
        }
        auto& g = out.h_global_syms[sym.global_sym_idx];
        g.flags |= GSYM_REFERENCED;
        if (is_got_reloc)   g.flags |= GSYM_NEEDS_GOT;
        if (is_gottpoff)    g.flags |= GSYM_NEEDS_GOTTPOFF;
        if (is_plt_reloc)   g.flags |= GSYM_NEEDS_PLT;
        if (is_direct_addr) g.flags |= GSYM_ADDR_TAKEN;
        if (r < g.first_ref_reloc_idx) g.first_ref_reloc_idx = r;
    }
    return true;
}

bool host_scatter_and_patch(
    const std::vector<const uint8_t*>& host_ptrs,
    const GpuIndexOutput&              idx,
    const std::vector<GpuGlobalSym>&   gsyms,
    const GpuPatchParams&              params,
    uint64_t                           rx_file_start,
    uint64_t                           rx_file_end,
    std::vector<uint8_t>&              out_image,
    GpuPatchStats&                     patch_stats)
{
    patch_stats = GpuPatchStats{};
    out_image.resize((size_t)params.out_image_size);
    if (params.out_image_size == 0) return true;
    if (rx_file_end > rx_file_start && rx_file_end <= params.out_image_size) {
        if (rx_file_start > 0) memset(out_image.data(), 0, (size_t)rx_file_start);
        memset(out_image.data() + rx_file_start, 0x90, (size_t)(rx_file_end - rx_file_start));
        if (rx_file_end < params.out_image_size) {
            memset(out_image.data() + rx_file_end, 0, (size_t)(params.out_image_size - rx_file_end));
        }
    } else {
        memset(out_image.data(), 0, (size_t)params.out_image_size);
    }

    for (uint32_t si = 0; si < idx.total_secs; si++) {
        const auto& sec = idx.h_in_secs[si];
        if (sec.merged_sec_idx == INVALID_U32 || sec.sh_type == elf64::SHT_NOBITS ||
            sec.sh_size == 0 || sec.out_file_off == INVALID_U64) continue;
        const auto& obj = idx.h_objs[sec.obj_idx];
        if (sec.sh_offset + sec.sh_size > obj.buf_size ||
            sec.out_file_off + sec.sh_size > params.out_image_size) continue;
        memcpy(out_image.data() + sec.out_file_off, host_ptrs[sec.obj_idx] + sec.sh_offset, (size_t)sec.sh_size);
    }

    if (params.skip_relocs) return true;

    auto record_err = [&](uint32_t r, uint32_t kind, uint64_t val, uint64_t site) {
        if (patch_stats.errors.size() < 256u) {
            patch_stats.errors.push_back({r, kind, val, site});
        }
    };

    uint8_t* d_out = out_image.data();
    const uint64_t GOT = params.got_base_vaddr;

    for (uint32_t r = 0; r < idx.total_relocs; r++) {
        const auto& w = idx.h_relocs[r];
        if (w.r_type == R_X86_64_NONE) continue;
        if (w.target_in_sec_idx == INVALID_U32 || w.in_sym_idx == INVALID_U32) continue;
        const auto& tsec = idx.h_in_secs[w.target_in_sec_idx];
        if (tsec.merged_sec_idx == INVALID_U32 || tsec.sh_type == elf64::SHT_NOBITS ||
            tsec.out_file_off == INVALID_U64) continue;

        const bool is_non_alloc = ((tsec.sh_flags & elf64::SHF_ALLOC) == 0);

        uint64_t P       = tsec.out_vaddr + w.r_offset;
        uint64_t out_off = tsec.out_file_off + w.r_offset;
        int64_t  A       = w.r_addend;

        const auto& sym = idx.h_in_syms[w.in_sym_idx];
        uint64_t S = 0, L = 0, G = 0, GT = 0, sym_size = 0;
        bool is_static_def          = false;
        bool is_tls                 = false;
        bool sym_undef_or_discarded = false;

        if (sym.global_sym_idx < 0) {
            sym_size = sym.st_size;
            G        = sym.local_got_vaddr;
            GT       = sym.local_gottpoff_vaddr;
            if (sym.st_shndx_full == SHN_ABS) {
                S = L = sym.st_value;
                is_static_def = true;
            } else if (sym.st_shndx_full != elf64::SHN_UNDEF) {
                const auto& obj = idx.h_objs[sym.obj_idx];
                if (sym.st_shndx_full < obj.num_secs) {
                    const auto& dsec = idx.h_in_secs[obj.sec_base + sym.st_shndx_full];
                    if (dsec.merged_sec_idx == INVALID_U32) {
                        S = L = 0;
                        sym_undef_or_discarded = true;
                    } else {
                        S = L = dsec.out_vaddr + sym.st_value;
                        is_tls = (sym.st_type == elf64::STT_TLS) || ((dsec.sh_flags & elf64::SHF_TLS) != 0);
                        is_static_def = !is_tls && (sym.st_type != STT_GNU_IFUNC);
                    }
                } else {
                    sym_undef_or_discarded = true;
                }
            } else {
                sym_undef_or_discarded = true;
            }
        } else {
            const auto& g = gsyms[sym.global_sym_idx];
            sym_size = g.st_size;
            G        = g.got_vaddr;
            GT       = g.gottpoff_vaddr;
            is_tls   = (g.flags & GSYM_IS_TLS) != 0;
            bool is_ifunc = (g.flags & GSYM_IS_IFUNC) != 0;
            if (g.state == SYM_UNDEF) {
                if (!is_non_alloc) {
                    record_err(r, RELOC_ERR_UNDEF_SYM, 0, P);
                    continue;
                }
                S = L = 0;
                sym_undef_or_discarded = true;
            } else if (g.state == SYM_DYNAMIC) {
                if (g.copy_vaddr != 0)     S = g.copy_vaddr;
                else if (g.plt_vaddr != 0) S = g.plt_vaddr;
                else if (is_non_alloc)     sym_undef_or_discarded = true;
                L = (g.plt_vaddr != 0) ? g.plt_vaddr : S;
            } else if (g.state == SYM_WEAK_UNDEF) {
                S = L = 0;
                sym_undef_or_discarded = true;
            } else {
                S = (is_ifunc && g.plt_vaddr != 0) ? g.plt_vaddr : g.resolved_vaddr;
                L = (g.plt_vaddr != 0) ? g.plt_vaddr : S;
                is_static_def = !is_tls && !is_ifunc && (g.is_preemptible == 0);
            }
        }

        auto check_oob = [&](uint64_t width) -> bool {
            if (w.r_offset + width > tsec.sh_size || out_off + width > params.out_image_size) {
                record_err(r, RELOC_ERR_OOB_OFFSET, out_off, P);
                return true;
            }
            return false;
        };

        uint8_t* dst = d_out + out_off;
        if (is_non_alloc && sym_undef_or_discarded) {
            switch (w.r_type) {
                case R_X86_64_64:
                case R_X86_64_PC64:
                case R_X86_64_DTPOFF64:
                case R_X86_64_TPOFF64:
                case R_X86_64_SIZE64:
                    if (check_oob(8)) continue;
                    write_le64(dst, 0ULL);
                    break;
                case R_X86_64_32:
                case R_X86_64_32S:
                case R_X86_64_PC32:
                case R_X86_64_PLT32:
                case R_X86_64_DTPOFF32:
                case R_X86_64_TPOFF32:
                case R_X86_64_SIZE32:
                    if (check_oob(4)) continue;
                    write_le32(dst, 0u);
                    break;
                case R_X86_64_16:
                case R_X86_64_PC16:
                    if (check_oob(2)) continue;
                    write_le16(dst, 0u);
                    break;
                case R_X86_64_8:
                case R_X86_64_PC8:
                    if (check_oob(1)) continue;
                    dst[0] = 0u;
                    break;
                default:
                    break;
            }
            patch_stats.num_relocs_patched++;
            continue;
        }
        switch (w.r_type) {
            case R_X86_64_64: {
                if (check_oob(8)) continue;
                uint64_t val = (uint64_t)((int64_t)S + A);
                if (params.is_et_dyn && !is_non_alloc && sym.global_sym_idx >= 0) {
                    const auto& g = gsyms[sym.global_sym_idx];
                    if ((g.state == SYM_DYNAMIC && g.copy_vaddr == 0) || g.is_preemptible != 0) {
                        val = 0ULL;
                    }
                }
                write_le64(dst, val);
                break;
            }
            case R_X86_64_PC32: {
                if (check_oob(4)) continue;
                int64_t val = (int64_t)S + A - (int64_t)P;
                if (val < INT32_MIN || val > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)val);
                break;
            }
            case R_X86_64_PLT32: {
                if (check_oob(4)) continue;
                int64_t val = (int64_t)L + A - (int64_t)P;
                if (val < INT32_MIN || val > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)val);
                break;
            }
            case R_X86_64_GOT32: {
                if (check_oob(4)) continue;
                if (G == 0) { record_err(r, RELOC_ERR_MISSING_GOT, 0, P); continue; }
                int64_t val = (int64_t)G + A - (int64_t)GOT;
                if (val < INT32_MIN || val > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_32S, (uint64_t)val, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)val);
                break;
            }
            case R_X86_64_GOTPCREL: {
                if (check_oob(4)) continue;
                if (G == 0) { record_err(r, RELOC_ERR_MISSING_GOT, 0, P); continue; }
                int64_t val = (int64_t)G + A - (int64_t)P;
                if (val < INT32_MIN || val > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)val);
                break;
            }
            case R_X86_64_GOTPCRELX:
            case R_X86_64_REX_GOTPCRELX: {
                if (check_oob(4)) continue;
                bool relaxed = false;
                if (params.relax_got && is_static_def && w.r_offset >= 2 && out_off >= 2) {
                    uint8_t op = d_out[out_off - 2], modrm = d_out[out_off - 1];
                    if (op == 0x8bu && (modrm & 0xc7u) == 0x05u) {
                        int64_t direct = (int64_t)S + A - (int64_t)P;
                        if (direct >= INT32_MIN && direct <= INT32_MAX) {
                            d_out[out_off - 2] = 0x8du;
                            write_le32(dst, (uint32_t)(int32_t)direct);
                            patch_stats.num_got_relaxations++;
                            relaxed = true;
                        }
                    }
                }
                if (!relaxed) {
                    if (G == 0) { record_err(r, RELOC_ERR_MISSING_GOT, 0, P); continue; }
                    int64_t val = (int64_t)G + A - (int64_t)P;
                    if (val < INT32_MIN || val > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P); continue; }
                    write_le32(dst, (uint32_t)(int32_t)val);
                }
                break;
            }
            case R_X86_64_32: {
                if (check_oob(4)) continue;
                uint64_t val = (uint64_t)((int64_t)S + A);
                if (val > 0xFFFFFFFFULL) { record_err(r, RELOC_ERR_OVERFLOW_32, val, P); continue; }
                write_le32(dst, (uint32_t)val);
                break;
            }
            case R_X86_64_32S: {
                if (check_oob(4)) continue;
                int64_t val = (int64_t)S + A;
                if (val < INT32_MIN || val > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_32S, (uint64_t)val, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)val);
                break;
            }
            case R_X86_64_16: {
                if (check_oob(2)) continue;
                uint64_t val = (uint64_t)((int64_t)S + A);
                if (val > 0xFFFFULL) { record_err(r, RELOC_ERR_OVERFLOW_16, val, P); continue; }
                write_le16(dst, (uint16_t)val);
                break;
            }
            case R_X86_64_PC16: {
                if (check_oob(2)) continue;
                int64_t val = (int64_t)S + A - (int64_t)P;
                if (val < -32768LL || val > 32767LL) { record_err(r, RELOC_ERR_OVERFLOW_16, (uint64_t)val, P); continue; }
                write_le16(dst, (uint16_t)(int16_t)val);
                break;
            }
            case R_X86_64_8: {
                if (check_oob(1)) continue;
                uint64_t val = (uint64_t)((int64_t)S + A);
                if (val > 0xFFULL) { record_err(r, RELOC_ERR_OVERFLOW_8, val, P); continue; }
                dst[0] = (uint8_t)val;
                break;
            }
            case R_X86_64_PC8: {
                if (check_oob(1)) continue;
                int64_t val = (int64_t)S + A - (int64_t)P;
                if (val < -128LL || val > 127LL) { record_err(r, RELOC_ERR_OVERFLOW_8, (uint64_t)val, P); continue; }
                dst[0] = (uint8_t)(int8_t)val;
                break;
            }
            case R_X86_64_DTPOFF64: {
                if (check_oob(8)) continue;
                int64_t dtpoff = (int64_t)(S - params.tls_vaddr) + A;
                write_le64(dst, (uint64_t)dtpoff);
                break;
            }
            case R_X86_64_DTPOFF32: {
                if (check_oob(4)) continue;
                int64_t dtpoff = (int64_t)(S - params.tls_vaddr) + A;
                if (dtpoff < INT32_MIN || dtpoff > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_32S, (uint64_t)dtpoff, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)dtpoff);
                break;
            }
            case R_X86_64_TPOFF64: {
                if (check_oob(8)) continue;
                int64_t tpoff = (int64_t)(S - params.tls_vaddr) - (int64_t)params.tls_block_size + A;
                write_le64(dst, (uint64_t)tpoff);
                break;
            }
            case R_X86_64_GOTTPOFF: {
                if (check_oob(4)) continue;
                if (GT == 0) { record_err(r, RELOC_ERR_MISSING_TLS, 0, P); continue; }
                int64_t val = (int64_t)GT + A - (int64_t)P;
                if (val < INT32_MIN || val > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)val);
                break;
            }
            case R_X86_64_TPOFF32: {
                if (check_oob(4)) continue;
                int64_t tpoff = (int64_t)(S - params.tls_vaddr) - (int64_t)params.tls_block_size + A;
                if (tpoff < INT32_MIN || tpoff > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_32S, (uint64_t)tpoff, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)tpoff);
                break;
            }
            case R_X86_64_PC64:
                if (check_oob(8)) continue;
                write_le64(dst, (uint64_t)((int64_t)S + A - (int64_t)P));
                break;
            case R_X86_64_GOTOFF64:
                if (check_oob(8)) continue;
                write_le64(dst, (uint64_t)((int64_t)S + A - (int64_t)GOT));
                break;
            case R_X86_64_GOTPC32: {
                if (check_oob(4)) continue;
                int64_t val = (int64_t)GOT + A - (int64_t)P;
                if (val < INT32_MIN || val > INT32_MAX) { record_err(r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P); continue; }
                write_le32(dst, (uint32_t)(int32_t)val);
                break;
            }
            case R_X86_64_GOT64:
                if (check_oob(8)) continue;
                if (G == 0) { record_err(r, RELOC_ERR_MISSING_GOT, 0, P); continue; }
                write_le64(dst, (uint64_t)((int64_t)G + A - (int64_t)GOT));
                break;
            case R_X86_64_GOTPCREL64:
                if (check_oob(8)) continue;
                if (G == 0) { record_err(r, RELOC_ERR_MISSING_GOT, 0, P); continue; }
                write_le64(dst, (uint64_t)((int64_t)G + A - (int64_t)P));
                break;
            case R_X86_64_GOTPC64:
                if (check_oob(8)) continue;
                write_le64(dst, (uint64_t)((int64_t)GOT + A - (int64_t)P));
                break;
            case R_X86_64_PLTOFF64:
                if (check_oob(8)) continue;
                write_le64(dst, (uint64_t)((int64_t)L + A - (int64_t)GOT));
                break;
            case R_X86_64_SIZE32: {
                if (check_oob(4)) continue;
                uint64_t val = (uint64_t)((int64_t)sym_size + A);
                if (val > 0xFFFFFFFFULL) { record_err(r, RELOC_ERR_OVERFLOW_32, val, P); continue; }
                write_le32(dst, (uint32_t)val);
                break;
            }
            case R_X86_64_SIZE64:
                if (check_oob(8)) continue;
                write_le64(dst, (uint64_t)((int64_t)sym_size + A));
                break;
            default:
                record_err(r, RELOC_ERR_UNSUPPORTED, w.r_type, P);
                continue;
        }
        patch_stats.num_relocs_patched++;
    }
    return true;
}

inline uint32_t elf_sysv_hash(const char* s) {
    uint32_t h = 0, g = 0;
    while (*s) {
        h = (h << 4) + (uint8_t)(*s++);
        if ((g = h & 0xF0000000u) != 0) h ^= g >> 24;
        h &= ~g;
    }
    return h;
}

inline uint32_t elf_gnu_hash(const char* s) {
    uint32_t h = 5381u;
    for (unsigned char c; (c = (unsigned char)*s++) != 0; ) {
        h = (h << 5) + h + c;
    }
    return h;
}

inline bool is_valid_c_ident(const std::string& s) {
    if (s.empty()) return false;
    unsigned char c0 = (unsigned char)s[0];
    if (!(std::isalpha(c0) || c0 == '_')) return false;
    for (size_t i = 1; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        if (!(std::isalnum(c) || c == '_')) return false;
    }
    return true;
}

inline bool starts_with(const std::string& s, const char* prefix) {
    size_t n = strlen(prefix);
    return s.size() >= n && memcmp(s.data(), prefix, n) == 0;
}

std::string canonical_merged_sec_name(const std::string& nm, uint32_t sh_type, uint64_t sh_flags) {
    if (nm == ".init") return ".init";
    if (nm == ".fini") return ".fini";
    if (nm == ".text" || starts_with(nm, ".text.")) return ".text";
    if (nm == ".rodata" || starts_with(nm, ".rodata.") ||
        nm == ".lrodata" || starts_with(nm, ".lrodata.")) return ".rodata";
    if (nm == ".eh_frame") return ".eh_frame";
    if (nm == ".tdata" || starts_with(nm, ".tdata.")) return ".tdata";
    if (nm == ".tbss" || starts_with(nm, ".tbss.")) return ".tbss";
    if (nm == ".preinit_array" || starts_with(nm, ".preinit_array.")) return ".preinit_array";
    if (nm == ".init_array" || starts_with(nm, ".init_array.")) return ".init_array";
    if (nm == ".fini_array" || starts_with(nm, ".fini_array.")) return ".fini_array";
    if (nm == ".data.rel.ro" || starts_with(nm, ".data.rel.ro.")) return ".data.rel.ro";
    if (nm == ".tm_clone_table") return ".tm_clone_table";
    if (nm == ".data" || starts_with(nm, ".data.") ||
        nm == ".ldata" || starts_with(nm, ".ldata.")) return ".data";
    if (nm == ".bss" || starts_with(nm, ".bss.") ||
        nm == ".lbss" || starts_with(nm, ".lbss.")) return ".bss";
    (void)sh_type;
    (void)sh_flags;
    return nm;
}

GpuSegKind classify_seg_kind(const std::string& name, uint32_t sh_type, uint64_t sh_flags) {
    if ((sh_flags & elf64::SHF_ALLOC) == 0) return SEG_NON_ALLOC;
    if (sh_flags & elf64::SHF_TLS) return SEG_RW_TLS;
    if (sh_flags & elf64::SHF_EXECINSTR) return SEG_RX_CODE;
    if (sh_flags & elf64::SHF_WRITE) {
        if (sh_type == elf64::SHT_NOBITS) return SEG_RW_BSS;
        return SEG_RW_DATA;
    }
    if (name == ".interp" || name == ".gnu.hash" || name == ".hash" || name == ".dynsym" || name == ".dynstr" ||
        name == ".rela.dyn" || name == ".rela.plt" || name == ".rela.iplt") {
        return SEG_RO_META;
    }
    return SEG_RO_DATA;
}

// Parse priority suffix on .init_array.NNN / .fini_array.NNN (lower runs first for init, default 65536)
uint32_t parse_array_priority(const std::string& nm, const char* base) {
    size_t blen = strlen(base);
    if (nm.size() > blen + 1 && memcmp(nm.data(), base, blen) == 0 && nm[blen] == '.') {
        uint32_t v = 0;
        bool ok = true;
        for (size_t i = blen + 1; i < nm.size(); i++) {
            if (nm[i] >= '0' && nm[i] <= '9') v = v * 10u + (uint32_t)(nm[i] - '0');
            else { ok = false; break; }
        }
        if (ok) return v;
    }
    return 65536u;
}

// Host-side string reader for both host-mapped objects and VRAM-only objects
struct ObjStringReader {
    std::vector<const uint8_t*> obj_host_ptrs;
    std::vector<size_t>         obj_sizes;
    std::vector<std::vector<uint8_t>> vram_shstr_cache;
    std::vector<std::vector<uint8_t>> vram_str_cache;

    bool init(const std::vector<LoadedObj>& objs,
              const uint8_t*                d_obj_blob,
              const std::vector<GpuObjMeta>& h_objs,
              std::string&                  err) {
        size_t n = objs.size();
        obj_host_ptrs.resize(n, nullptr);
        obj_sizes.resize(n, 0);
        vram_shstr_cache.resize(n);
        vram_str_cache.resize(n);
        for (size_t i = 0; i < n; i++) {
            obj_sizes[i] = objs[i].size;
            if (objs[i].h_bytes) {
                obj_host_ptrs[i] = objs[i].h_bytes;
            } else if (objs[i].d_bytes) {
                // Only download tiny .shstrtab and .strtab slices for VRAM-only objects!
                const auto& m = h_objs[i];
                if (m.shstr_size > 0) {
                    vram_shstr_cache[i].resize((size_t)m.shstr_size);
                    cudaError_t ce = cudaMemcpy(
                        vram_shstr_cache[i].data(),
                        d_obj_blob + m.buf_off + m.shstr_off,
                        (size_t)m.shstr_size, cudaMemcpyDeviceToHost);
                    if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
                }
                if (m.strtab_size > 0) {
                    vram_str_cache[i].resize((size_t)m.strtab_size);
                    cudaError_t ce = cudaMemcpy(
                        vram_str_cache[i].data(),
                        d_obj_blob + m.buf_off + m.strtab_off,
                        (size_t)m.strtab_size, cudaMemcpyDeviceToHost);
                    if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
                }
            }
        }
        return true;
    }

    std::string sec_name(const std::vector<GpuObjMeta>& h_objs, const GpuInSec& sec) const {
        if (sec.name_len == 0) return {};
        uint32_t oi = sec.obj_idx;
        if (obj_host_ptrs[oi]) {
            const auto& m = h_objs[oi];
            if ((uint64_t)sec.name_off + sec.name_len <= m.shstr_size) {
                return std::string(reinterpret_cast<const char*>(
                    obj_host_ptrs[oi] + m.shstr_off + sec.name_off), sec.name_len);
            }
        } else if ((uint64_t)sec.name_off + sec.name_len <= vram_shstr_cache[oi].size()) {
            return std::string(reinterpret_cast<const char*>(
                vram_shstr_cache[oi].data() + sec.name_off), sec.name_len);
        }
        return {};
    }

    std::string sym_name(const std::vector<GpuObjMeta>& h_objs, uint32_t oi, uint32_t noff, uint32_t nlen) const {
        if (nlen == 0 || oi >= obj_host_ptrs.size()) return {};
        if (obj_host_ptrs[oi]) {
            const auto& m = h_objs[oi];
            if ((uint64_t)noff + nlen <= m.strtab_size) {
                return std::string(reinterpret_cast<const char*>(
                    obj_host_ptrs[oi] + m.strtab_off + noff), nlen);
            }
        } else if ((uint64_t)noff + nlen <= vram_str_cache[oi].size()) {
            return std::string(reinterpret_cast<const char*>(
                vram_str_cache[oi].data() + noff), nlen);
        }
        return {};
    }
};

struct MergedOutSec {
    std::string name;
    uint32_t    sh_type  = elf64::SHT_PROGBITS;
    uint64_t    sh_flags = elf64::SHF_ALLOC;
    uint64_t    align    = 1;
    uint64_t    size     = 0;
    uint64_t    vaddr    = 0;
    uint64_t    file_off = 0;
    uint32_t    sh_link  = 0;
    uint32_t    sh_info  = 0;
    uint64_t    sh_entsize = 0;
    GpuSegKind  seg_kind = SEG_RO_DATA;
    bool        is_synth = false;
    std::vector<uint32_t> input_secs;
    std::vector<uint8_t>  synth_bytes;
};

struct GotSlotPlan {
    enum Kind : uint8_t {
        STATIC_GLOBAL,
        STATIC_LOCAL,
        DYNAMIC_GLOB_DAT,
        STATIC_GOTTPOFF_GLOBAL,
        STATIC_GOTTPOFF_LOCAL,
        DYNAMIC_GOTTPOFF,
        IFUNC_IGOT,
    };
    Kind     kind           = STATIC_GLOBAL;
    uint32_t idx            = 0; // gid for global/dynamic/ifunc, flat in_sym_idx for local
    uint32_t dynsym_idx     = 0;
    uint64_t slot_off       = 0; // offset inside .got
    bool     needs_relative = false;
};

struct PltEntryPlan {
    uint32_t gid        = 0;
    uint32_t dynsym_idx = 0;
};

struct CopyRelocPlan {
    uint32_t gid        = 0;
    uint32_t dynsym_idx = 0;
    uint64_t bss_off    = 0;
    uint64_t size       = 0;
    uint64_t align      = 8;
};

struct DynSymPlan {
    std::string name;
    uint32_t    gid             = INVALID_U32;
    uint32_t    orig_idx        = 0;
    uint32_t    shndx_mid       = INVALID_U32;
    uint8_t     bind            = elf64::STB_GLOBAL;
    uint8_t     type            = elf64::STT_NOTYPE;
    uint8_t     other           = STV_DEFAULT;
    uint64_t    size            = 0;
    uint64_t    value           = 0;
    bool        is_copy_def     = false; // defined in .dynbss!
    bool        is_exported_def = false; // defined & exported from this module
    bool        is_abs          = false;
    bool        is_tls          = false;
    bool        is_canon_plt    = false;
};

struct EtDynRelaPlan {
    bool     is_relative       = true; // true -> R_X86_64_RELATIVE, false -> R_X86_64_64
    uint32_t target_in_sec_idx = 0;
    uint64_t r_offset          = 0;
    uint32_t in_sym_idx        = 0;
    uint32_t dynsym_idx        = 0;
    int64_t  r_addend          = 0;
};

struct IfuncPlan {
    uint32_t gid          = 0;
    uint64_t got_slot_off = 0;
    uint64_t iplt_off     = 0;
};

std::string format_hex(uint64_t v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long)v);
    return buf;
}

const char* reloc_err_name(uint32_t kind) {
    switch (kind) {
        case RELOC_ERR_UNDEF_SYM:     return "undefined symbol";
        case RELOC_ERR_OVERFLOW_32:   return "R_X86_64_32 relocation overflow (value > 0xffffffff)";
        case RELOC_ERR_OVERFLOW_32S:  return "R_X86_64_32S / signed 32-bit relocation overflow";
        case RELOC_ERR_OVERFLOW_PC32: return "R_X86_64_PC32 / PLT32 / GOTPCREL 32-bit displacement overflow";
        case RELOC_ERR_OVERFLOW_16:   return "16-bit relocation overflow";
        case RELOC_ERR_OVERFLOW_8:    return "8-bit relocation overflow";
        case RELOC_ERR_UNSUPPORTED:   return "unsupported x86_64 relocation type";
        case RELOC_ERR_MISSING_GOT:   return "missing GOT slot for GOT relocation";
        case RELOC_ERR_MISSING_PLT:   return "missing PLT slot for PLT relocation";
        case RELOC_ERR_MISSING_TLS:   return "missing TLS / GOTTPOFF slot";
        case RELOC_ERR_OOB_OFFSET:    return "relocation offset out of section bounds";
        default:                      return "unknown relocation error";
    }
}

bool write_file_with_mode(const std::string& path, const uint8_t* data, size_t size, mode_t mode, std::string& err) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, mode);
    if (fd < 0) {
        err = "cannot create output file '" + path + "'";
        return false;
    }
    size_t written = 0;
    while (written < size) {
        ssize_t n = ::write(fd, data + written, size - written);
        if (n < 0) {
            err = "write error on '" + path + "'";
            ::close(fd);
            return false;
        }
        written += (size_t)n;
    }
    ::fchmod(fd, mode);
    ::close(fd);
    return true;
}

} // namespace

// ============================================================
// Main GPU ELF64 User-Space Linker Orchestrator
// ============================================================
bool gpu_link_elf64(const GpuLinkRequest& req, GpuLinkResult& res) {
    res = GpuLinkResult{};
    auto t_total = Clock::now();

    if (req.output_path.empty()) {
        res.diagnostics.push_back({GpuLinkDiag::ERROR, "no output path specified", "", "", 0, ""});
        return false;
    }

    // --------------------------------------------------------
    // Stage 0: Ingest CRT, .o, .a, .so, GNU ld scripts
    // --------------------------------------------------------
    auto t0 = Clock::now();
    InputLoader loader(req);
    std::vector<LoadedObj> loaded_objs;
    std::vector<LoadedDso> dsos;
    std::string interp_path;
    uint32_t archive_pulled = 0;

    if (!loader.ingest_inputs(loaded_objs, dsos, interp_path, res.diagnostics, archive_pulled)) {
        res.stats.ms_load_inputs = elapsed_ms(t0);
        res.stats.ms_total       = elapsed_ms(t_total);
        return false;
    }
    if (loaded_objs.empty()) {
        res.diagnostics.push_back({GpuLinkDiag::ERROR, "no input object files", "", "", 0, ""});
        res.stats.ms_load_inputs = elapsed_ms(t0);
        res.stats.ms_total       = elapsed_ms(t_total);
        return false;
    }
    res.stats.ms_load_inputs = elapsed_ms(t0);

    // Helper: pack loaded_objs into contiguous 16B-aligned VRAM blob d_obj_blob
    uint8_t* d_obj_blob = nullptr;
    size_t   blob_size  = 0;
    std::vector<uint64_t> obj_offs;
    std::vector<uint64_t> obj_sizes;

    auto upload_objects_to_vram = [&]() -> bool {
        auto tu = Clock::now();
        if (d_obj_blob) { cudaFree(d_obj_blob); d_obj_blob = nullptr; }

        size_t n = loaded_objs.size();
        obj_offs.resize(n);
        obj_sizes.resize(n);
        uint64_t cur = 0;
        bool has_vram_only = false;
        for (size_t i = 0; i < n; i++) {
            cur = align_up(cur, 16ULL);
            obj_offs[i]  = cur;
            obj_sizes[i] = loaded_objs[i].size;
            cur += loaded_objs[i].size;
            if (loaded_objs[i].d_bytes != nullptr) has_vram_only = true;
        }
        blob_size = (size_t)align_up(cur, 16ULL);
        if (blob_size == 0) blob_size = 16;

        cudaError_t ce = cudaMalloc(&d_obj_blob, blob_size);
        if (ce != cudaSuccess) {
            res.diagnostics.push_back({GpuLinkDiag::ERROR,
                std::string("cudaMalloc d_obj_blob failed: ") + cudaGetErrorString(ce), "", "", 0, ""});
            return false;
        }

        if (!has_vram_only) {
            // Single bulk H2D upload for all host objects!
            std::vector<uint8_t> staging(blob_size, 0);
            for (size_t i = 0; i < n; i++) {
                if (loaded_objs[i].size > 0 && loaded_objs[i].h_bytes) {
                    memcpy(staging.data() + obj_offs[i], loaded_objs[i].h_bytes, loaded_objs[i].size);
                }
            }
            ce = cudaMemcpy(d_obj_blob, staging.data(), blob_size, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                res.diagnostics.push_back({GpuLinkDiag::ERROR,
                    std::string("cudaMemcpy H2D d_obj_blob failed: ") + cudaGetErrorString(ce), "", "", 0, ""});
                return false;
            }
        } else {
            // Mixed VRAM-resident & host objects: D2D zero-copy for VRAM objects, bulk H2D for host chunks!
            ce = cudaMemset(d_obj_blob, 0, blob_size);
            if (ce != cudaSuccess) return false;
            for (size_t i = 0; i < n; i++) {
                if (loaded_objs[i].size == 0) continue;
                if (loaded_objs[i].d_bytes) {
                    ce = cudaMemcpy(d_obj_blob + obj_offs[i], loaded_objs[i].d_bytes,
                                    loaded_objs[i].size, cudaMemcpyDeviceToDevice);
                } else if (loaded_objs[i].h_bytes) {
                    ce = cudaMemcpy(d_obj_blob + obj_offs[i], loaded_objs[i].h_bytes,
                                    loaded_objs[i].size, cudaMemcpyHostToDevice);
                }
                if (ce != cudaSuccess) {
                    res.diagnostics.push_back({GpuLinkDiag::ERROR,
                        std::string("cudaMemcpy object failed: ") + cudaGetErrorString(ce),
                        loaded_objs[i].name, "", 0, ""});
                    return false;
                }
            }
        }
        res.stats.ms_gpu_upload += elapsed_ms(tu);
        return true;
    };

    GpuIndexOutput      idx_out;
    GpuSymResolveOutput sym_out;
    ObjStringReader     str_reader;
    std::vector<uint8_t> sec_live;
    std::vector<uint8_t> discarded_comdat;
    std::vector<std::string> sec_names;

    auto release_all_gpu = [&]() {
        sym_out.release_device();
        idx_out.release_device();
        if (d_obj_blob) { cudaFree(d_obj_blob); d_obj_blob = nullptr; }
    };

    // Fast-path decision for small/medium userspace links (<= 128 objs, <= 16 MB total):
    // zero cudaMalloc/cudaFree/kernel-launch overhead (~0.15-1.5ms vs ~5-9ms)!
    bool force_gpu_ld = (getenv("GPUCC_FORCE_GPU_USER_LD") != nullptr);
    bool use_fast_host = false;
    std::vector<const uint8_t*> fast_host_ptrs;
    std::vector<size_t>         fast_host_sizes;

    struct PersistentHostLinkBufs {
        std::mutex mtx;
        uint8_t*   pinned_vram_buf = nullptr;
        size_t     pinned_vram_cap = 0;
        std::vector<uint8_t> out_image;
        ~PersistentHostLinkBufs() {
            if (pinned_vram_buf) { cudaFreeHost(pinned_vram_buf); pinned_vram_buf = nullptr; }
        }
        uint8_t* ensure_pinned(size_t bytes) {
            if (bytes == 0) return pinned_vram_buf;
            if (bytes > pinned_vram_cap) {
                if (pinned_vram_buf) cudaFreeHost(pinned_vram_buf);
                size_t alloc_b = bytes;
                if (pinned_vram_cap > 0 && alloc_b < pinned_vram_cap * 2) alloc_b = pinned_vram_cap * 2;
                if (alloc_b < (1ULL << 20)) alloc_b = (1ULL << 20);
                if (cudaMallocHost(&pinned_vram_buf, alloc_b) != cudaSuccess) {
                    pinned_vram_buf = nullptr;
                    pinned_vram_cap = 0;
                    return nullptr;
                }
                pinned_vram_cap = alloc_b;
            }
            return pinned_vram_buf;
        }
    };
    static PersistentHostLinkBufs s_host_bufs;
    std::unique_lock<std::mutex> host_buf_lock(s_host_bufs.mtx);
    std::vector<uint8_t> fallback_vram_slab;

    auto should_use_fast_host = [&]() -> bool {
        if (force_gpu_ld || loaded_objs.size() > 128) return false;
        size_t tot_b = 0;
        for (const auto& o : loaded_objs) tot_b += o.size;
        return tot_b <= (16ULL << 20);
    };

    auto prepare_fast_host_ptrs = [&]() -> bool {
        auto tu = Clock::now();
        size_t n = loaded_objs.size();
        fast_host_ptrs.assign(n, nullptr);
        fast_host_sizes.resize(n, 0);
        size_t vram_total = 0;
        for (size_t i = 0; i < n; i++) {
            fast_host_sizes[i] = loaded_objs[i].size;
            if (!loaded_objs[i].h_bytes && loaded_objs[i].d_bytes && loaded_objs[i].size > 0) {
                vram_total += align_up(loaded_objs[i].size, 16ULL);
            }
        }
        uint8_t* mirror_base = nullptr;
        if (vram_total > 0) {
            mirror_base = s_host_bufs.ensure_pinned(vram_total);
            if (!mirror_base) {
                fallback_vram_slab.resize(vram_total);
                mirror_base = fallback_vram_slab.data();
            }
        }
        size_t cur_off = 0;
        for (size_t i = 0; i < n; i++) {
            if (loaded_objs[i].h_bytes) {
                fast_host_ptrs[i] = loaded_objs[i].h_bytes;
            } else if (loaded_objs[i].d_bytes && loaded_objs[i].size > 0) {
                uint8_t* dst = mirror_base + cur_off;
                cur_off += align_up(loaded_objs[i].size, 16ULL);
                cudaError_t ce = cudaMemcpy(dst, loaded_objs[i].d_bytes,
                                            loaded_objs[i].size, cudaMemcpyDeviceToHost);
                if (ce != cudaSuccess) {
                    res.diagnostics.push_back({GpuLinkDiag::ERROR,
                        std::string("cudaMemcpy D2H small link obj failed: ") + cudaGetErrorString(ce),
                        loaded_objs[i].name, "", 0, ""});
                    return false;
                }
                fast_host_ptrs[i] = dst;
            }
        }
        res.stats.ms_gpu_upload += elapsed_ms(tu);
        return true;
    };

    // Helper: run Index + COMDAT filter + Symbol Resolution (Host Fast Path or 82-SM GPU Path)
    auto run_index_and_resolve = [&]() -> bool {
        std::string err;
        auto ti = Clock::now();
        if (use_fast_host) {
            if (!host_elf_index_objects(fast_host_ptrs, fast_host_sizes, idx_out, err)) {
                res.diagnostics.push_back({GpuLinkDiag::ERROR, err, "", "", 0, ""});
                return false;
            }
            str_reader.obj_host_ptrs = fast_host_ptrs;
            str_reader.obj_sizes     = fast_host_sizes;
            str_reader.vram_shstr_cache.clear();
            str_reader.vram_str_cache.clear();
        } else {
            if (!gpu_elf_index_objects(d_obj_blob, blob_size, obj_offs, obj_sizes, idx_out, err)) {
                res.diagnostics.push_back({GpuLinkDiag::ERROR, err, "", "", 0, ""});
                return false;
            }
            if (!str_reader.init(loaded_objs, d_obj_blob, idx_out.h_objs, err)) {
                res.diagnostics.push_back({GpuLinkDiag::ERROR, err, "", "", 0, ""});
                return false;
            }
        }
        res.stats.ms_gpu_index += elapsed_ms(ti);

        // Compute COMDAT deduplication and live SHF_ALLOC section mask
        sec_live.assign(idx_out.total_secs, 0);
        discarded_comdat.assign(idx_out.total_secs, 0);
        sec_names.resize(idx_out.total_secs);
        std::unordered_set<std::string> seen_comdat;

        for (uint32_t oi = 0; oi < idx_out.num_objs; oi++) {
            const auto& om = idx_out.h_objs[oi];
            const uint8_t* obuf = use_fast_host ? fast_host_ptrs[oi] : loaded_objs[oi].h_bytes;
            for (uint32_t si = 0; si < om.num_secs; si++) {
                uint32_t flat = om.sec_base + si;
                const auto& sc = idx_out.h_in_secs[flat];
                sec_names[flat] = str_reader.sec_name(idx_out.h_objs, sc);
                if (sc.sh_type == SHT_GROUP && sc.sh_size >= 4 && obuf) {
                    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(obuf);
                    const auto* sh = reinterpret_cast<const elf64::Shdr*>(obuf + eh->e_shoff);
                    uint32_t grp_sym_local = sh[si].sh_info;
                    std::string sig;
                    if (grp_sym_local < om.num_syms) {
                        const auto& gs = idx_out.h_in_syms[om.sym_base + grp_sym_local];
                        sig = str_reader.sym_name(idx_out.h_objs, oi, gs.name_off, gs.name_len);
                    }
                    if (sc.sh_offset + sc.sh_size <= loaded_objs[oi].size) {
                        const auto* words = reinterpret_cast<const uint32_t*>(obuf + sc.sh_offset);
                        uint32_t nw = (uint32_t)(sc.sh_size / 4);
                        if (nw > 0 && (words[0] & GRP_COMDAT) && !sig.empty()) {
                            if (!seen_comdat.insert(sig).second) {
                                for (uint32_t k = 1; k < nw; k++) {
                                    if (words[k] < om.num_secs) {
                                        discarded_comdat[om.sec_base + words[k]] = 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for (uint32_t flat = 0; flat < idx_out.total_secs; flat++) {
            const auto& sc = idx_out.h_in_secs[flat];
            if (discarded_comdat[flat]) continue;
            if ((sc.sh_flags & elf64::SHF_ALLOC) == 0) continue;
            if (sc.sh_type == elf64::SHT_NULL || sc.sh_type == SHT_GROUP) continue;
            // Drop .note.gnu.property so kernel does not enforce CET IBT on standard 16B PLT stubs
            if (sec_names[flat] == ".note.gnu.property") continue;
            sec_live[flat] = 1;
        }

        auto ts = Clock::now();
        if (use_fast_host) {
            host_sym_resolve_all(fast_host_ptrs, idx_out, sec_live.data(), sym_out);
        } else {
            if (!gpu_sym_resolve_all(d_obj_blob, idx_out, sec_live.data(), sym_out, err)) {
                res.diagnostics.push_back({GpuLinkDiag::ERROR, err, "", "", 0, ""});
                return false;
            }
        }
        res.stats.ms_gpu_sym_resolve += elapsed_ms(ts);
        return true;
    };

    use_fast_host = should_use_fast_host();
    if (use_fast_host) {
        if (!prepare_fast_host_ptrs()) { release_all_gpu(); return false; }
    } else {
        if (!upload_objects_to_vram()) { release_all_gpu(); return false; }
    }
    if (!run_index_and_resolve())  { release_all_gpu(); return false; }

    // If any input object came purely from GPU VRAM, check if its newly-discovered undefined
    // symbols need lazy archive members (e.g., atexit from libc_nonshared.a or user libfoo.a)!
    bool had_vram_only_input = false;
    for (const auto& o : loaded_objs) {
        if (o.d_bytes && !o.h_bytes) { had_vram_only_input = true; break; }
    }
    if (had_vram_only_input) {
        std::unordered_set<std::string> def_set;
        std::vector<std::string> undef_list;
        for (const auto& g : sym_out.h_global_syms) {
            std::string nm = str_reader.sym_name(idx_out.h_objs, g.name_obj_idx, g.name_off, g.name_len);
            if (nm.empty()) continue;
            if (g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF || g.state == SYM_COMMON) {
                def_set.insert(nm);
            } else if (g.state == SYM_UNDEF && (g.flags & GSYM_REFERENCED)) {
                undef_list.push_back(nm);
            }
        }
        std::vector<LoadedObj> extra_objs;
        if (!loader.pull_archive_members_for_undefs(undef_list, def_set, extra_objs, res.diagnostics, archive_pulled)) {
            release_all_gpu();
            return false;
        }
        if (!extra_objs.empty()) {
            // Insert newly pulled archive members BEFORE trailing post-CRT objects (crtend.o, crtn.o)!
            size_t insert_pos = loaded_objs.size();
            while (insert_pos > 0 && loaded_objs[insert_pos - 1].is_crt) insert_pos--;
            loaded_objs.insert(loaded_objs.begin() + (ptrdiff_t)insert_pos,
                               std::make_move_iterator(extra_objs.begin()),
                               std::make_move_iterator(extra_objs.end()));
            use_fast_host = should_use_fast_host();
            if (use_fast_host) {
                if (!prepare_fast_host_ptrs()) { release_all_gpu(); return false; }
            } else {
                if (!upload_objects_to_vram()) { release_all_gpu(); return false; }
            }
            if (!run_index_and_resolve())  { release_all_gpu(); return false; }
        }
    }

    res.stats.num_input_objs             = (uint32_t)loaded_objs.size();
    res.stats.num_archive_members_pulled = archive_pulled;
    res.stats.num_input_sections         = idx_out.total_secs;
    res.stats.num_global_syms            = sym_out.num_global_syms;

    // --------------------------------------------------------
    // Stage 3: Host Layout Orchestration (compact: ~20 sections + global syms)
    // --------------------------------------------------------
    auto tl = Clock::now();

    std::vector<std::string> gsym_names(sym_out.num_global_syms);
    std::unordered_map<std::string, uint32_t> name_to_gid;
    name_to_gid.reserve(sym_out.num_global_syms * 2 + 16);

    bool has_errors = false;
    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        const auto& g = sym_out.h_global_syms[gid];
        gsym_names[gid] = str_reader.sym_name(idx_out.h_objs, g.name_obj_idx, g.name_off, g.name_len);
        if (!gsym_names[gid].empty()) name_to_gid[gsym_names[gid]] = gid;

        // Report duplicate strong definitions
        if (g.dup_obj_idx != INVALID_U32) {
            std::string objA = (g.def_obj_idx < loaded_objs.size()) ? loaded_objs[g.def_obj_idx].name : "<unknown>";
            std::string objB = (g.dup_obj_idx < loaded_objs.size()) ? loaded_objs[g.dup_obj_idx].name : "<unknown>";
            res.diagnostics.push_back({
                GpuLinkDiag::ERROR,
                "multiple definition of '" + gsym_names[gid] + "'; first defined in " + objA + ", also defined in " + objB,
                objB, "", 0, gsym_names[gid]
            });
            has_errors = true;
        }
    }

    // --------------------------------------------------------
    // Relocatable Partial Linking (-r / ET_REL)
    // --------------------------------------------------------
    if (req.relocatable) {
        if (has_errors) {
            release_all_gpu();
            res.stats.ms_layout = elapsed_ms(tl);
            res.stats.ms_total  = elapsed_ms(t_total);
            return false;
        }

        auto reloc_merged_sec_name = [&](const std::string& nm, uint32_t sh_type, uint64_t sh_flags) -> std::string {
            // Preserve priority suffixes on .init_array.NNN / .fini_array.NNN / .preinit_array.NNN
            if (starts_with(nm, ".init_array.") || starts_with(nm, ".fini_array.") ||
                starts_with(nm, ".preinit_array.")) {
                return nm;
            }
            return canonical_merged_sec_name(nm, sh_type, sh_flags);
        };

        std::vector<MergedOutSec> msecs;
        std::unordered_map<std::string, uint32_t> msec_by_name;
        auto get_or_create_rmsec = [&](const std::string& nm, uint32_t sh_type, uint64_t sh_flags,
                                       uint64_t align) -> uint32_t {
            // Strip SHF_MERGE|SHF_STRINGS on merged output sections so downstream linkers treat offsets verbatim
            uint64_t clean_flags = sh_flags & ~(SHF_MERGE | SHF_STRINGS | SHF_GROUP);
            auto it = msec_by_name.find(nm);
            if (it != msec_by_name.end()) {
                MergedOutSec& ms = msecs[it->second];
                if (align > ms.align) ms.align = align;
                ms.sh_flags |= clean_flags;
                if (ms.sh_type == elf64::SHT_NOBITS && sh_type != elf64::SHT_NOBITS) ms.sh_type = sh_type;
                return it->second;
            }
            uint32_t mid = (uint32_t)msecs.size();
            MergedOutSec ms;
            ms.name     = nm;
            ms.sh_type  = sh_type;
            ms.sh_flags = clean_flags;
            ms.align    = (align > 0) ? align : 1ULL;
            ms.seg_kind = classify_seg_kind(nm, sh_type, clean_flags);
            msecs.push_back(std::move(ms));
            msec_by_name[nm] = mid;
            return mid;
        };

        for (uint32_t flat = 0; flat < idx_out.total_secs; flat++) {
            if (!sec_live[flat]) continue;
            auto& sc = idx_out.h_in_secs[flat];
            std::string cname = reloc_merged_sec_name(sec_names[flat], sc.sh_type, sc.sh_flags);
            uint32_t mid = get_or_create_rmsec(cname, sc.sh_type, sc.sh_flags, sc.sh_addralign);
            sc.merged_sec_idx = mid;
            msecs[mid].input_secs.push_back(flat);
        }

        if (!req.strip_debug && !req.strip_all) {
            for (uint32_t flat = 0; flat < idx_out.total_secs; flat++) {
                if (discarded_comdat[flat]) continue;
                auto& sc = idx_out.h_in_secs[flat];
                if ((sc.sh_flags & elf64::SHF_ALLOC) != 0) continue;
                if ((sc.sh_flags & SHF_COMPRESSED) != 0) continue;
                if (sc.sh_type != elf64::SHT_PROGBITS && sc.sh_type != SHT_X86_64_UNWIND) continue;
                if (!starts_with(sec_names[flat], ".debug_")) continue;
                uint64_t al = (sec_names[flat] == ".debug_frame") ? ((sc.sh_addralign > 0) ? sc.sh_addralign : 1ULL) : 1ULL;
                uint32_t mid = get_or_create_rmsec(sec_names[flat], elf64::SHT_PROGBITS, 0ULL, al);
                sc.merged_sec_idx = mid;
                msecs[mid].input_secs.push_back(flat);
            }
        }

        uint64_t cur_off = sizeof(elf64::Ehdr);
        for (uint32_t mid = 0; mid < msecs.size(); mid++) {
            auto& ms = msecs[mid];
            uint64_t sec_cur = 0;
            const bool tight_dwarf = (ms.seg_kind == SEG_NON_ALLOC && ms.name != ".debug_frame");
            for (uint32_t flat : ms.input_secs) {
                auto& sc = idx_out.h_in_secs[flat];
                uint64_t al = tight_dwarf ? 1ULL : ((sc.sh_addralign > 0) ? sc.sh_addralign : 1ULL);
                sec_cur = align_up(sec_cur, al);
                sc.out_sec_offset = sec_cur;
                sec_cur += sc.sh_size;
                if (al > ms.align) ms.align = al;
            }
            ms.size  = sec_cur;
            ms.vaddr = 0ULL;
            if (ms.sh_type == elf64::SHT_NOBITS) {
                ms.file_off = cur_off;
            } else {
                cur_off = align_up(cur_off, ms.align);
                ms.file_off = cur_off;
                cur_off += ms.size;
            }
        }

        for (uint32_t flat = 0; flat < idx_out.total_secs; flat++) {
            auto& sc = idx_out.h_in_secs[flat];
            if (sc.merged_sec_idx == INVALID_U32) continue;
            const auto& ms = msecs[sc.merged_sec_idx];
            sc.out_vaddr = 0ULL;
            if (sc.sh_type == elf64::SHT_NOBITS || ms.sh_type == elf64::SHT_NOBITS) {
                sc.out_file_off = INVALID_U64;
            } else {
                sc.out_file_off = ms.file_off + sc.out_sec_offset;
            }
        }

        res.stats.num_merged_sections = (uint32_t)msecs.size();
        res.stats.ms_layout = elapsed_ms(tl);

        // Scatter all PROGBITS section bytes using Host Fast Path or 82-SM GPU kernel (skip_relocs=1)!
        auto tp = Clock::now();
        GpuPatchParams patch_params{};
        patch_params.out_image_size = cur_off;
        patch_params.skip_relocs    = 1u;

        std::vector<uint8_t>& out_image = s_host_bufs.out_image;
        out_image.clear();
        GpuPatchStats patch_stats;
        std::string patch_err;
        bool scatter_ok = false;
        if (use_fast_host) {
            scatter_ok = host_scatter_and_patch(
                fast_host_ptrs, idx_out, sym_out.h_global_syms,
                patch_params, 0, 0, out_image, patch_stats);
        } else {
            scatter_ok = gpu_scatter_and_patch(
                d_obj_blob, idx_out, sym_out,
                idx_out.h_in_secs, idx_out.h_in_syms, sym_out.h_global_syms,
                patch_params, 0, 0, out_image, patch_stats, patch_err);
        }
        release_all_gpu();
        res.stats.ms_gpu_scatter_reloc = elapsed_ms(tp);
        if (!scatter_ok) {
            res.diagnostics.push_back({GpuLinkDiag::ERROR, patch_err, "", "", 0, ""});
            res.stats.ms_total = elapsed_ms(t_total);
            return false;
        }

        auto tw = Clock::now();

        // Determine which local symbols are referenced by any kept relocation
        std::vector<uint8_t> local_sym_ref(idx_out.total_syms, 0);
        for (uint32_t r = 0; r < idx_out.total_relocs; r++) {
            const auto& w = idx_out.h_relocs[r];
            if (w.r_type == R_X86_64_NONE || w.target_in_sec_idx == INVALID_U32 || w.in_sym_idx == INVALID_U32) continue;
            if (idx_out.h_in_secs[w.target_in_sec_idx].merged_sec_idx == INVALID_U32) continue;
            if (idx_out.h_in_syms[w.in_sym_idx].global_sym_idx < 0) local_sym_ref[w.in_sym_idx] = 1;
        }

        // Build merged .symtab + .strtab + symbol remapping tables
        std::vector<elf64::Sym> out_symtab;
        std::string out_strtab;
        out_strtab.push_back('\0');
        auto add_str = [&](const std::string& s) -> uint32_t {
            uint32_t off = (uint32_t)out_strtab.size();
            out_strtab.append(s);
            out_strtab.push_back('\0');
            return off;
        };

        out_symtab.reserve(1 + msecs.size() + idx_out.total_syms);
        out_symtab.push_back(elf64::Sym{}); // STN_UNDEF = 0

        // 1 .. M: one STT_SECTION symbol per merged section
        std::vector<uint32_t> sec_sym_idx(msecs.size(), 0);
        for (uint32_t mid = 0; mid < msecs.size(); mid++) {
            elf64::Sym ss{};
            ss.st_name  = 0;
            ss.st_info  = (uint8_t)((elf64::STB_LOCAL << 4) | elf64::STT_SECTION);
            ss.st_other = STV_DEFAULT;
            ss.st_shndx = (uint16_t)(mid + 1);
            ss.st_value = 0;
            ss.st_size  = 0;
            sec_sym_idx[mid] = (uint32_t)out_symtab.size();
            out_symtab.push_back(ss);
        }

        std::vector<uint32_t> in_sym_to_out_sym(idx_out.total_syms, 0);
        std::vector<int64_t>  in_sym_addend_delta(idx_out.total_syms, 0);

        for (uint32_t i = 0; i < idx_out.total_syms; i++) {
            const auto& s = idx_out.h_in_syms[i];
            if (s.st_bind != elf64::STB_LOCAL || s.sym_idx == 0) continue;

            if (s.st_type == elf64::STT_SECTION) {
                const auto& om = idx_out.h_objs[s.obj_idx];
                if (s.st_shndx_full < om.num_secs) {
                    const auto& dsec = idx_out.h_in_secs[om.sec_base + s.st_shndx_full];
                    if (dsec.merged_sec_idx != INVALID_U32) {
                        in_sym_to_out_sym[i]   = sec_sym_idx[dsec.merged_sec_idx];
                        in_sym_addend_delta[i] = (int64_t)dsec.out_sec_offset;
                    }
                }
                continue;
            }

            std::string nm = str_reader.sym_name(idx_out.h_objs, s.obj_idx, s.name_off, s.name_len);
            if (s.st_type == STT_FILE) {
                if (nm.empty()) continue;
                elf64::Sym es{};
                es.st_name  = add_str(nm);
                es.st_info  = (uint8_t)((elf64::STB_LOCAL << 4) | STT_FILE);
                es.st_other = STV_DEFAULT;
                es.st_shndx = SHN_ABS;
                in_sym_to_out_sym[i] = (uint32_t)out_symtab.size();
                out_symtab.push_back(es);
                continue;
            }

            if (!local_sym_ref[i] && nm.size() >= 2 && nm[0] == '.' && nm[1] == 'L') continue;
            if (!local_sym_ref[i] && nm.empty()) continue;

            uint16_t shndx = elf64::SHN_UNDEF;
            uint64_t val   = 0;
            if (s.st_shndx_full == SHN_ABS) {
                shndx = SHN_ABS;
                val   = s.st_value;
            } else if (s.st_shndx_full == elf64::SHN_UNDEF) {
                if (!local_sym_ref[i]) continue;
                shndx = elf64::SHN_UNDEF;
                val   = 0;
            } else {
                const auto& om = idx_out.h_objs[s.obj_idx];
                if (s.st_shndx_full >= om.num_secs) continue;
                const auto& dsec = idx_out.h_in_secs[om.sec_base + s.st_shndx_full];
                if (dsec.merged_sec_idx == INVALID_U32) continue;
                shndx = (uint16_t)(dsec.merged_sec_idx + 1);
                val   = dsec.out_sec_offset + s.st_value;
            }

            elf64::Sym es{};
            es.st_name  = nm.empty() ? 0u : add_str(nm);
            es.st_info  = (uint8_t)((elf64::STB_LOCAL << 4) | (s.st_type & 0xFu));
            es.st_other = s.st_other;
            es.st_shndx = shndx;
            es.st_value = val;
            es.st_size  = s.st_size;
            in_sym_to_out_sym[i] = (uint32_t)out_symtab.size();
            out_symtab.push_back(es);
        }

        uint32_t symtab_first_global = (uint32_t)out_symtab.size();
        std::vector<uint32_t> gid_to_out_sym(sym_out.num_global_syms, 0);

        for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
            const auto& g = sym_out.h_global_syms[gid];
            const std::string& nm = gsym_names[gid];
            if (nm.empty()) continue;

            uint8_t bind = (g.st_bind == elf64::STB_WEAK) ? elf64::STB_WEAK : elf64::STB_GLOBAL;
            elf64::Sym es{};
            es.st_name  = add_str(nm);
            es.st_other = g.st_other & 3u;
            if (g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF) {
                if (g.is_abs) {
                    es.st_shndx = SHN_ABS;
                    es.st_value = g.st_value;
                } else if (g.def_in_sec_idx < idx_out.total_secs) {
                    const auto& dsec = idx_out.h_in_secs[g.def_in_sec_idx];
                    if (dsec.merged_sec_idx == INVALID_U32) {
                        es.st_shndx = elf64::SHN_UNDEF;
                        es.st_value = 0;
                    } else {
                        es.st_shndx = (uint16_t)(dsec.merged_sec_idx + 1);
                        es.st_value = dsec.out_sec_offset + g.st_value;
                    }
                }
                es.st_size = g.st_size;
                es.st_info = (uint8_t)((bind << 4) | (g.st_type & 0xFu));
            } else if (g.state == SYM_COMMON) {
                es.st_shndx = SHN_COMMON;
                es.st_value = (g.st_value > 0) ? g.st_value : 1ULL;
                es.st_size  = g.st_size;
                es.st_info  = (uint8_t)((bind << 4) | elf64::STT_OBJECT);
            } else {
                // SYM_UNDEF / SYM_WEAK_UNDEF: allowed in ET_REL!
                es.st_shndx = elf64::SHN_UNDEF;
                es.st_value = 0;
                es.st_size  = 0;
                es.st_info  = (uint8_t)((bind << 4) | (g.st_type & 0xFu));
            }
            gid_to_out_sym[gid] = (uint32_t)out_symtab.size();
            out_symtab.push_back(es);
        }

        for (uint32_t i = 0; i < idx_out.total_syms; i++) {
            const auto& s = idx_out.h_in_syms[i];
            if (s.global_sym_idx >= 0) {
                in_sym_to_out_sym[i] = gid_to_out_sym[(uint32_t)s.global_sym_idx];
            }
        }

        // Build per-merged-section SHT_RELA lists (rebasing r_offset, r_sym, and STT_SECTION r_addend!)
        std::vector<std::vector<elf64::Rela>> out_relas(msecs.size());
        uint32_t total_out_relas = 0;
        for (uint32_t r = 0; r < idx_out.total_relocs; r++) {
            const auto& w = idx_out.h_relocs[r];
            if (w.r_type == R_X86_64_NONE || w.target_in_sec_idx == INVALID_U32 || w.in_sym_idx == INVALID_U32) continue;
            const auto& tsec = idx_out.h_in_secs[w.target_in_sec_idx];
            if (tsec.merged_sec_idx == INVALID_U32) continue;
            uint32_t out_sym = in_sym_to_out_sym[w.in_sym_idx];
            int64_t  new_add = w.r_addend + in_sym_addend_delta[w.in_sym_idx];
            elf64::Rela re{};
            re.r_offset = tsec.out_sec_offset + w.r_offset;
            re.r_info   = ((uint64_t)out_sym << 32) | (uint64_t)w.r_type;
            re.r_addend = new_add;
            out_relas[tsec.merged_sec_idx].push_back(re);
            total_out_relas++;
        }

        // Append .symtab, .strtab, .rela<sec>, .shstrtab, and section headers
        uint64_t symtab_file_off = align_up(out_image.size(), 8ULL);
        out_image.resize((size_t)symtab_file_off, 0);
        const uint8_t* sym_bytes = reinterpret_cast<const uint8_t*>(out_symtab.data());
        out_image.insert(out_image.end(), sym_bytes, sym_bytes + out_symtab.size() * sizeof(elf64::Sym));

        uint64_t strtab_file_off = out_image.size();
        out_image.insert(out_image.end(), out_strtab.begin(), out_strtab.end());

        std::vector<std::pair<uint32_t, uint64_t>> rela_sec_offs; // (target_mid, file_off)
        for (uint32_t mid = 0; mid < msecs.size(); mid++) {
            if (out_relas[mid].empty()) continue;
            uint64_t roff = align_up(out_image.size(), 8ULL);
            out_image.resize((size_t)roff, 0);
            const uint8_t* rbytes = reinterpret_cast<const uint8_t*>(out_relas[mid].data());
            out_image.insert(out_image.end(), rbytes, rbytes + out_relas[mid].size() * sizeof(elf64::Rela));
            rela_sec_offs.push_back({mid, roff});
        }

        std::string shstrtab;
        shstrtab.push_back('\0');
        auto add_shstr = [&](const std::string& s) -> uint32_t {
            uint32_t off = (uint32_t)shstrtab.size();
            shstrtab.append(s);
            shstrtab.push_back('\0');
            return off;
        };

        uint32_t symtab_shndx = (uint32_t)(1 + msecs.size());
        uint32_t strtab_shndx = symtab_shndx + 1;
        uint32_t first_rela_shndx = strtab_shndx + 1;
        uint32_t shstr_shndx = first_rela_shndx + (uint32_t)rela_sec_offs.size();

        std::vector<elf64::Shdr> shdrs(shstr_shndx + 1);
        memset(shdrs.data(), 0, shdrs.size() * sizeof(elf64::Shdr));

        for (uint32_t mid = 0; mid < msecs.size(); mid++) {
            const auto& ms = msecs[mid];
            auto& sh = shdrs[mid + 1];
            sh.sh_name      = add_shstr(ms.name);
            sh.sh_type      = ms.sh_type;
            sh.sh_flags     = ms.sh_flags;
            sh.sh_addr      = 0ULL;
            sh.sh_offset    = ms.file_off;
            sh.sh_size      = ms.size;
            sh.sh_addralign = ms.align;
            sh.sh_entsize   = ms.sh_entsize;
        }

        shdrs[symtab_shndx].sh_name      = add_shstr(".symtab");
        shdrs[symtab_shndx].sh_type      = elf64::SHT_SYMTAB;
        shdrs[symtab_shndx].sh_offset    = symtab_file_off;
        shdrs[symtab_shndx].sh_size      = out_symtab.size() * sizeof(elf64::Sym);
        shdrs[symtab_shndx].sh_link      = strtab_shndx;
        shdrs[symtab_shndx].sh_info      = symtab_first_global;
        shdrs[symtab_shndx].sh_addralign = 8;
        shdrs[symtab_shndx].sh_entsize   = sizeof(elf64::Sym);

        shdrs[strtab_shndx].sh_name      = add_shstr(".strtab");
        shdrs[strtab_shndx].sh_type      = elf64::SHT_STRTAB;
        shdrs[strtab_shndx].sh_offset    = strtab_file_off;
        shdrs[strtab_shndx].sh_size      = out_strtab.size();
        shdrs[strtab_shndx].sh_addralign = 1;

        for (size_t k = 0; k < rela_sec_offs.size(); k++) {
            uint32_t tmid = rela_sec_offs[k].first;
            auto& sh = shdrs[first_rela_shndx + k];
            sh.sh_name      = add_shstr(".rela" + msecs[tmid].name);
            sh.sh_type      = elf64::SHT_RELA;
            sh.sh_flags     = elf64::SHF_INFO_LINK;
            sh.sh_offset    = rela_sec_offs[k].second;
            sh.sh_size      = out_relas[tmid].size() * sizeof(elf64::Rela);
            sh.sh_link      = symtab_shndx;
            sh.sh_info      = tmid + 1;
            sh.sh_addralign = 8;
            sh.sh_entsize   = sizeof(elf64::Rela);
        }

        shdrs[shstr_shndx].sh_name      = add_shstr(".shstrtab");
        shdrs[shstr_shndx].sh_type      = elf64::SHT_STRTAB;
        shdrs[shstr_shndx].sh_addralign = 1;
        uint64_t shstr_off = out_image.size();
        out_image.insert(out_image.end(), shstrtab.begin(), shstrtab.end());
        shdrs[shstr_shndx].sh_offset = shstr_off;
        shdrs[shstr_shndx].sh_size   = shstrtab.size();

        uint64_t shoff = align_up(out_image.size(), 8ULL);
        out_image.resize((size_t)shoff, 0);
        const uint8_t* sh_bytes = reinterpret_cast<const uint8_t*>(shdrs.data());
        out_image.insert(out_image.end(), sh_bytes, sh_bytes + shdrs.size() * sizeof(elf64::Shdr));

        elf64::Ehdr eh{};
        eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
        eh.e_ident[4] = 2; // ELFCLASS64
        eh.e_ident[5] = 1; // ELFDATA2LSB
        eh.e_ident[6] = 1; // EV_CURRENT
        eh.e_type      = ET_REL;
        eh.e_machine   = elf64::EM_X86_64;
        eh.e_version   = 1;
        eh.e_entry     = 0;
        eh.e_phoff     = 0;
        eh.e_shoff     = shoff;
        eh.e_ehsize    = sizeof(elf64::Ehdr);
        eh.e_phentsize = 0;
        eh.e_phnum     = 0;
        eh.e_shentsize = sizeof(elf64::Shdr);
        eh.e_shnum     = (uint16_t)shdrs.size();
        eh.e_shstrndx  = (uint16_t)shstr_shndx;
        memcpy(out_image.data(), &eh, sizeof(eh));

        std::string werr;
        if (!write_file_with_mode(req.output_path, out_image.data(), out_image.size(), 0644, werr)) {
            res.diagnostics.push_back({GpuLinkDiag::ERROR, werr, req.output_path, "", 0, ""});
            res.stats.ms_write_file = elapsed_ms(tw);
            res.stats.ms_total      = elapsed_ms(t_total);
            return false;
        }

        res.entry_vaddr              = 0;
        res.stats.num_relocs_patched = total_out_relas;
        res.stats.output_bytes       = out_image.size();
        res.stats.ms_write_file      = elapsed_ms(tw);
        res.stats.ms_total           = elapsed_ms(t_total);
        res.ok                       = true;
        if (getenv("GPUCC_TRACE")) {
            const auto& s = res.stats;
            fprintf(stderr, "[TRACE-ULD-R] mode=%s objs=%u secs=%u relas=%u | load=%.2f up=%.2f idx=%.2f sym=%.2f lay=%.2f sc=%.2f wr=%.2f | tot=%.2fms\n",
                    use_fast_host ? "host_fast" : "gpu_82sm",
                    s.num_input_objs, s.num_merged_sections, total_out_relas,
                    s.ms_load_inputs, s.ms_gpu_upload, s.ms_gpu_index, s.ms_gpu_sym_resolve,
                    s.ms_layout, s.ms_gpu_scatter_reloc, s.ms_write_file, s.ms_total);
            fflush(stderr);
        }
        return true;
    }

    // Build merged sections from live input sections
    std::vector<MergedOutSec> msecs;
    std::unordered_map<std::string, uint32_t> msec_by_name;

    auto get_or_create_msec = [&](const std::string& nm, uint32_t sh_type, uint64_t sh_flags,
                                  uint64_t align, bool is_synth = false) -> uint32_t {
        auto it = msec_by_name.find(nm);
        if (it != msec_by_name.end()) {
            MergedOutSec& ms = msecs[it->second];
            if (align > ms.align) ms.align = align;
            ms.sh_flags |= sh_flags;
            if (ms.sh_type == elf64::SHT_NOBITS && sh_type != elf64::SHT_NOBITS) ms.sh_type = sh_type;
            return it->second;
        }
        uint32_t mid = (uint32_t)msecs.size();
        MergedOutSec ms;
        ms.name     = nm;
        ms.sh_type  = sh_type;
        ms.sh_flags = sh_flags;
        ms.align    = (align > 0) ? align : 1;
        ms.seg_kind = classify_seg_kind(nm, sh_type, sh_flags);
        ms.is_synth = is_synth;
        msecs.push_back(std::move(ms));
        msec_by_name[nm] = mid;
        return mid;
    };

    for (uint32_t flat = 0; flat < idx_out.total_secs; flat++) {
        if (!sec_live[flat]) continue;
        auto& sc = idx_out.h_in_secs[flat];
        std::string cname = canonical_merged_sec_name(sec_names[flat], sc.sh_type, sc.sh_flags);
        uint32_t mid = get_or_create_msec(cname, sc.sh_type, sc.sh_flags, sc.sh_addralign);
        sc.merged_sec_idx = mid;
        msecs[mid].input_secs.push_back(flat);
    }

    // Collect non-SHF_ALLOC .debug_* sections (concatenated outside PT_LOAD with vaddr = 0)
    if (!req.strip_debug && !req.strip_all) {
        for (uint32_t flat = 0; flat < idx_out.total_secs; flat++) {
            if (discarded_comdat[flat]) continue;
            auto& sc = idx_out.h_in_secs[flat];
            if ((sc.sh_flags & elf64::SHF_ALLOC) != 0) continue;
            if ((sc.sh_flags & SHF_COMPRESSED) != 0) continue;
            if (sc.sh_type != elf64::SHT_PROGBITS && sc.sh_type != SHT_X86_64_UNWIND) continue;
            if (!starts_with(sec_names[flat], ".debug_")) continue;
            uint64_t al = (sec_names[flat] == ".debug_frame") ? ((sc.sh_addralign > 0) ? sc.sh_addralign : 1ULL) : 1ULL;
            uint32_t mid = get_or_create_msec(sec_names[flat], elf64::SHT_PROGBITS, 0ULL, al);
            sc.merged_sec_idx = mid;
            msecs[mid].input_secs.push_back(flat);
        }
    }

    // Sort .init_array / .fini_array / .preinit_array inputs by GNU priority if suffixed
    for (auto& ms : msecs) {
        if (ms.name == ".init_array" || ms.name == ".fini_array" || ms.name == ".preinit_array") {
            const char* base = ms.name.c_str();
            std::stable_sort(ms.input_secs.begin(), ms.input_secs.end(), [&](uint32_t a, uint32_t b) {
                return parse_array_priority(sec_names[a], base) < parse_array_priority(sec_names[b], base);
            });
        }
    }

    // Compute input section offsets inside each merged section
    for (auto& ms : msecs) {
        uint64_t cur = 0;
        const bool tight_dwarf = (ms.seg_kind == SEG_NON_ALLOC && ms.name != ".debug_frame");
        for (uint32_t flat : ms.input_secs) {
            auto& sc = idx_out.h_in_secs[flat];
            uint64_t al = tight_dwarf ? 1ULL : ((sc.sh_addralign > 0) ? sc.sh_addralign : 1ULL);
            cur = align_up(cur, al);
            sc.out_sec_offset = cur;
            cur += sc.sh_size;
            if (al > ms.align) ms.align = al;
        }
        ms.size = cur;
    }

    // Allocate SHN_COMMON symbols into .bss (respecting st_value alignment!)
    std::vector<std::pair<uint32_t, uint64_t>> common_bss_offs; // (gid, offset in .bss)
    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        auto& g = sym_out.h_global_syms[gid];
        if (g.state != SYM_COMMON) continue;
        uint32_t bss_mid = get_or_create_msec(".bss", elf64::SHT_NOBITS,
                                              elf64::SHF_ALLOC | elf64::SHF_WRITE, 1);
        auto& bss = msecs[bss_mid];
        uint64_t al = (g.st_value > 0) ? g.st_value : 1ULL;
        if (al > bss.align) bss.align = al;
        uint64_t off = align_up(bss.size, al);
        common_bss_offs.push_back({gid, off});
        bss.size = off + g.st_size;
    }

    // Helper: check if symbol name is linker-synthesized
    auto is_known_synthetic_name = [&](const std::string& nm) -> bool {
        if (nm == "__bss_start" || nm == "_edata" || nm == "_end" || nm == "end" ||
            nm == "__ehdr_start" || nm == "_DYNAMIC" || nm == "_GLOBAL_OFFSET_TABLE_" ||
            nm == "_init" || nm == "_fini" ||
            nm == "__init_array_start" || nm == "__init_array_end" ||
            nm == "__fini_array_start" || nm == "__fini_array_end" ||
            nm == "__preinit_array_start" || nm == "__preinit_array_end" ||
            nm == "__rela_iplt_start" || nm == "__rela_iplt_end" ||
            nm == "__dso_handle" || nm == "__data_start" || nm == "data_start" ||
            nm == "__TMC_END__") {
            return true;
        }
        if (starts_with(nm, "__start_")) {
            std::string sec = nm.substr(8);
            if (is_valid_c_ident(sec) && msec_by_name.count(sec)) return true;
        }
        if (starts_with(nm, "__stop_")) {
            std::string sec = nm.substr(7);
            if (is_valid_c_ident(sec) && msec_by_name.count(sec)) return true;
        }
        return false;
    };

    // Resolve undefined symbols against synthetic linker symbols and loaded .so DSOs
    const bool is_et_dyn = req.is_shared || req.is_pie;
    bool is_dynamic = req.is_shared || (!req.is_static && !dsos.empty()) || (req.is_pie && !req.is_static);
    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        auto& g = sym_out.h_global_syms[gid];
        const std::string& nm = gsym_names[gid];
        if (g.state != SYM_UNDEF && g.state != SYM_WEAK_UNDEF) continue;

        if (is_known_synthetic_name(nm)) {
            g.state = SYM_SYNTHETIC;
            continue;
        }

        bool is_entry = (!req.is_shared || req.entry_explicit) && (nm == req.entry_symbol);
        if (!((g.flags & GSYM_REFERENCED) || is_entry)) continue;

        if (is_dynamic) {
            for (uint32_t di = 0; di < dsos.size(); di++) {
                const auto& ddata = *dsos[di].data;
                auto it = ddata.exports.find(nm);
                if (it == ddata.exports.end()) continue;
                const auto& exp = it->second;
                g.state   = SYM_DYNAMIC;
                g.dso_idx = di;
                g.st_type = exp.st_type;
                g.st_size = exp.st_size;
                dsos[di].is_needed = true;

                if (exp.st_type == elf64::STT_TLS) {
                    g.flags |= GSYM_IS_TLS | GSYM_NEEDS_GOTTPOFF;
                } else if (exp.st_type == elf64::STT_OBJECT || exp.st_type == STT_COMMON ||
                           (exp.st_type == elf64::STT_NOTYPE && exp.st_size > 0 && !(g.flags & GSYM_NEEDS_PLT))) {
                    if (!req.is_shared && (g.flags & GSYM_ADDR_TAKEN)) {
                        g.flags |= GSYM_NEEDS_COPY;
                    }
                } else {
                    // Dynamic function (STT_FUNC / STT_GNU_IFUNC / STT_NOTYPE)
                    if ((g.flags & GSYM_NEEDS_PLT) || (g.flags & GSYM_ADDR_TAKEN)) {
                        g.flags |= GSYM_NEEDS_PLT;
                    }
                }
                break;
            }
        }

        // In -shared (unless --no-undefined / -z defs), remaining referenced undefined symbols
        // become dynamic SHN_UNDEF imports resolved at runtime (e.g. dlopen + -rdynamic host!)
        if (req.is_shared && !req.no_undefined && g.state == SYM_UNDEF && (g.flags & GSYM_REFERENCED)) {
            g.state   = SYM_DYNAMIC;
            g.dso_idx = INVALID_U32;
            if (!(g.flags & GSYM_NEEDS_PLT) && !(g.flags & GSYM_NEEDS_GOT) &&
                (g.flags & GSYM_ADDR_TAKEN) && g.st_type != elf64::STT_OBJECT) {
                g.flags |= GSYM_NEEDS_PLT;
            }
        }
    }

    // Mark preemptible defined symbols for -shared (respecting STV_* visibility & -Bsymbolic*)
    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        auto& g = sym_out.h_global_syms[gid];
        if (g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF || g.state == SYM_COMMON) {
            uint8_t vis = g.st_other & 3u;
            bool preempt = req.is_shared &&
                           vis == STV_DEFAULT &&
                           !req.bsymbolic &&
                           !(req.bsymbolic_functions && g.st_type == elf64::STT_FUNC);
            g.is_preemptible = preempt ? 1u : 0u;
        }
    }

    // Emit structured diagnostics for any remaining strong undefined referenced symbols
    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        const auto& g = sym_out.h_global_syms[gid];
        if (g.state != SYM_UNDEF) continue;
        if ((g.flags & GSYM_REFERENCED) == 0) continue;

        std::string obj_nm = "<unknown>";
        std::string sec_nm = "<unknown>";
        uint64_t    off    = 0;
        if (g.first_ref_reloc_idx < idx_out.total_relocs) {
            const auto& rw = idx_out.h_relocs[g.first_ref_reloc_idx];
            if (rw.obj_idx < loaded_objs.size()) obj_nm = loaded_objs[rw.obj_idx].name;
            if (rw.target_in_sec_idx < idx_out.total_secs) sec_nm = sec_names[rw.target_in_sec_idx];
            off = rw.r_offset;
        }
        res.diagnostics.push_back({
            GpuLinkDiag::ERROR,
            "undefined reference to '" + gsym_names[gid] + "' (referenced by " +
                obj_nm + ":" + sec_nm + "+" + format_hex(off) + ")",
            obj_nm, sec_nm, off, gsym_names[gid]
        });
        has_errors = true;
    }

    // Check entry symbol (not required for -shared unless -e was explicitly specified)
    uint32_t entry_gid = INVALID_U32;
    if (!req.is_shared || req.entry_explicit) {
        auto it = name_to_gid.find(req.entry_symbol);
        if (it == name_to_gid.end() ||
            sym_out.h_global_syms[it->second].state == SYM_UNDEF ||
            sym_out.h_global_syms[it->second].state == SYM_WEAK_UNDEF) {
            res.diagnostics.push_back({
                GpuLinkDiag::ERROR,
                "cannot find entry symbol '" + req.entry_symbol + "'",
                "", "", 0, req.entry_symbol
            });
            has_errors = true;
        } else {
            entry_gid = it->second;
        }
    }

    if (has_errors) {
        release_all_gpu();
        res.stats.ms_layout = elapsed_ms(tl);
        res.stats.ms_total  = elapsed_ms(t_total);
        return false;
    }

    // --------------------------------------------------------
    // Plan Dynamic Tables, PLT, GOT, Copy Relocs, ET_DYN Relocs, and Static IFUNCs
    // --------------------------------------------------------
    std::vector<std::string> needed_sonames;
    if (is_dynamic) {
        std::unordered_set<std::string> seen_so;
        for (const auto& dso : dsos) {
            if (dso.is_needed && dso.data && seen_so.insert(dso.data->soname).second) {
                needed_sonames.push_back(dso.data->soname);
            }
        }
        if (needed_sonames.empty() && !req.is_shared && !req.is_pie) {
            // Even with no external refs, check if any DSO was explicitly required
            is_dynamic = false;
        }
    }
    const bool has_interp = is_dynamic && !interp_path.empty();
    res.stats.num_shared_libs_needed = (uint32_t)needed_sonames.size();

    std::vector<DynSymPlan>    dynsyms;
    std::unordered_map<std::string, uint32_t> dynsym_by_name;
    std::vector<PltEntryPlan>  plt_plans;
    std::vector<GotSlotPlan>   got_plans;
    std::vector<CopyRelocPlan> copy_plans;
    std::vector<IfuncPlan>     ifunc_plans;
    std::vector<EtDynRelaPlan> et_dyn_relas;
    bool has_textrel = false;

    if (is_dynamic) {
        dynsyms.push_back(DynSymPlan{}); // index 0 = STN_UNDEF
    }

    auto add_dynsym = [&](const std::string& nm, uint32_t gid, uint8_t bind, uint8_t type,
                          uint8_t other, uint64_t size, bool is_copy_def, bool is_canon_plt,
                          bool is_exported_def = false, uint32_t shndx_mid = INVALID_U32,
                          bool is_abs = false, bool is_tls = false) -> uint32_t {
        auto it = dynsym_by_name.find(nm);
        if (it != dynsym_by_name.end()) {
            auto& d = dynsyms[it->second];
            if (is_copy_def) d.is_copy_def = true;
            if (is_canon_plt && !d.is_exported_def) d.is_canon_plt = true;
            if (is_exported_def) {
                d.is_exported_def = true;
                d.is_canon_plt    = false;
                d.shndx_mid       = shndx_mid;
                d.is_abs          = is_abs;
                d.is_tls          = is_tls;
                d.other           = other;
                d.size            = size;
                d.bind            = bind;
                d.type            = type;
            }
            return it->second;
        }
        uint32_t idx = (uint32_t)dynsyms.size();
        DynSymPlan ds;
        ds.name            = nm;
        ds.gid             = gid;
        ds.shndx_mid       = shndx_mid;
        ds.bind            = bind;
        ds.type            = type;
        ds.other           = other;
        ds.size            = size;
        ds.is_copy_def     = is_copy_def;
        ds.is_exported_def = is_exported_def;
        ds.is_abs          = is_abs;
        ds.is_tls          = is_tls;
        ds.is_canon_plt    = is_canon_plt && !is_exported_def;
        dynsyms.push_back(std::move(ds));
        dynsym_by_name[nm] = idx;
        return idx;
    };

    // Export defined symbols into .dynsym for:
    //  - -shared (all STV_DEFAULT / STV_PROTECTED defined symbols)
    //  - -rdynamic / --export-dynamic (all STV_DEFAULT / STV_PROTECTED defined symbols)
    //  - Dynamic executables whose defined symbols interpose or satisfy linked DSO symbols!
    if (is_dynamic) {
        std::unordered_set<std::string> dso_known_syms;
        if (!req.is_shared && !req.export_dynamic) {
            for (const auto& dso : dsos) {
                if (!dso.data) continue;
                for (const auto& kv : dso.data->exports) dso_known_syms.insert(kv.first);
                for (const auto& u : dso.data->undefs) dso_known_syms.insert(u);
            }
        }
        for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
            auto& g = sym_out.h_global_syms[gid];
            if (g.state != SYM_STRONG_DEF && g.state != SYM_WEAK_DEF && g.state != SYM_COMMON) continue;
            uint8_t vis = g.st_other & 3u;
            if (vis == STV_HIDDEN || vis == STV_INTERNAL) continue;
            const std::string& nm = gsym_names[gid];
            if (nm.empty()) continue;

            bool should_export = req.is_shared || req.export_dynamic || (dso_known_syms.count(nm) > 0);
            if (!should_export) continue;

            uint32_t smid = INVALID_U32;
            bool is_abs = false;
            bool is_tls = (g.flags & GSYM_IS_TLS) != 0;
            if (g.state == SYM_COMMON) {
                auto bit = msec_by_name.find(".bss");
                if (bit == msec_by_name.end()) continue;
                smid = bit->second;
            } else if (g.is_abs) {
                is_abs = true;
            } else if (g.def_in_sec_idx < idx_out.total_secs) {
                const auto& dsec = idx_out.h_in_secs[g.def_in_sec_idx];
                if (dsec.merged_sec_idx == INVALID_U32) continue;
                smid = dsec.merged_sec_idx;
                if (dsec.sh_flags & elf64::SHF_TLS) is_tls = true;
            } else {
                continue;
            }

            uint8_t bind = (g.st_bind == elf64::STB_WEAK) ? elf64::STB_WEAK : elf64::STB_GLOBAL;
            uint8_t type = (g.state == SYM_COMMON) ? elf64::STT_OBJECT : g.st_type;
            uint32_t dsi = add_dynsym(nm, gid, bind, type, vis, g.st_size,
                                      false, false, true, smid, is_abs, is_tls);
            g.dynsym_idx = dsi;
        }
    }

    // Track copy-reloc shared slots by (dso_idx, st_shndx, st_value) so aliases like environ/__environ share 1 slot!
    struct CopySlotKey {
        uint32_t dso_idx;
        uint16_t shndx;
        uint64_t st_value;
        bool operator==(const CopySlotKey& o) const {
            return dso_idx == o.dso_idx && shndx == o.shndx && st_value == o.st_value;
        }
    };
    struct CopySlotKeyHash {
        size_t operator()(const CopySlotKey& k) const {
            return std::hash<uint64_t>{}(((uint64_t)k.dso_idx << 48) ^ ((uint64_t)k.shndx << 32) ^ k.st_value);
        }
    };
    std::unordered_map<CopySlotKey, uint64_t, CopySlotKeyHash> copy_slot_off_map;
    uint64_t dynbss_size = 0;
    uint64_t dynbss_align = 16;

    // Assign dynamic symbols, PLT, GOT, COPY, GOTTPOFF, and static IFUNC slots
    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        auto& g = sym_out.h_global_syms[gid];
        const std::string& nm = gsym_names[gid];
        if ((g.flags & GSYM_REFERENCED) == 0 && gid != entry_gid) continue;

        if (g.state == SYM_DYNAMIC) {
            bool is_copy = !req.is_shared && (g.flags & GSYM_NEEDS_COPY) != 0 && g.dso_idx != INVALID_U32;
            bool is_plt  = (g.flags & GSYM_NEEDS_PLT) != 0 && !is_copy;
            bool is_canon_plt = !is_et_dyn && is_plt && ((g.flags & GSYM_ADDR_TAKEN) != 0);
            uint8_t dsym_type = (g.st_type == STT_GNU_IFUNC) ? elf64::STT_FUNC : g.st_type;
            uint8_t dsym_bind = (g.st_bind == elf64::STB_WEAK) ? elf64::STB_WEAK : elf64::STB_GLOBAL;

            uint32_t dsi = add_dynsym(nm, gid, dsym_bind, dsym_type, STV_DEFAULT,
                                      is_copy ? g.st_size : 0ULL, is_copy, is_canon_plt);
            g.dynsym_idx = dsi;

            if (is_copy) {
                const auto& ddata = *dsos[g.dso_idx].data;
                const auto& exp = ddata.exports.at(nm);
                CopySlotKey key{g.dso_idx, exp.st_shndx, exp.st_value};
                auto it = copy_slot_off_map.find(key);
                uint64_t boff = 0;
                if (it == copy_slot_off_map.end()) {
                    // Infer alignment up to 16 from st_value low bits (min 8 for pointer globals like stderr)
                    uint64_t al = 16;
                    if (exp.st_value != 0) {
                        uint64_t lowbit = exp.st_value & (~exp.st_value + 1ULL);
                        al = std::min<uint64_t>(lowbit, 64ULL);
                    }
                    if (al < 8 && g.st_size >= 8) al = 8;
                    if (al < 4 && g.st_size >= 4) al = 4;
                    if (al > dynbss_align) dynbss_align = al;
                    boff = align_up(dynbss_size, al);
                    uint64_t csz = (g.st_size > 0) ? g.st_size : 8ULL;
                    dynbss_size = boff + csz;
                    copy_slot_off_map[key] = boff;
                    copy_plans.push_back({gid, dsi, boff, csz, al});

                    // Export DSO aliases at exact same address (e.g., environ <-> __environ)
                    uint64_t akey = ((uint64_t)exp.st_shndx << 48) ^ exp.st_value;
                    auto ait = ddata.obj_addr_aliases.find(akey);
                    if (ait != ddata.obj_addr_aliases.end()) {
                        for (const auto& alias_nm : ait->second) {
                            if (alias_nm == nm) continue;
                            auto aexp_it = ddata.exports.find(alias_nm);
                            if (aexp_it == ddata.exports.end()) continue;
                            uint32_t adsi = add_dynsym(alias_nm, INVALID_U32,
                                                       aexp_it->second.st_bind, elf64::STT_OBJECT, STV_DEFAULT,
                                                       aexp_it->second.st_size, true, false);
                            dynsyms[adsi].value = boff; // temporarily store dynbss_off
                        }
                    }
                } else {
                    boff = it->second;
                }
                dynsyms[dsi].value = boff; // temporarily store dynbss_off
                g.copy_vaddr = boff;       // finalized after .dynbss vaddr is known!

                if (g.flags & GSYM_NEEDS_GOT) {
                    // GOT slot points statically to our .dynbss copy (relocated by RELATIVE in PIE!)
                    got_plans.push_back({GotSlotPlan::STATIC_GLOBAL, gid, 0, got_plans.size() * 8ULL, is_et_dyn});
                }
            } else {
                if (is_plt) {
                    plt_plans.push_back({gid, dsi});
                }
                if (g.flags & GSYM_NEEDS_GOT) {
                    got_plans.push_back({GotSlotPlan::DYNAMIC_GLOB_DAT, gid, dsi, got_plans.size() * 8ULL, false});
                }
                if (g.flags & GSYM_NEEDS_GOTTPOFF) {
                    got_plans.push_back({GotSlotPlan::DYNAMIC_GOTTPOFF, gid, dsi, got_plans.size() * 8ULL, false});
                }
            }
        } else if (g.is_preemptible != 0) {
            // Preemptible defined symbol in -shared: calls route through PLT, GOT loads use GLOB_DAT!
            if (g.flags & GSYM_NEEDS_PLT) {
                plt_plans.push_back({gid, g.dynsym_idx});
            }
            if (g.flags & GSYM_NEEDS_GOT) {
                got_plans.push_back({GotSlotPlan::DYNAMIC_GLOB_DAT, gid, g.dynsym_idx, got_plans.size() * 8ULL, false});
            }
            if (g.flags & GSYM_NEEDS_GOTTPOFF) {
                got_plans.push_back({GotSlotPlan::DYNAMIC_GOTTPOFF, gid, g.dynsym_idx, got_plans.size() * 8ULL, false});
            }
        } else {
            // Static / Weak-Undef / Synthetic / Non-preemptible defined symbol
            if ((g.flags & GSYM_IS_IFUNC) &&
                (g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF)) {
                uint64_t goff = got_plans.size() * 8ULL;
                got_plans.push_back({GotSlotPlan::IFUNC_IGOT, gid, 0, goff, false});
                ifunc_plans.push_back({gid, goff, ifunc_plans.size() * 16ULL});
            }
            if (g.flags & GSYM_NEEDS_GOT) {
                bool need_rel = is_et_dyn && (g.state != SYM_WEAK_UNDEF) &&
                                !((g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF) && g.is_abs);
                got_plans.push_back({GotSlotPlan::STATIC_GLOBAL, gid, 0, got_plans.size() * 8ULL, need_rel});
            }
            if (g.flags & GSYM_NEEDS_GOTTPOFF) {
                got_plans.push_back({GotSlotPlan::STATIC_GOTTPOFF_GLOBAL, gid, 0, got_plans.size() * 8ULL, false});
            }
        }
    }

    // Local symbols needing GOT or GOTTPOFF slots
    for (uint32_t i = 0; i < idx_out.total_syms; i++) {
        const auto& s = idx_out.h_in_syms[i];
        if (s.global_sym_idx >= 0 || s.local_flags == 0) continue;
        if (s.local_flags & 1u) {
            bool need_rel = is_et_dyn && (s.st_shndx_full != SHN_ABS) && (s.st_shndx_full != elf64::SHN_UNDEF);
            got_plans.push_back({GotSlotPlan::STATIC_LOCAL, i, 0, got_plans.size() * 8ULL, need_rel});
        }
        if (s.local_flags & 2u) {
            got_plans.push_back({GotSlotPlan::STATIC_GOTTPOFF_LOCAL, i, 0, got_plans.size() * 8ULL, false});
        }
    }

    // In ET_DYN (-shared / -pie), scan live SHF_ALLOC R_X86_64_64 relocations to emit
    // R_X86_64_RELATIVE (local / non-preemptible defined) or R_X86_64_64 (dynamic / preemptible)!
    if (is_et_dyn && is_dynamic) {
        for (uint32_t r = 0; r < idx_out.total_relocs; r++) {
            const auto& w = idx_out.h_relocs[r];
            if (w.r_type != R_X86_64_64) continue;
            if (w.target_in_sec_idx == INVALID_U32 || w.in_sym_idx == INVALID_U32) continue;
            if (!sec_live[w.target_in_sec_idx]) continue;
            const auto& tsec = idx_out.h_in_secs[w.target_in_sec_idx];
            if (tsec.merged_sec_idx == INVALID_U32 || tsec.sh_type == elf64::SHT_NOBITS) continue;

            const auto& sym = idx_out.h_in_syms[w.in_sym_idx];
            bool emit = false;
            EtDynRelaPlan er{};
            er.target_in_sec_idx = w.target_in_sec_idx;
            er.r_offset          = w.r_offset;
            er.in_sym_idx        = w.in_sym_idx;
            er.r_addend          = w.r_addend;

            if (sym.global_sym_idx < 0) {
                if (sym.st_shndx_full != SHN_ABS && sym.st_shndx_full != elf64::SHN_UNDEF) {
                    const auto& om = idx_out.h_objs[sym.obj_idx];
                    if (sym.st_shndx_full < om.num_secs &&
                        idx_out.h_in_secs[om.sec_base + sym.st_shndx_full].merged_sec_idx != INVALID_U32) {
                        er.is_relative = true;
                        emit = true;
                    }
                }
            } else {
                const auto& g = sym_out.h_global_syms[sym.global_sym_idx];
                if (g.state == SYM_WEAK_UNDEF) {
                    emit = false;
                } else if ((g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF) && g.is_abs) {
                    emit = false;
                } else if (g.state == SYM_DYNAMIC) {
                    if (g.copy_vaddr != 0) {
                        er.is_relative = true;
                    } else {
                        er.is_relative = false;
                        er.dynsym_idx  = g.dynsym_idx;
                    }
                    emit = true;
                } else if (g.is_preemptible != 0) {
                    er.is_relative = false;
                    er.dynsym_idx  = g.dynsym_idx;
                    emit = true;
                } else {
                    er.is_relative = true;
                    emit = true;
                }
            }

            if (emit) {
                if ((msecs[tsec.merged_sec_idx].sh_flags & elf64::SHF_WRITE) == 0) {
                    has_textrel = true;
                }
                et_dyn_relas.push_back(er);
            }
        }
    }

    // Partition & sort .dynsym for .gnu.hash:
    //   [1 .. gnu_symoffset-1]  : unhashed SHN_UNDEF imported symbols (including canonical PLT)
    //   [gnu_symoffset .. N-1]  : defined exported symbols (copy defs + exported defs), sorted by gnu_hash % nbuckets!
    uint32_t gnu_symoffset   = 1;
    uint32_t gnu_nbuckets    = 1;
    uint32_t gnu_bloom_size  = 1;
    uint32_t gnu_bloom_shift = 6;
    if (is_dynamic) {
        for (size_t i = 0; i < dynsyms.size(); i++) dynsyms[i].orig_idx = (uint32_t)i;
        std::vector<DynSymPlan> unhashed;
        std::vector<DynSymPlan> hashed;
        unhashed.reserve(dynsyms.size());
        hashed.reserve(dynsyms.size());
        for (size_t i = 1; i < dynsyms.size(); i++) {
            if (dynsyms[i].is_copy_def || dynsyms[i].is_exported_def) {
                hashed.push_back(std::move(dynsyms[i]));
            } else {
                unhashed.push_back(std::move(dynsyms[i]));
            }
        }
        gnu_symoffset = (uint32_t)(1 + unhashed.size());
        uint32_t ndef = (uint32_t)hashed.size();
        if (ndef > 0) {
            gnu_nbuckets = ndef;
            gnu_bloom_size = 1;
            while (gnu_bloom_size * 8u < ndef) gnu_bloom_size <<= 1;
            std::stable_sort(hashed.begin(), hashed.end(), [&](const DynSymPlan& a, const DynSymPlan& b) {
                return (elf_gnu_hash(a.name.c_str()) % gnu_nbuckets) <
                       (elf_gnu_hash(b.name.c_str()) % gnu_nbuckets);
            });
        } else {
            gnu_nbuckets   = 1;
            gnu_bloom_size = 1;
        }

        std::vector<DynSymPlan> sorted_dynsyms;
        sorted_dynsyms.reserve(1 + unhashed.size() + hashed.size());
        sorted_dynsyms.push_back(DynSymPlan{}); // STN_UNDEF = 0
        for (auto& d : unhashed) sorted_dynsyms.push_back(std::move(d));
        for (auto& d : hashed)   sorted_dynsyms.push_back(std::move(d));

        std::vector<uint32_t> old_to_new(sorted_dynsyms.size(), 0);
        for (size_t i = 1; i < sorted_dynsyms.size(); i++) {
            old_to_new[sorted_dynsyms[i].orig_idx] = (uint32_t)i;
        }
        dynsyms = std::move(sorted_dynsyms);

        // Remap all dynsym indices to final sorted positions!
        for (auto& g : sym_out.h_global_syms) {
            if (g.dynsym_idx > 0 && g.dynsym_idx < old_to_new.size()) g.dynsym_idx = old_to_new[g.dynsym_idx];
        }
        for (auto& p : plt_plans) {
            if (p.dynsym_idx > 0 && p.dynsym_idx < old_to_new.size()) p.dynsym_idx = old_to_new[p.dynsym_idx];
        }
        for (auto& gp : got_plans) {
            if (gp.dynsym_idx > 0 && gp.dynsym_idx < old_to_new.size()) gp.dynsym_idx = old_to_new[gp.dynsym_idx];
        }
        for (auto& cp : copy_plans) {
            if (cp.dynsym_idx > 0 && cp.dynsym_idx < old_to_new.size()) cp.dynsym_idx = old_to_new[cp.dynsym_idx];
        }
        for (auto& er : et_dyn_relas) {
            if (er.dynsym_idx > 0 && er.dynsym_idx < old_to_new.size()) er.dynsym_idx = old_to_new[er.dynsym_idx];
        }
    }

    // Build .dynstr and SysV .hash / .gnu.hash sizes if dynamic
    std::string dynstr;
    std::vector<uint32_t> needed_str_offs;
    std::vector<uint32_t> dynsym_str_offs;
    uint32_t soname_str_off  = 0;
    uint32_t runpath_str_off = 0;
    std::string runpath_joined;

    if (is_dynamic) {
        dynstr.push_back('\0');
        auto add_dstr = [&](const std::string& s) -> uint32_t {
            uint32_t off = (uint32_t)dynstr.size();
            dynstr.append(s);
            dynstr.push_back('\0');
            return off;
        };
        for (const auto& so : needed_sonames) needed_str_offs.push_back(add_dstr(so));
        if (!req.soname.empty()) {
            soname_str_off = add_dstr(req.soname);
        }
        if (!req.rpaths.empty()) {
            for (size_t i = 0; i < req.rpaths.size(); i++) {
                if (i > 0) runpath_joined.push_back(':');
                runpath_joined.append(req.rpaths[i]);
            }
            runpath_str_off = add_dstr(runpath_joined);
        }
        dynsym_str_offs.resize(dynsyms.size(), 0);
        for (size_t i = 1; i < dynsyms.size(); i++) {
            dynsym_str_offs[i] = add_dstr(dynsyms[i].name);
        }
    }

    // Count exact .rela.dyn entries
    uint32_t num_rela_dyn = (uint32_t)(copy_plans.size() + et_dyn_relas.size());
    for (const auto& gp : got_plans) {
        if (gp.kind == GotSlotPlan::DYNAMIC_GLOB_DAT ||
            gp.kind == GotSlotPlan::DYNAMIC_GOTTPOFF ||
            gp.needs_relative) {
            num_rela_dyn++;
        }
    }
    uint32_t num_rela_plt  = (uint32_t)plt_plans.size();
    uint32_t num_rela_iplt = (uint32_t)ifunc_plans.size();

    // Synthesize metadata sections into msecs[]
    auto add_synth_sec = [&](const std::string& nm, uint32_t sh_type, uint64_t sh_flags,
                             uint64_t align, uint64_t sz, uint64_t entsize, GpuSegKind sk) -> uint32_t {
        uint32_t mid = get_or_create_msec(nm, sh_type, sh_flags, align, true);
        auto& ms = msecs[mid];
        ms.sh_type    = sh_type;
        ms.sh_flags   = sh_flags;
        ms.align      = align;
        ms.size       = sz;
        ms.sh_entsize = entsize;
        ms.seg_kind   = sk;
        ms.is_synth   = true;
        return mid;
    };

    uint32_t mid_interp   = INVALID_U32;
    uint32_t mid_gnuhash  = INVALID_U32;
    uint32_t mid_hash     = INVALID_U32;
    uint32_t mid_dynsym   = INVALID_U32;
    uint32_t mid_dynstr   = INVALID_U32;
    uint32_t mid_reladyn  = INVALID_U32;
    uint32_t mid_relaplt  = INVALID_U32;
    uint32_t mid_relaiplt = INVALID_U32;
    uint32_t mid_plt      = INVALID_U32;
    uint32_t mid_iplt     = INVALID_U32;
    uint32_t mid_dynamic  = INVALID_U32;
    uint32_t mid_got      = INVALID_U32;
    uint32_t mid_gotplt   = INVALID_U32;
    uint32_t mid_dynbss   = INVALID_U32;

    if (is_dynamic) {
        if (has_interp) {
            mid_interp = add_synth_sec(".interp", elf64::SHT_PROGBITS, elf64::SHF_ALLOC, 1,
                                       interp_path.size() + 1, 0, SEG_RO_META);
        }
        uint32_t nchains_gnu = (uint32_t)dynsyms.size() - gnu_symoffset;
        uint64_t gnuhash_sz  = 16ULL + (uint64_t)gnu_bloom_size * 8ULL +
                               (uint64_t)gnu_nbuckets * 4ULL + (uint64_t)nchains_gnu * 4ULL;
        mid_gnuhash = add_synth_sec(".gnu.hash", SHT_GNU_HASH, elf64::SHF_ALLOC, 8,
                                    gnuhash_sz, 0, SEG_RO_META);

        uint32_t nchains = (uint32_t)dynsyms.size();
        uint32_t nbuckets = (nchains > 1) ? nchains : 1u;
        mid_hash = add_synth_sec(".hash", SHT_HASH, elf64::SHF_ALLOC, 4,
                                 (2ULL + nbuckets + nchains) * 4ULL, 4, SEG_RO_META);
        mid_dynsym = add_synth_sec(".dynsym", SHT_DYNSYM, elf64::SHF_ALLOC, 8,
                                   dynsyms.size() * sizeof(elf64::Sym), sizeof(elf64::Sym), SEG_RO_META);
        mid_dynstr = add_synth_sec(".dynstr", elf64::SHT_STRTAB, elf64::SHF_ALLOC, 1,
                                   dynstr.size(), 0, SEG_RO_META);
        if (num_rela_dyn > 0) {
            mid_reladyn = add_synth_sec(".rela.dyn", elf64::SHT_RELA, elf64::SHF_ALLOC, 8,
                                        (uint64_t)num_rela_dyn * sizeof(elf64::Rela), sizeof(elf64::Rela), SEG_RO_META);
        }
        if (num_rela_plt > 0) {
            mid_relaplt = add_synth_sec(".rela.plt", elf64::SHT_RELA, elf64::SHF_ALLOC, 8,
                                        (uint64_t)num_rela_plt * sizeof(elf64::Rela), sizeof(elf64::Rela), SEG_RO_META);
            mid_plt = add_synth_sec(".plt", elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16,
                                    (1ULL + num_rela_plt) * 16ULL, 16, SEG_RX_CODE);
        }
        // Compute exact number of DT_* entries in .dynamic
        uint32_t ndyn = (uint32_t)needed_sonames.size();
        if (!req.soname.empty()) ndyn++;
        if (!runpath_joined.empty()) ndyn++;
        if (msec_by_name.count(".init")) ndyn++;
        if (msec_by_name.count(".fini")) ndyn++;
        if (msec_by_name.count(".preinit_array") && msecs[msec_by_name[".preinit_array"]].size > 0) ndyn += 2;
        if (msec_by_name.count(".init_array") && msecs[msec_by_name[".init_array"]].size > 0) ndyn += 2;
        if (msec_by_name.count(".fini_array") && msecs[msec_by_name[".fini_array"]].size > 0) ndyn += 2;
        ndyn += 6; // HASH, GNU_HASH, STRTAB, SYMTAB, STRSZ, SYMENT
        if (!req.is_shared) ndyn += 1; // DT_DEBUG
        ndyn += 1; // PLTGOT
        if (num_rela_plt > 0) ndyn += 3; // PLTRELSZ, PLTREL, JMPREL
        if (num_rela_dyn > 0) ndyn += 3; // RELA, RELASZ, RELAENT
        if (has_textrel) ndyn += 2;      // DT_TEXTREL, DT_FLAGS
        ndyn += 1; // DT_NULL

        mid_dynamic = add_synth_sec(".dynamic", SHT_DYNAMIC, elf64::SHF_ALLOC | elf64::SHF_WRITE, 8,
                                    (uint64_t)ndyn * sizeof(Elf64_Dyn), sizeof(Elf64_Dyn), SEG_RW_DATA);
        mid_gotplt = add_synth_sec(".got.plt", elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_WRITE, 8,
                                   (3ULL + num_rela_plt) * 8ULL, 8, SEG_RW_DATA);
        if (dynbss_size > 0) {
            mid_dynbss = add_synth_sec(".dynbss", elf64::SHT_NOBITS, elf64::SHF_ALLOC | elf64::SHF_WRITE,
                                       dynbss_align, dynbss_size, 0, SEG_RW_BSS);
        }
    }

    if (num_rela_iplt > 0) {
        mid_relaiplt = add_synth_sec(".rela.iplt", elf64::SHT_RELA, elf64::SHF_ALLOC, 8,
                                     (uint64_t)num_rela_iplt * sizeof(elf64::Rela), sizeof(elf64::Rela), SEG_RO_META);
        mid_iplt = add_synth_sec(".iplt", elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16,
                                 (uint64_t)num_rela_iplt * 16ULL, 16, SEG_RX_CODE);
    }

    if (!got_plans.empty()) {
        mid_got = add_synth_sec(".got", elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_WRITE, 8,
                                got_plans.size() * 8ULL, 8, SEG_RW_DATA);
    }

    // --------------------------------------------------------
    // Order sections within each PT_LOAD segment
    // --------------------------------------------------------
    auto sec_order_key = [&](const MergedOutSec& ms) -> std::pair<uint32_t, uint32_t> {
        uint32_t sg = (uint32_t)ms.seg_kind;
        uint32_t sub = 50;
        if (ms.seg_kind == SEG_RO_META) {
            if (ms.name == ".interp")        sub = 1;
            else if (ms.name == ".gnu.hash") sub = 2;
            else if (ms.name == ".hash")     sub = 3;
            else if (ms.name == ".dynsym")   sub = 4;
            else if (ms.name == ".dynstr")   sub = 5;
            else if (ms.name == ".rela.dyn") sub = 6;
            else if (ms.name == ".rela.plt") sub = 7;
            else if (ms.name == ".rela.iplt")sub = 8;
        } else if (ms.seg_kind == SEG_RX_CODE) {
            if (ms.name == ".init")      sub = 1;
            else if (ms.name == ".plt")  sub = 2;
            else if (ms.name == ".iplt") sub = 3;
            else if (ms.name == ".text") sub = 4;
            else if (ms.name == ".fini") sub = 99;
        } else if (ms.seg_kind == SEG_RO_DATA) {
            if (ms.name == ".rodata")    sub = 1;
            else if (ms.name == ".eh_frame") sub = 90;
        } else if (ms.seg_kind == SEG_RW_TLS) {
            if (ms.name == ".tdata")     sub = 1;
            else if (ms.name == ".tbss") sub = 2;
        } else if (ms.seg_kind == SEG_RW_DATA) {
            if (ms.name == ".preinit_array") sub = 1;
            else if (ms.name == ".init_array") sub = 2;
            else if (ms.name == ".fini_array") sub = 3;
            else if (ms.name == ".dynamic") sub = 4;
            else if (ms.name == ".got") sub = 5;
            else if (ms.name == ".got.plt") sub = 6;
            else if (ms.name == ".data.rel.ro") sub = 7;
            else if (ms.name == ".tm_clone_table") sub = 8;
            else if (ms.name == ".data") sub = 9;
        } else if (ms.seg_kind == SEG_RW_BSS) {
            if (ms.name == ".dynbss") sub = 1;
            else if (ms.name == ".bss") sub = 2;
        }
        return {sg, sub};
    };

    std::vector<uint32_t> ordered_mids(msecs.size());
    for (uint32_t i = 0; i < msecs.size(); i++) ordered_mids[i] = i;
    std::stable_sort(ordered_mids.begin(), ordered_mids.end(), [&](uint32_t a, uint32_t b) {
        return sec_order_key(msecs[a]) < sec_order_key(msecs[b]);
    });

    // Check which optional segments exist
    bool has_ro_data = false, has_rx = false, has_rw = false, has_tls = false;
    uint64_t tls_align = 1;
    for (uint32_t mid : ordered_mids) {
        const auto& ms = msecs[mid];
        if (ms.seg_kind == SEG_RX_CODE) has_rx = true;
        else if (ms.seg_kind == SEG_RO_DATA && ms.size > 0) has_ro_data = true;
        else if (ms.seg_kind == SEG_RW_TLS && ms.size > 0) {
            has_tls = true;
            has_rw  = true;
            if (ms.align > tls_align) tls_align = ms.align;
        } else if (ms.seg_kind == SEG_RW_DATA || ms.seg_kind == SEG_RW_BSS) {
            has_rw = true;
        }
    }

    // Count exact Program Headers
    uint32_t num_phdrs = 0;
    num_phdrs += 1; // PT_PHDR
    if (has_interp)  num_phdrs += 1; // PT_INTERP
    num_phdrs += 1; // PT_LOAD Seg 0 (RO_META + Ehdr/Phdr)
    if (has_rx)      num_phdrs += 1; // PT_LOAD Seg 1 (RX)
    if (has_ro_data) num_phdrs += 1; // PT_LOAD Seg 2 (RO_DATA)
    if (has_rw)      num_phdrs += 1; // PT_LOAD Seg 3 (RW)
    if (is_dynamic)  num_phdrs += 1; // PT_DYNAMIC
    if (has_tls)     num_phdrs += 1; // PT_TLS
    num_phdrs += 1; // PT_GNU_STACK

    const uint64_t PAGE_SIZE  = 0x1000ULL;
    const uint64_t base_vaddr = is_et_dyn ? 0ULL : req.base_vaddr;
    const uint64_t phoff      = sizeof(elf64::Ehdr);
    uint64_t cur_off          = phoff + (uint64_t)num_phdrs * sizeof(Elf64_Phdr);

    // --- Segment 0 (R): Ehdr + Phdrs + SEG_RO_META ---
    uint64_t seg0_file_off = 0, seg0_vaddr = base_vaddr;
    for (uint32_t mid : ordered_mids) {
        auto& ms = msecs[mid];
        if (ms.seg_kind != SEG_RO_META) continue;
        cur_off     = align_up(cur_off, ms.align);
        ms.file_off = cur_off;
        ms.vaddr    = base_vaddr + cur_off;
        cur_off    += ms.size;
    }
    uint64_t seg0_filesz = cur_off;

    // --- Segment 1 (R E): SEG_RX_CODE ---
    uint64_t seg1_file_off = 0, seg1_vaddr = 0, seg1_filesz = 0;
    if (has_rx) {
        cur_off       = align_up(cur_off, PAGE_SIZE);
        seg1_file_off = cur_off;
        seg1_vaddr    = base_vaddr + cur_off;
        for (uint32_t mid : ordered_mids) {
            auto& ms = msecs[mid];
            if (ms.seg_kind != SEG_RX_CODE) continue;
            cur_off     = align_up(cur_off, ms.align);
            ms.file_off = cur_off;
            ms.vaddr    = base_vaddr + cur_off;
            cur_off    += ms.size;
        }
        seg1_filesz = cur_off - seg1_file_off;
    }

    // --- Segment 2 (R): SEG_RO_DATA ---
    uint64_t seg2_file_off = 0, seg2_vaddr = 0, seg2_filesz = 0;
    if (has_ro_data) {
        cur_off       = align_up(cur_off, PAGE_SIZE);
        seg2_file_off = cur_off;
        seg2_vaddr    = base_vaddr + cur_off;
        for (uint32_t mid : ordered_mids) {
            auto& ms = msecs[mid];
            if (ms.seg_kind != SEG_RO_DATA) continue;
            cur_off     = align_up(cur_off, ms.align);
            ms.file_off = cur_off;
            ms.vaddr    = base_vaddr + cur_off;
            cur_off    += ms.size;
        }
        seg2_filesz = cur_off - seg2_file_off;
    }

    // --- Segment 3 (R W): SEG_RW_TLS + SEG_RW_DATA + SEG_RW_BSS ---
    uint64_t seg3_file_off = 0, seg3_vaddr = 0, seg3_filesz = 0, seg3_memsz = 0;
    uint64_t tls_file_off = 0, tls_vaddr = 0, tls_filesz = 0, tls_memsz = 0, tls_block_size = 0;
    uint64_t edata_vaddr = 0, bss_start_vaddr = 0, end_vaddr = 0;

    if (has_rw) {
        cur_off       = align_up(cur_off, PAGE_SIZE);
        seg3_file_off = cur_off;
        seg3_vaddr    = base_vaddr + cur_off;

        // Place TLS (.tdata + .tbss) first at RW segment base so tls_vaddr % tls_align == 0!
        if (has_tls) {
            cur_off      = align_up(cur_off, tls_align);
            tls_file_off = cur_off;
            tls_vaddr    = base_vaddr + cur_off;
            uint64_t tls_cur_vaddr = tls_vaddr;

            for (uint32_t mid : ordered_mids) {
                auto& ms = msecs[mid];
                if (ms.seg_kind != SEG_RW_TLS || ms.sh_type == elf64::SHT_NOBITS) continue;
                cur_off       = align_up(cur_off, ms.align);
                ms.file_off   = cur_off;
                ms.vaddr      = base_vaddr + cur_off;
                cur_off      += ms.size;
                tls_cur_vaddr = ms.vaddr + ms.size;
            }
            tls_filesz = cur_off - tls_file_off;

            for (uint32_t mid : ordered_mids) {
                auto& ms = msecs[mid];
                if (ms.seg_kind != SEG_RW_TLS || ms.sh_type != elf64::SHT_NOBITS) continue;
                tls_cur_vaddr = align_up(tls_cur_vaddr, ms.align);
                ms.file_off   = cur_off; // NOBITS does not advance file offset or RW PT_LOAD vaddr!
                ms.vaddr      = tls_cur_vaddr;
                tls_cur_vaddr += ms.size;
            }
            tls_memsz      = tls_cur_vaddr - tls_vaddr;
            tls_block_size = align_up(tls_memsz, tls_align);
        }

        // File-backed RW data sections
        for (uint32_t mid : ordered_mids) {
            auto& ms = msecs[mid];
            if (ms.seg_kind != SEG_RW_DATA) continue;
            cur_off     = align_up(cur_off, ms.align);
            ms.file_off = cur_off;
            ms.vaddr    = base_vaddr + cur_off;
            cur_off    += ms.size;
        }
        seg3_filesz     = cur_off - seg3_file_off;
        edata_vaddr     = base_vaddr + cur_off;
        bss_start_vaddr = edata_vaddr;

        // NOBITS RW BSS sections (advance vaddr/memsz only, NOT file_off!)
        uint64_t cur_vaddr = edata_vaddr;
        for (uint32_t mid : ordered_mids) {
            auto& ms = msecs[mid];
            if (ms.seg_kind != SEG_RW_BSS) continue;
            cur_vaddr   = align_up(cur_vaddr, ms.align);
            ms.file_off = cur_off;
            ms.vaddr    = cur_vaddr;
            cur_vaddr  += ms.size;
        }
        end_vaddr  = cur_vaddr;
        seg3_memsz = end_vaddr - seg3_vaddr;
    } else {
        edata_vaddr = bss_start_vaddr = end_vaddr = base_vaddr + cur_off;
    }

    uint64_t load_file_end = cur_off;

    // --- Non-ALLOC sections (.debug_*): placed after load_file_end with vaddr = 0 ---
    uint64_t non_alloc_off = load_file_end;
    for (uint32_t mid : ordered_mids) {
        auto& ms = msecs[mid];
        if (ms.seg_kind != SEG_NON_ALLOC) continue;
        non_alloc_off = align_up(non_alloc_off, ms.align);
        ms.file_off   = non_alloc_off;
        ms.vaddr      = 0ULL;
        non_alloc_off += ms.size;
    }
    uint64_t non_alloc_file_end = non_alloc_off;

    // --------------------------------------------------------
    // Propagate Final Virtual Addresses & File Offsets to All Input Sections & Symbols
    // --------------------------------------------------------
    for (uint32_t flat = 0; flat < idx_out.total_secs; flat++) {
        auto& sc = idx_out.h_in_secs[flat];
        if (sc.merged_sec_idx == INVALID_U32) continue;
        const auto& ms = msecs[sc.merged_sec_idx];
        sc.out_vaddr = ms.vaddr + sc.out_sec_offset;
        if (sc.sh_type == elf64::SHT_NOBITS || ms.sh_type == elf64::SHT_NOBITS) {
            sc.out_file_off = INVALID_U64;
        } else {
            sc.out_file_off = ms.file_off + sc.out_sec_offset;
        }
    }

    // Finalize non-synthetic global symbol addresses
    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        auto& g = sym_out.h_global_syms[gid];
        if (g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF) {
            if (g.is_abs) {
                g.resolved_vaddr = g.st_value;
            } else if (g.def_in_sec_idx < idx_out.total_secs) {
                const auto& dsec = idx_out.h_in_secs[g.def_in_sec_idx];
                g.resolved_vaddr = dsec.out_vaddr + g.st_value;
                if (dsec.sh_flags & elf64::SHF_TLS) g.flags |= GSYM_IS_TLS;
            }
        }
    }

    // Finalize SHN_COMMON symbol addresses in .bss
    if (!common_bss_offs.empty()) {
        uint64_t bss_vaddr = msecs[msec_by_name[".bss"]].vaddr;
        for (const auto& kv : common_bss_offs) {
            sym_out.h_global_syms[kv.first].resolved_vaddr = bss_vaddr + kv.second;
        }
    }

    // Finalize PLT, IPLT, GOT, GOTTPOFF, and COPY addresses
    uint64_t plt_base_vaddr    = (mid_plt != INVALID_U32)    ? msecs[mid_plt].vaddr    : 0ULL;
    uint64_t iplt_base_vaddr   = (mid_iplt != INVALID_U32)   ? msecs[mid_iplt].vaddr   : 0ULL;
    uint64_t got_base_vaddr    = (mid_got != INVALID_U32)    ? msecs[mid_got].vaddr    : 0ULL;
    uint64_t gotplt_base_vaddr = (mid_gotplt != INVALID_U32) ? msecs[mid_gotplt].vaddr : 0ULL;
    uint64_t dynbss_vaddr      = (mid_dynbss != INVALID_U32) ? msecs[mid_dynbss].vaddr : 0ULL;

    for (size_t k = 0; k < plt_plans.size(); k++) {
        uint64_t entry_va = plt_base_vaddr + (1ULL + k) * 16ULL;
        auto& g = sym_out.h_global_syms[plt_plans[k].gid];
        g.plt_vaddr = entry_va;
        if (dynsyms[plt_plans[k].dynsym_idx].is_canon_plt) {
            dynsyms[plt_plans[k].dynsym_idx].value = entry_va;
        }
    }
    for (const auto& ip : ifunc_plans) {
        sym_out.h_global_syms[ip.gid].plt_vaddr = iplt_base_vaddr + ip.iplt_off;
    }
    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        auto& g = sym_out.h_global_syms[gid];
        if (g.state == SYM_DYNAMIC && (g.flags & GSYM_NEEDS_COPY)) {
            g.copy_vaddr = dynbss_vaddr + g.copy_vaddr;
        }
    }
    for (auto& ds : dynsyms) {
        if (ds.is_copy_def) {
            ds.value = dynbss_vaddr + ds.value;
        } else if (ds.is_exported_def && ds.gid < sym_out.num_global_syms) {
            const auto& g = sym_out.h_global_syms[ds.gid];
            if (ds.is_abs) ds.value = g.resolved_vaddr;
            else if (ds.is_tls) ds.value = g.resolved_vaddr - tls_vaddr;
            else ds.value = g.resolved_vaddr;
        }
    }
    for (const auto& gp : got_plans) {
        uint64_t slot_va = got_base_vaddr + gp.slot_off;
        switch (gp.kind) {
            case GotSlotPlan::STATIC_GLOBAL:
            case GotSlotPlan::DYNAMIC_GLOB_DAT:
                sym_out.h_global_syms[gp.idx].got_vaddr = slot_va;
                break;
            case GotSlotPlan::STATIC_GOTTPOFF_GLOBAL:
            case GotSlotPlan::DYNAMIC_GOTTPOFF:
                sym_out.h_global_syms[gp.idx].gottpoff_vaddr = slot_va;
                break;
            case GotSlotPlan::STATIC_LOCAL:
                idx_out.h_in_syms[gp.idx].local_got_vaddr = slot_va;
                break;
            case GotSlotPlan::STATIC_GOTTPOFF_LOCAL:
                idx_out.h_in_syms[gp.idx].local_gottpoff_vaddr = slot_va;
                break;
            case GotSlotPlan::IFUNC_IGOT:
                break;
        }
    }

    // Finalize all synthetic linker symbols
    uint64_t got_sym_vaddr = (gotplt_base_vaddr != 0) ? gotplt_base_vaddr : got_base_vaddr;
    uint64_t dynamic_vaddr = (mid_dynamic != INVALID_U32) ? msecs[mid_dynamic].vaddr : 0ULL;

    auto resolve_synthetic_vaddr = [&](const std::string& nm) -> uint64_t {
        if (nm == "__bss_start")           return bss_start_vaddr;
        if (nm == "_edata")                return edata_vaddr;
        if (nm == "_end" || nm == "end")   return end_vaddr;
        if (nm == "__ehdr_start")          return base_vaddr;
        if (nm == "_DYNAMIC")              return dynamic_vaddr;
        if (nm == "_GLOBAL_OFFSET_TABLE_") return got_sym_vaddr;
        if (nm == "_init") return msec_by_name.count(".init") ? msecs[msec_by_name[".init"]].vaddr : 0ULL;
        if (nm == "_fini") return msec_by_name.count(".fini") ? msecs[msec_by_name[".fini"]].vaddr : 0ULL;
        if (nm == "__init_array_start")
            return msec_by_name.count(".init_array") ? msecs[msec_by_name[".init_array"]].vaddr : edata_vaddr;
        if (nm == "__init_array_end")
            return msec_by_name.count(".init_array") ? (msecs[msec_by_name[".init_array"]].vaddr + msecs[msec_by_name[".init_array"]].size) : edata_vaddr;
        if (nm == "__fini_array_start")
            return msec_by_name.count(".fini_array") ? msecs[msec_by_name[".fini_array"]].vaddr : edata_vaddr;
        if (nm == "__fini_array_end")
            return msec_by_name.count(".fini_array") ? (msecs[msec_by_name[".fini_array"]].vaddr + msecs[msec_by_name[".fini_array"]].size) : edata_vaddr;
        if (nm == "__preinit_array_start")
            return msec_by_name.count(".preinit_array") ? msecs[msec_by_name[".preinit_array"]].vaddr : edata_vaddr;
        if (nm == "__preinit_array_end")
            return msec_by_name.count(".preinit_array") ? (msecs[msec_by_name[".preinit_array"]].vaddr + msecs[msec_by_name[".preinit_array"]].size) : edata_vaddr;
        if (nm == "__rela_iplt_start")
            return (mid_relaiplt != INVALID_U32) ? msecs[mid_relaiplt].vaddr : base_vaddr;
        if (nm == "__rela_iplt_end")
            return (mid_relaiplt != INVALID_U32) ? (msecs[mid_relaiplt].vaddr + msecs[mid_relaiplt].size) : base_vaddr;
        if (nm == "__dso_handle" || nm == "__data_start" || nm == "data_start")
            return msec_by_name.count(".data") ? msecs[msec_by_name[".data"]].vaddr : seg3_vaddr;
        if (nm == "__TMC_END__")
            return msec_by_name.count(".tm_clone_table") ? (msecs[msec_by_name[".tm_clone_table"]].vaddr + msecs[msec_by_name[".tm_clone_table"]].size) : edata_vaddr;
        if (starts_with(nm, "__start_")) {
            auto it = msec_by_name.find(nm.substr(8));
            if (it != msec_by_name.end()) return msecs[it->second].vaddr;
        }
        if (starts_with(nm, "__stop_")) {
            auto it = msec_by_name.find(nm.substr(7));
            if (it != msec_by_name.end()) return msecs[it->second].vaddr + msecs[it->second].size;
        }
        return 0ULL;
    };

    for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
        auto& g = sym_out.h_global_syms[gid];
        if (g.state == SYM_SYNTHETIC) {
            g.resolved_vaddr = resolve_synthetic_vaddr(gsym_names[gid]);
        }
    }

    res.entry_vaddr = (entry_gid != INVALID_U32) ? sym_out.h_global_syms[entry_gid].resolved_vaddr : 0ULL;
    res.stats.num_merged_sections = (uint32_t)msecs.size();
    res.stats.num_dynamic_syms    = is_dynamic ? (uint32_t)dynsyms.size() : 0u;
    res.stats.num_plt_entries     = (uint32_t)plt_plans.size();
    res.stats.num_got_entries     = (uint32_t)got_plans.size();
    res.stats.num_copy_relocs     = (uint32_t)copy_plans.size();
    res.stats.ms_layout           = elapsed_ms(tl);

    // --------------------------------------------------------
    // Stage 4: GPU 82-SM Vectorized Section Scatter + Parallel Relocation Patching
    // --------------------------------------------------------
    auto tp = Clock::now();
    GpuPatchParams patch_params{};
    patch_params.base_vaddr     = base_vaddr;
    patch_params.got_base_vaddr = got_sym_vaddr;
    patch_params.tls_vaddr      = tls_vaddr;
    patch_params.tls_block_size = tls_block_size;
    patch_params.out_image_size = non_alloc_file_end;
    patch_params.relax_got      = req.relax_got ? 1u : 0u;
    patch_params.is_et_dyn      = is_et_dyn ? 1u : 0u;
    patch_params.skip_relocs    = 0u;

    std::vector<uint8_t>& out_image = s_host_bufs.out_image;
    out_image.clear();
    GpuPatchStats patch_stats;
    std::string patch_err;
    bool patch_ok = false;
    if (use_fast_host) {
        patch_ok = host_scatter_and_patch(
            fast_host_ptrs, idx_out, sym_out.h_global_syms,
            patch_params,
            seg1_file_off, seg1_file_off + seg1_filesz,
            out_image, patch_stats);
    } else {
        patch_ok = gpu_scatter_and_patch(
            d_obj_blob, idx_out, sym_out,
            idx_out.h_in_secs, idx_out.h_in_syms, sym_out.h_global_syms,
            patch_params,
            seg1_file_off, seg1_file_off + seg1_filesz,
            out_image, patch_stats, patch_err);
    }

    release_all_gpu();
    res.stats.ms_gpu_scatter_reloc = elapsed_ms(tp);

    if (!patch_ok) {
        res.diagnostics.push_back({GpuLinkDiag::ERROR, patch_err, "", "", 0, ""});
        res.stats.ms_total = elapsed_ms(t_total);
        return false;
    }

    if (!patch_stats.errors.empty()) {
        for (const auto& pe : patch_stats.errors) {
            std::string obj_nm = "<unknown>", sec_nm = "<unknown>", sym_nm;
            uint64_t off = 0;
            if (pe.reloc_idx < idx_out.total_relocs) {
                const auto& rw = idx_out.h_relocs[pe.reloc_idx];
                if (rw.obj_idx < loaded_objs.size()) obj_nm = loaded_objs[rw.obj_idx].name;
                if (rw.target_in_sec_idx < idx_out.total_secs) sec_nm = sec_names[rw.target_in_sec_idx];
                off = rw.r_offset;
                if (rw.in_sym_idx < idx_out.total_syms) {
                    const auto& isym = idx_out.h_in_syms[rw.in_sym_idx];
                    if (isym.global_sym_idx >= 0) sym_nm = gsym_names[isym.global_sym_idx];
                }
            }
            res.diagnostics.push_back({
                GpuLinkDiag::ERROR,
                std::string(reloc_err_name(pe.err_kind)) +
                    (sym_nm.empty() ? "" : (" for '" + sym_nm + "'")) +
                    " at " + obj_nm + ":" + sec_nm + "+" + format_hex(off) +
                    " (value=" + format_hex(pe.computed_val) + ")",
                obj_nm, sec_nm, off, sym_nm
            });
        }
        res.stats.ms_total = elapsed_ms(t_total);
        return false;
    }

    res.stats.num_relocs_patched  = patch_stats.num_relocs_patched;
    res.stats.num_got_relaxations = patch_stats.num_got_relaxations;

    // --------------------------------------------------------
    // Stage 5: Overlay Synthesized ELF Headers, Phdrs, Dynamic Tables, PLT, GOT, Shdrs
    // --------------------------------------------------------
    auto tw = Clock::now();

    // Pre-assign output Section Header indices (1-based; 0 = SHT_NULL)
    std::vector<uint32_t> mid_to_shndx(msecs.size(), 0);
    for (size_t i = 0; i < ordered_mids.size(); i++) {
        mid_to_shndx[ordered_mids[i]] = (uint32_t)(i + 1);
    }
    uint32_t shndx_dynbss = (mid_dynbss != INVALID_U32) ? mid_to_shndx[mid_dynbss]
                          : (msec_by_name.count(".bss") ? mid_to_shndx[msec_by_name[".bss"]] : 1u);

    // 1. Write .interp, .dynstr, .dynsym, .gnu.hash, .hash, .rela.dyn, .rela.plt, .plt, .got.plt, .dynamic
    if (is_dynamic) {
        // .interp (only when PT_INTERP is present)
        if (has_interp && mid_interp != INVALID_U32) {
            memcpy(out_image.data() + msecs[mid_interp].file_off, interp_path.c_str(), interp_path.size() + 1);
        }

        // .dynstr
        memcpy(out_image.data() + msecs[mid_dynstr].file_off, dynstr.data(), dynstr.size());

        // .dynsym
        std::vector<elf64::Sym> esyms(dynsyms.size());
        memset(esyms.data(), 0, esyms.size() * sizeof(elf64::Sym));
        for (size_t i = 1; i < dynsyms.size(); i++) {
            const auto& ds = dynsyms[i];
            esyms[i].st_name  = dynsym_str_offs[i];
            esyms[i].st_info  = (uint8_t)((ds.bind << 4) | (ds.type & 0xFu));
            esyms[i].st_other = ds.other & 3u;
            if (ds.is_copy_def) {
                esyms[i].st_shndx = (uint16_t)shndx_dynbss;
                esyms[i].st_value = ds.value;
                esyms[i].st_size  = ds.size;
            } else if (ds.is_exported_def) {
                esyms[i].st_shndx = ds.is_abs ? SHN_ABS
                                              : ((ds.shndx_mid < mid_to_shndx.size()) ? (uint16_t)mid_to_shndx[ds.shndx_mid] : 1u);
                esyms[i].st_value = ds.value;
                esyms[i].st_size  = ds.size;
            } else {
                esyms[i].st_shndx = elf64::SHN_UNDEF;
                esyms[i].st_value = ds.is_canon_plt ? ds.value : 0ULL;
                esyms[i].st_size  = 0ULL;
            }
        }
        memcpy(out_image.data() + msecs[mid_dynsym].file_off, esyms.data(), esyms.size() * sizeof(elf64::Sym));

        // .gnu.hash (SHT_GNU_HASH)
        {
            uint32_t nchains_gnu = (uint32_t)dynsyms.size() - gnu_symoffset;
            std::vector<uint8_t> ghash(16 + (size_t)gnu_bloom_size * 8 +
                                       (size_t)gnu_nbuckets * 4 + (size_t)nchains_gnu * 4, 0);
            write_le32(ghash.data() + 0,  gnu_nbuckets);
            write_le32(ghash.data() + 4,  gnu_symoffset);
            write_le32(ghash.data() + 8,  gnu_bloom_size);
            write_le32(ghash.data() + 12, gnu_bloom_shift);
            uint8_t* bloom_p  = ghash.data() + 16;
            uint8_t* bucket_p = bloom_p + (size_t)gnu_bloom_size * 8;
            uint8_t* chain_p  = bucket_p + (size_t)gnu_nbuckets * 4;

            std::vector<uint64_t> bloom(gnu_bloom_size, 0ULL);
            std::vector<uint32_t> gbuckets(gnu_nbuckets, 0u);
            std::vector<uint32_t> gchains(nchains_gnu, 0u);

            for (uint32_t i = gnu_symoffset; i < (uint32_t)dynsyms.size(); i++) {
                uint32_t h = elf_gnu_hash(dynsyms[i].name.c_str());
                uint32_t word_idx = (h / 64u) % gnu_bloom_size;
                bloom[word_idx] |= (1ULL << (h % 64u)) | (1ULL << ((h >> gnu_bloom_shift) % 64u));
                uint32_t b = h % gnu_nbuckets;
                if (gbuckets[b] == 0u) gbuckets[b] = i;
                bool is_last = (i + 1 == (uint32_t)dynsyms.size()) ||
                               ((elf_gnu_hash(dynsyms[i + 1].name.c_str()) % gnu_nbuckets) != b);
                gchains[i - gnu_symoffset] = (h & ~1u) | (is_last ? 1u : 0u);
            }
            for (uint32_t k = 0; k < gnu_bloom_size; k++) write_le64(bloom_p + (size_t)k * 8, bloom[k]);
            for (uint32_t k = 0; k < gnu_nbuckets; k++)   write_le32(bucket_p + (size_t)k * 4, gbuckets[k]);
            for (uint32_t k = 0; k < nchains_gnu; k++)    write_le32(chain_p + (size_t)k * 4, gchains[k]);
            memcpy(out_image.data() + msecs[mid_gnuhash].file_off, ghash.data(), ghash.size());
        }

        // SysV .hash
        uint32_t nchains  = (uint32_t)dynsyms.size();
        uint32_t nbuckets = (nchains > 1) ? nchains : 1u;
        std::vector<uint32_t> hash_tab(2 + nbuckets + nchains, 0);
        hash_tab[0] = nbuckets;
        hash_tab[1] = nchains;
        uint32_t* buckets = hash_tab.data() + 2;
        uint32_t* chains  = hash_tab.data() + 2 + nbuckets;
        for (uint32_t i = 1; i < nchains; i++) {
            uint32_t b = elf_sysv_hash(dynsyms[i].name.c_str()) % nbuckets;
            chains[i]  = buckets[b];
            buckets[b] = i;
        }
        memcpy(out_image.data() + msecs[mid_hash].file_off, hash_tab.data(), hash_tab.size() * sizeof(uint32_t));

        // .rela.dyn (GLOB_DAT + COPY + dynamic TPOFF64 + ET_DYN RELATIVE / R_X86_64_64)
        if (mid_reladyn != INVALID_U32) {
            std::vector<elf64::Rela> rdyn;
            rdyn.reserve(num_rela_dyn);
            for (const auto& gp : got_plans) {
                if (gp.kind == GotSlotPlan::DYNAMIC_GLOB_DAT) {
                    rdyn.push_back({got_base_vaddr + gp.slot_off,
                                    ((uint64_t)gp.dynsym_idx << 32) | R_X86_64_GLOB_DAT, 0});
                } else if (gp.kind == GotSlotPlan::DYNAMIC_GOTTPOFF) {
                    rdyn.push_back({got_base_vaddr + gp.slot_off,
                                    ((uint64_t)gp.dynsym_idx << 32) | R_X86_64_TPOFF64, 0});
                } else if (gp.needs_relative) {
                    uint64_t val = 0;
                    if (gp.kind == GotSlotPlan::STATIC_GLOBAL) {
                        const auto& g = sym_out.h_global_syms[gp.idx];
                        if (g.state == SYM_DYNAMIC && g.copy_vaddr != 0) val = g.copy_vaddr;
                        else if ((g.flags & GSYM_IS_IFUNC) && g.plt_vaddr != 0) val = g.plt_vaddr;
                        else val = g.resolved_vaddr;
                    } else if (gp.kind == GotSlotPlan::STATIC_LOCAL) {
                        const auto& s = idx_out.h_in_syms[gp.idx];
                        const auto& om = idx_out.h_objs[s.obj_idx];
                        val = idx_out.h_in_secs[om.sec_base + s.st_shndx_full].out_vaddr + s.st_value;
                    }
                    rdyn.push_back({got_base_vaddr + gp.slot_off, R_X86_64_RELATIVE, (int64_t)val});
                }
            }
            for (const auto& cp : copy_plans) {
                rdyn.push_back({dynbss_vaddr + cp.bss_off,
                                ((uint64_t)cp.dynsym_idx << 32) | R_X86_64_COPY, 0});
            }
            for (const auto& er : et_dyn_relas) {
                uint64_t P = idx_out.h_in_secs[er.target_in_sec_idx].out_vaddr + er.r_offset;
                if (er.is_relative) {
                    const auto& sym = idx_out.h_in_syms[er.in_sym_idx];
                    uint64_t S = 0;
                    if (sym.global_sym_idx < 0) {
                        const auto& om = idx_out.h_objs[sym.obj_idx];
                        S = idx_out.h_in_secs[om.sec_base + sym.st_shndx_full].out_vaddr + sym.st_value;
                    } else {
                        const auto& g = sym_out.h_global_syms[sym.global_sym_idx];
                        if (g.state == SYM_DYNAMIC && g.copy_vaddr != 0) S = g.copy_vaddr;
                        else if ((g.flags & GSYM_IS_IFUNC) && g.plt_vaddr != 0) S = g.plt_vaddr;
                        else S = g.resolved_vaddr;
                    }
                    rdyn.push_back({P, R_X86_64_RELATIVE, (int64_t)S + er.r_addend});
                } else {
                    rdyn.push_back({P, ((uint64_t)er.dynsym_idx << 32) | R_X86_64_64, er.r_addend});
                }
            }
            memcpy(out_image.data() + msecs[mid_reladyn].file_off, rdyn.data(), rdyn.size() * sizeof(elf64::Rela));
        }

        // .plt, .rela.plt, .got.plt
        uint8_t* gotplt_ptr = out_image.data() + msecs[mid_gotplt].file_off;
        write_le64(gotplt_ptr + 0,  dynamic_vaddr);
        write_le64(gotplt_ptr + 8,  0ULL);
        write_le64(gotplt_ptr + 16, 0ULL);

        if (num_rela_plt > 0) {
            uint8_t* plt_ptr = out_image.data() + msecs[mid_plt].file_off;
            // PLT[0]: pushq .got.plt[1](%rip); jmpq *.got.plt[2](%rip); nopl 0(%rax)
            int32_t d_push = (int32_t)((int64_t)(gotplt_base_vaddr + 8ULL)  - (int64_t)(plt_base_vaddr + 6ULL));
            int32_t d_jmp  = (int32_t)((int64_t)(gotplt_base_vaddr + 16ULL) - (int64_t)(plt_base_vaddr + 12ULL));
            plt_ptr[0] = 0xFF; plt_ptr[1] = 0x35; write_le32(plt_ptr + 2, (uint32_t)d_push);
            plt_ptr[6] = 0xFF; plt_ptr[7] = 0x25; write_le32(plt_ptr + 8, (uint32_t)d_jmp);
            plt_ptr[12] = 0x0F; plt_ptr[13] = 0x1F; plt_ptr[14] = 0x40; plt_ptr[15] = 0x00;

            std::vector<elf64::Rela> rplt(num_rela_plt);
            for (uint32_t k = 0; k < num_rela_plt; k++) {
                uint64_t entry_va = plt_base_vaddr + (1ULL + k) * 16ULL;
                uint64_t slot_va  = gotplt_base_vaddr + (3ULL + k) * 8ULL;
                uint8_t* ep       = plt_ptr + (1ULL + k) * 16ULL;

                int32_t d_slot = (int32_t)((int64_t)slot_va - (int64_t)(entry_va + 6ULL));
                int32_t d_plt0 = (int32_t)((int64_t)plt_base_vaddr - (int64_t)(entry_va + 16ULL));
                ep[0] = 0xFF; ep[1] = 0x25; write_le32(ep + 2, (uint32_t)d_slot);
                ep[6] = 0x68; write_le32(ep + 7, k);
                ep[11] = 0xE9; write_le32(ep + 12, (uint32_t)d_plt0);

                // Initial lazy binding target: PLT[1+k] + 6 (push $k)
                write_le64(gotplt_ptr + (3ULL + k) * 8ULL, entry_va + 6ULL);

                rplt[k].r_offset = slot_va;
                rplt[k].r_info   = ((uint64_t)plt_plans[k].dynsym_idx << 32) | R_X86_64_JUMP_SLOT;
                rplt[k].r_addend = 0;
            }
            memcpy(out_image.data() + msecs[mid_relaplt].file_off, rplt.data(), rplt.size() * sizeof(elf64::Rela));
        }

        // .dynamic
        std::vector<Elf64_Dyn> dyns;
        for (uint32_t off : needed_str_offs) dyns.push_back({DT_NEEDED, off});
        if (!req.soname.empty()) dyns.push_back({DT_SONAME, soname_str_off});
        if (!runpath_joined.empty()) {
            dyns.push_back({req.use_dt_rpath ? DT_RPATH : DT_RUNPATH, runpath_str_off});
        }
        if (msec_by_name.count(".init")) dyns.push_back({DT_INIT, msecs[msec_by_name[".init"]].vaddr});
        if (msec_by_name.count(".fini")) dyns.push_back({DT_FINI, msecs[msec_by_name[".fini"]].vaddr});
        if (msec_by_name.count(".preinit_array") && msecs[msec_by_name[".preinit_array"]].size > 0) {
            dyns.push_back({DT_PREINIT_ARRAY,   msecs[msec_by_name[".preinit_array"]].vaddr});
            dyns.push_back({DT_PREINIT_ARRAYSZ, msecs[msec_by_name[".preinit_array"]].size});
        }
        if (msec_by_name.count(".init_array") && msecs[msec_by_name[".init_array"]].size > 0) {
            dyns.push_back({DT_INIT_ARRAY,   msecs[msec_by_name[".init_array"]].vaddr});
            dyns.push_back({DT_INIT_ARRAYSZ, msecs[msec_by_name[".init_array"]].size});
        }
        if (msec_by_name.count(".fini_array") && msecs[msec_by_name[".fini_array"]].size > 0) {
            dyns.push_back({DT_FINI_ARRAY,   msecs[msec_by_name[".fini_array"]].vaddr});
            dyns.push_back({DT_FINI_ARRAYSZ, msecs[msec_by_name[".fini_array"]].size});
        }
        dyns.push_back({DT_HASH,     msecs[mid_hash].vaddr});
        dyns.push_back({DT_GNU_HASH, msecs[mid_gnuhash].vaddr});
        dyns.push_back({DT_STRTAB,   msecs[mid_dynstr].vaddr});
        dyns.push_back({DT_SYMTAB,   msecs[mid_dynsym].vaddr});
        dyns.push_back({DT_STRSZ,    msecs[mid_dynstr].size});
        dyns.push_back({DT_SYMENT,   sizeof(elf64::Sym)});
        if (!req.is_shared) dyns.push_back({DT_DEBUG, 0ULL});
        dyns.push_back({DT_PLTGOT, gotplt_base_vaddr});
        if (num_rela_plt > 0) {
            dyns.push_back({DT_PLTRELSZ, msecs[mid_relaplt].size});
            dyns.push_back({DT_PLTREL,   DT_RELA});
            dyns.push_back({DT_JMPREL,   msecs[mid_relaplt].vaddr});
        }
        if (num_rela_dyn > 0) {
            dyns.push_back({DT_RELA,    msecs[mid_reladyn].vaddr});
            dyns.push_back({DT_RELASZ,  msecs[mid_reladyn].size});
            dyns.push_back({DT_RELAENT, sizeof(elf64::Rela)});
        }
        if (has_textrel) {
            dyns.push_back({DT_TEXTREL, 0ULL});
            dyns.push_back({DT_FLAGS,   DF_TEXTREL});
        }
        dyns.push_back({DT_NULL, 0ULL});
        memcpy(out_image.data() + msecs[mid_dynamic].file_off, dyns.data(), dyns.size() * sizeof(Elf64_Dyn));
    }

    // 2. Write static .iplt and .rela.iplt (for static glibc IFUNC support)
    if (num_rela_iplt > 0) {
        uint8_t* iplt_ptr = out_image.data() + msecs[mid_iplt].file_off;
        std::vector<elf64::Rela> riplt(num_rela_iplt);
        for (size_t k = 0; k < ifunc_plans.size(); k++) {
            const auto& ip = ifunc_plans[k];
            uint64_t entry_va = iplt_base_vaddr + ip.iplt_off;
            uint64_t slot_va  = got_base_vaddr + ip.got_slot_off;
            uint8_t* ep       = iplt_ptr + ip.iplt_off;
            int32_t d_slot = (int32_t)((int64_t)slot_va - (int64_t)(entry_va + 6ULL));
            ep[0] = 0xFF; ep[1] = 0x25; write_le32(ep + 2, (uint32_t)d_slot);
            memset(ep + 6, 0x90, 10);

            riplt[k].r_offset = slot_va;
            riplt[k].r_info   = R_X86_64_IRELATIVE;
            riplt[k].r_addend = (int64_t)sym_out.h_global_syms[ip.gid].resolved_vaddr;
        }
        memcpy(out_image.data() + msecs[mid_relaiplt].file_off, riplt.data(), riplt.size() * sizeof(elf64::Rela));
    }

    // 3. Populate static .got slots (static addresses, copy_vaddr, static GOTTPOFF negative offsets!)
    if (mid_got != INVALID_U32) {
        uint8_t* got_ptr = out_image.data() + msecs[mid_got].file_off;
        for (const auto& gp : got_plans) {
            uint64_t val = 0;
            switch (gp.kind) {
                case GotSlotPlan::STATIC_GLOBAL: {
                    const auto& g = sym_out.h_global_syms[gp.idx];
                    if (g.state == SYM_WEAK_UNDEF) val = 0;
                    else if (g.state == SYM_DYNAMIC && g.copy_vaddr != 0) val = g.copy_vaddr;
                    else if ((g.flags & GSYM_IS_IFUNC) && g.plt_vaddr != 0) val = g.plt_vaddr;
                    else val = g.resolved_vaddr;
                    break;
                }
                case GotSlotPlan::STATIC_LOCAL: {
                    const auto& s = idx_out.h_in_syms[gp.idx];
                    if (s.st_shndx_full == SHN_ABS) val = s.st_value;
                    else if (s.st_shndx_full != elf64::SHN_UNDEF) {
                        const auto& om = idx_out.h_objs[s.obj_idx];
                        val = idx_out.h_in_secs[om.sec_base + s.st_shndx_full].out_vaddr + s.st_value;
                    }
                    break;
                }
                case GotSlotPlan::STATIC_GOTTPOFF_GLOBAL: {
                    const auto& g = sym_out.h_global_syms[gp.idx];
                    int64_t tpoff = (int64_t)(g.resolved_vaddr - tls_vaddr) - (int64_t)tls_block_size;
                    val = (uint64_t)tpoff;
                    break;
                }
                case GotSlotPlan::STATIC_GOTTPOFF_LOCAL: {
                    const auto& s = idx_out.h_in_syms[gp.idx];
                    const auto& om = idx_out.h_objs[s.obj_idx];
                    uint64_t sva = idx_out.h_in_secs[om.sec_base + s.st_shndx_full].out_vaddr + s.st_value;
                    int64_t tpoff = (int64_t)(sva - tls_vaddr) - (int64_t)tls_block_size;
                    val = (uint64_t)tpoff;
                    break;
                }
                case GotSlotPlan::DYNAMIC_GLOB_DAT:
                case GotSlotPlan::DYNAMIC_GOTTPOFF:
                case GotSlotPlan::IFUNC_IGOT:
                    val = 0; // filled at runtime by ld-linux or __libc_start_main
                    break;
            }
            write_le64(got_ptr + gp.slot_off, val);
        }
    }

    // 4. Write Program Headers
    std::vector<Elf64_Phdr> phdrs;
    phdrs.reserve(num_phdrs);

    // PT_PHDR
    phdrs.push_back({PT_PHDR, PF_R, phoff, base_vaddr + phoff, base_vaddr + phoff,
                     (uint64_t)num_phdrs * sizeof(Elf64_Phdr),
                     (uint64_t)num_phdrs * sizeof(Elf64_Phdr), 8});
    // PT_INTERP
    if (has_interp && mid_interp != INVALID_U32) {
        const auto& ms = msecs[mid_interp];
        phdrs.push_back({PT_INTERP, PF_R, ms.file_off, ms.vaddr, ms.vaddr, ms.size, ms.size, 1});
    }
    // PT_LOAD Seg 0 (R)
    phdrs.push_back({PT_LOAD, PF_R, seg0_file_off, seg0_vaddr, seg0_vaddr, seg0_filesz, seg0_filesz, PAGE_SIZE});
    // PT_LOAD Seg 1 (R E)
    if (has_rx) {
        phdrs.push_back({PT_LOAD, PF_R | PF_X, seg1_file_off, seg1_vaddr, seg1_vaddr,
                         seg1_filesz, seg1_filesz, PAGE_SIZE});
    }
    // PT_LOAD Seg 2 (R)
    if (has_ro_data) {
        phdrs.push_back({PT_LOAD, PF_R, seg2_file_off, seg2_vaddr, seg2_vaddr,
                         seg2_filesz, seg2_filesz, PAGE_SIZE});
    }
    // PT_LOAD Seg 3 (R W)
    if (has_rw) {
        phdrs.push_back({PT_LOAD, PF_R | PF_W, seg3_file_off, seg3_vaddr, seg3_vaddr,
                         seg3_filesz, seg3_memsz, PAGE_SIZE});
    }
    // PT_DYNAMIC
    if (is_dynamic) {
        const auto& ms = msecs[mid_dynamic];
        phdrs.push_back({PT_DYNAMIC, PF_R | PF_W, ms.file_off, ms.vaddr, ms.vaddr, ms.size, ms.size, 8});
    }
    // PT_TLS
    if (has_tls) {
        phdrs.push_back({PT_TLS, PF_R, tls_file_off, tls_vaddr, tls_vaddr, tls_filesz, tls_memsz, tls_align});
    }
    // PT_GNU_STACK (RW non-executable)
    phdrs.push_back({PT_GNU_STACK, PF_R | PF_W, 0, 0, 0, 0, 0, 16});

    memcpy(out_image.data() + phoff, phdrs.data(), phdrs.size() * sizeof(Elf64_Phdr));

    // 5. Append optional .symtab + .strtab, then .shstrtab + Section Headers
    const bool emit_symtab_now = req.emit_symtab && !req.strip_all;
    std::vector<elf64::Sym> out_symtab;
    std::string out_strtab;
    uint32_t symtab_first_global = 1;
    uint64_t symtab_file_off = 0, strtab_file_off = 0;

    if (emit_symtab_now) {
        out_strtab.push_back('\0');
        auto add_str = [&](const std::string& s) -> uint32_t {
            uint32_t off = (uint32_t)out_strtab.size();
            out_strtab.append(s);
            out_strtab.push_back('\0');
            return off;
        };

        out_symtab.reserve(sym_out.num_global_syms + 256);
        out_symtab.push_back(elf64::Sym{}); // STN_UNDEF = 0

        // Local symbols (STB_LOCAL): STT_FILE + defined local symbols from live SHF_ALLOC sections
        for (uint32_t i = 0; i < idx_out.total_syms; i++) {
            const auto& s = idx_out.h_in_syms[i];
            if (s.st_bind != elf64::STB_LOCAL || s.sym_idx == 0) continue;
            if (s.st_type == elf64::STT_SECTION || s.name_len == 0) continue;

            std::string nm = str_reader.sym_name(idx_out.h_objs, s.obj_idx, s.name_off, s.name_len);
            if (nm.empty()) continue;

            if (s.st_type == STT_FILE) {
                elf64::Sym es{};
                es.st_name  = add_str(nm);
                es.st_info  = (uint8_t)((elf64::STB_LOCAL << 4) | STT_FILE);
                es.st_other = STV_DEFAULT;
                es.st_shndx = SHN_ABS;
                es.st_value = 0;
                es.st_size  = 0;
                out_symtab.push_back(es);
                continue;
            }

            // Skip assembler temporary labels (.L*)
            if (nm.size() >= 2 && nm[0] == '.' && nm[1] == 'L') continue;

            uint16_t shndx = 0;
            uint64_t val   = 0;
            if (s.st_shndx_full == SHN_ABS) {
                shndx = SHN_ABS;
                val   = s.st_value;
            } else if (s.st_shndx_full != elf64::SHN_UNDEF) {
                const auto& om = idx_out.h_objs[s.obj_idx];
                if (s.st_shndx_full >= om.num_secs) continue;
                uint32_t flat = om.sec_base + s.st_shndx_full;
                if (!sec_live[flat]) continue;
                const auto& dsec = idx_out.h_in_secs[flat];
                if (dsec.merged_sec_idx == INVALID_U32) continue;
                shndx = (uint16_t)mid_to_shndx[dsec.merged_sec_idx];
                bool is_tls = (s.st_type == elf64::STT_TLS) || ((dsec.sh_flags & elf64::SHF_TLS) != 0);
                val = is_tls ? (dsec.out_vaddr + s.st_value - tls_vaddr) : (dsec.out_vaddr + s.st_value);
            } else {
                continue;
            }

            elf64::Sym es{};
            es.st_name  = add_str(nm);
            es.st_info  = (uint8_t)((elf64::STB_LOCAL << 4) | (s.st_type & 0xFu));
            es.st_other = s.st_other;
            es.st_shndx = shndx;
            es.st_value = val;
            es.st_size  = s.st_size;
            out_symtab.push_back(es);
        }

        // Demote STV_HIDDEN / STV_INTERNAL defined global symbols to STB_LOCAL in .symtab!
        uint16_t bss_shndx = msec_by_name.count(".bss") ? (uint16_t)mid_to_shndx[msec_by_name[".bss"]] : SHN_ABS;
        for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
            const auto& g = sym_out.h_global_syms[gid];
            uint8_t vis = g.st_other & 3u;
            if (vis != STV_HIDDEN && vis != STV_INTERNAL) continue;
            const std::string& nm = gsym_names[gid];
            if (nm.empty()) continue;

            elf64::Sym es{};
            if (g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF) {
                if (g.is_abs) {
                    es.st_shndx = SHN_ABS;
                    es.st_value = g.resolved_vaddr;
                } else if (g.def_in_sec_idx < idx_out.total_secs) {
                    const auto& dsec = idx_out.h_in_secs[g.def_in_sec_idx];
                    if (dsec.merged_sec_idx == INVALID_U32) continue;
                    es.st_shndx = (uint16_t)mid_to_shndx[dsec.merged_sec_idx];
                    es.st_value = (g.flags & GSYM_IS_TLS) ? (g.resolved_vaddr - tls_vaddr) : g.resolved_vaddr;
                } else {
                    continue;
                }
                es.st_size = g.st_size;
                es.st_info = (uint8_t)((elf64::STB_LOCAL << 4) | (g.st_type & 0xFu));
            } else if (g.state == SYM_COMMON) {
                es.st_shndx = bss_shndx;
                es.st_value = g.resolved_vaddr;
                es.st_size  = g.st_size;
                es.st_info  = (uint8_t)((elf64::STB_LOCAL << 4) | elf64::STT_OBJECT);
            } else {
                continue;
            }
            es.st_name  = add_str(nm);
            es.st_other = vis;
            out_symtab.push_back(es);
        }

        symtab_first_global = (uint32_t)out_symtab.size();

        // Global symbols (STB_GLOBAL / STB_WEAK, excluding STV_HIDDEN / STV_INTERNAL already emitted above)
        for (uint32_t gid = 0; gid < sym_out.num_global_syms; gid++) {
            const auto& g = sym_out.h_global_syms[gid];
            uint8_t vis = g.st_other & 3u;
            if ((vis == STV_HIDDEN || vis == STV_INTERNAL) &&
                (g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF || g.state == SYM_COMMON)) {
                continue;
            }
            const std::string& nm = gsym_names[gid];
            if (nm.empty()) continue;

            uint8_t bind = (g.st_bind == elf64::STB_WEAK) ? elf64::STB_WEAK : elf64::STB_GLOBAL;
            elf64::Sym es{};
            if (g.state == SYM_STRONG_DEF || g.state == SYM_WEAK_DEF) {
                if (g.is_abs) {
                    es.st_shndx = SHN_ABS;
                    es.st_value = g.resolved_vaddr;
                } else if (g.def_in_sec_idx < idx_out.total_secs) {
                    const auto& dsec = idx_out.h_in_secs[g.def_in_sec_idx];
                    if (dsec.merged_sec_idx == INVALID_U32) continue;
                    es.st_shndx = (uint16_t)mid_to_shndx[dsec.merged_sec_idx];
                    es.st_value = (g.flags & GSYM_IS_TLS) ? (g.resolved_vaddr - tls_vaddr) : g.resolved_vaddr;
                } else {
                    continue;
                }
                es.st_size = g.st_size;
                es.st_info = (uint8_t)((bind << 4) | (g.st_type & 0xFu));
            } else if (g.state == SYM_COMMON) {
                es.st_shndx = bss_shndx;
                es.st_value = g.resolved_vaddr;
                es.st_size  = g.st_size;
                es.st_info  = (uint8_t)((bind << 4) | elf64::STT_OBJECT);
            } else if (g.state == SYM_SYNTHETIC) {
                es.st_shndx = SHN_ABS;
                es.st_value = g.resolved_vaddr;
                es.st_size  = 0;
                es.st_info  = (uint8_t)((elf64::STB_GLOBAL << 4) | elf64::STT_NOTYPE);
            } else if (g.state == SYM_DYNAMIC) {
                if (g.copy_vaddr != 0) {
                    es.st_shndx = (uint16_t)shndx_dynbss;
                    es.st_value = g.copy_vaddr;
                    es.st_size  = g.st_size;
                    es.st_info  = (uint8_t)((bind << 4) | (g.st_type & 0xFu));
                } else if (g.plt_vaddr != 0 && (g.flags & GSYM_ADDR_TAKEN) && !is_et_dyn) {
                    es.st_shndx = elf64::SHN_UNDEF;
                    es.st_value = g.plt_vaddr;
                    es.st_size  = 0;
                    es.st_info  = (uint8_t)((bind << 4) | elf64::STT_FUNC);
                } else {
                    continue;
                }
            } else {
                continue;
            }

            es.st_name  = add_str(nm);
            es.st_other = vis;
            out_symtab.push_back(es);
        }

        symtab_file_off = align_up(out_image.size(), 8ULL);
        out_image.resize((size_t)symtab_file_off, 0);
        const uint8_t* sym_bytes = reinterpret_cast<const uint8_t*>(out_symtab.data());
        out_image.insert(out_image.end(), sym_bytes, sym_bytes + out_symtab.size() * sizeof(elf64::Sym));

        strtab_file_off = out_image.size();
        out_image.insert(out_image.end(), out_strtab.begin(), out_strtab.end());
    }

    std::string shstrtab;
    shstrtab.push_back('\0');
    auto add_shstr = [&](const std::string& s) -> uint32_t {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(s);
        shstrtab.push_back('\0');
        return off;
    };

    const size_t extra_shdrs = emit_symtab_now ? 3u : 1u;
    std::vector<elf64::Shdr> shdrs(1 + ordered_mids.size() + extra_shdrs);
    memset(shdrs.data(), 0, shdrs.size() * sizeof(elf64::Shdr));

    uint32_t shndx_dynsym = (mid_dynsym != INVALID_U32) ? mid_to_shndx[mid_dynsym] : 0u;
    uint32_t shndx_dynstr = (mid_dynstr != INVALID_U32) ? mid_to_shndx[mid_dynstr] : 0u;
    uint32_t shndx_gotplt = (mid_gotplt != INVALID_U32) ? mid_to_shndx[mid_gotplt] : 0u;

    for (size_t i = 0; i < ordered_mids.size(); i++) {
        uint32_t mid = ordered_mids[i];
        const auto& ms = msecs[mid];
        auto& sh = shdrs[i + 1];
        sh.sh_name      = add_shstr(ms.name);
        sh.sh_type      = ms.sh_type;
        sh.sh_flags     = ms.sh_flags;
        sh.sh_addr      = ms.vaddr;
        sh.sh_offset    = ms.file_off;
        sh.sh_size      = ms.size;
        sh.sh_addralign = ms.align;
        sh.sh_entsize   = ms.sh_entsize;
        if (mid == mid_dynsym) {
            sh.sh_link = shndx_dynstr;
            sh.sh_info = 1; // first global symbol
        } else if (mid == mid_gnuhash) {
            sh.sh_link = shndx_dynsym;
        } else if (mid == mid_hash) {
            sh.sh_link = shndx_dynsym;
        } else if (mid == mid_dynamic) {
            sh.sh_link = shndx_dynstr;
        } else if (mid == mid_reladyn) {
            sh.sh_link = shndx_dynsym;
        } else if (mid == mid_relaplt) {
            sh.sh_link = shndx_dynsym;
            sh.sh_info = shndx_gotplt;
        }
    }

    uint32_t next_shndx = (uint32_t)(1 + ordered_mids.size());
    if (emit_symtab_now) {
        uint32_t symtab_shndx = next_shndx++;
        uint32_t strtab_shndx = next_shndx++;
        shdrs[symtab_shndx].sh_name      = add_shstr(".symtab");
        shdrs[symtab_shndx].sh_type      = elf64::SHT_SYMTAB;
        shdrs[symtab_shndx].sh_offset    = symtab_file_off;
        shdrs[symtab_shndx].sh_size      = out_symtab.size() * sizeof(elf64::Sym);
        shdrs[symtab_shndx].sh_link      = strtab_shndx;
        shdrs[symtab_shndx].sh_info      = symtab_first_global;
        shdrs[symtab_shndx].sh_addralign = 8;
        shdrs[symtab_shndx].sh_entsize   = sizeof(elf64::Sym);

        shdrs[strtab_shndx].sh_name      = add_shstr(".strtab");
        shdrs[strtab_shndx].sh_type      = elf64::SHT_STRTAB;
        shdrs[strtab_shndx].sh_offset    = strtab_file_off;
        shdrs[strtab_shndx].sh_size      = out_strtab.size();
        shdrs[strtab_shndx].sh_addralign = 1;
    }

    uint32_t shstr_shndx = next_shndx;
    shdrs[shstr_shndx].sh_name      = add_shstr(".shstrtab");
    shdrs[shstr_shndx].sh_type      = elf64::SHT_STRTAB;
    shdrs[shstr_shndx].sh_addralign = 1;

    uint64_t shstr_off = out_image.size();
    out_image.insert(out_image.end(), shstrtab.begin(), shstrtab.end());
    shdrs[shstr_shndx].sh_offset = shstr_off;
    shdrs[shstr_shndx].sh_size   = shstrtab.size();

    uint64_t shoff = align_up(out_image.size(), 8ULL);
    out_image.resize((size_t)shoff, 0);
    const uint8_t* sh_bytes = reinterpret_cast<const uint8_t*>(shdrs.data());
    out_image.insert(out_image.end(), sh_bytes, sh_bytes + shdrs.size() * sizeof(elf64::Shdr));

    // 6. Write ELF64 Header (Ehdr)
    elf64::Ehdr eh{};
    eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2; // ELFCLASS64
    eh.e_ident[5] = 1; // ELFDATA2LSB
    eh.e_ident[6] = 1; // EV_CURRENT
    eh.e_type      = is_et_dyn ? ET_DYN : ET_EXEC;
    eh.e_machine   = elf64::EM_X86_64;
    eh.e_version   = 1;
    eh.e_entry     = res.entry_vaddr;
    eh.e_phoff     = phoff;
    eh.e_shoff     = shoff;
    eh.e_ehsize    = sizeof(elf64::Ehdr);
    eh.e_phentsize = sizeof(Elf64_Phdr);
    eh.e_phnum     = (uint16_t)phdrs.size();
    eh.e_shentsize = sizeof(elf64::Shdr);
    eh.e_shnum     = (uint16_t)shdrs.size();
    eh.e_shstrndx  = (uint16_t)shstr_shndx;
    memcpy(out_image.data(), &eh, sizeof(eh));

    // 7. Write executable / shared library file to disk with mode 0755
    std::string werr;
    if (!write_file_with_mode(req.output_path, out_image.data(), out_image.size(), 0755, werr)) {
        res.diagnostics.push_back({GpuLinkDiag::ERROR, werr, req.output_path, "", 0, ""});
        res.stats.ms_write_file = elapsed_ms(tw);
        res.stats.ms_total      = elapsed_ms(t_total);
        return false;
    }

    res.stats.output_bytes  = out_image.size();
    res.stats.ms_write_file = elapsed_ms(tw);
    res.stats.ms_total      = elapsed_ms(t_total);
    res.ok                  = true;
    if (getenv("GPUCC_TRACE")) {
        const auto& s = res.stats;
        fprintf(stderr, "[TRACE-ULD] mode=%s objs=%u secs=%u relocs=%u | load=%.2f up=%.2f idx=%.2f sym=%.2f lay=%.2f patch=%.2f wr=%.2f | tot=%.2fms\n",
                use_fast_host ? "host_fast" : "gpu_82sm",
                s.num_input_objs, s.num_input_sections, s.num_relocs_patched,
                s.ms_load_inputs, s.ms_gpu_upload, s.ms_gpu_index, s.ms_gpu_sym_resolve,
                s.ms_layout, s.ms_gpu_scatter_reloc, s.ms_write_file, s.ms_total);
        fflush(stderr);
    }
    return true;
}

} // namespace gpu_linker
