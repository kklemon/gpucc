#include "backend/dwarf/dwarf_builder.hpp"
#include "core/dwarf_defs.hpp"
#include "core/elf_format.hpp"
#include "core/x86_defs.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gpucc::dwarf {
namespace {

using namespace dwarf4;

inline uint64_t align_up64(uint64_t v, uint64_t al) {
    if (al <= 1) return v;
    return (v + al - 1ULL) & ~(al - 1ULL);
}

// ============================================================
// Fast Wave-Shared Source-Map & Newline Index Resolver
// ============================================================
struct ResolvedLoc {
    bool        valid = false;
    std::string file;
    uint32_t    line  = 0;
    uint32_t    col   = 0;
};

static void index_newlines_fast(const char* buf, uint32_t start, uint32_t len, std::vector<uint32_t>& out_nl) {
    out_nl.clear();
    if (!buf || len == 0) return;
    out_nl.reserve(len / 40u + 8u);
    const char* p = buf + start;
    const char* end = p + len;
    while (p < end) {
        const void* hit = std::memchr(p, '\n', (size_t)(end - p));
        if (!hit) break;
        const char* hp = static_cast<const char*>(hit);
        out_nl.push_back((uint32_t)(hp - buf));
        p = hp + 1;
    }
}

struct WaveSourceResolver {
    const WaveDebugSnapshot&   wave;
    const PpSourceMapSnapshot* smap = nullptr;
    const GpuVfs*              vfs  = nullptr;

    // Pre-indexed absolute newline offsets (100% read-only after construction -> lock-free across threads!)
    std::vector<uint32_t> wave_nl;
    std::vector<uint32_t> pch_nl;
    std::unordered_map<int32_t, std::vector<uint32_t>> vfs_file_nl;

    WaveSourceResolver(const WaveDebugSnapshot& w, const PpSourceMapSnapshot* s, const GpuVfs* v)
        : wave(w), smap(s), vfs(v)
    {
        if (!wave.wave_src.empty() && (!smap || !vfs)) {
            index_newlines_fast(wave.wave_src.data(), 0u, (uint32_t)wave.wave_src.size(), wave_nl);
        }
        if (!wave.pch_src.empty()) {
            index_newlines_fast(wave.pch_src.data(), 0u, (uint32_t)wave.pch_src.size(), pch_nl);
        }
        if (smap && vfs && vfs->d_files && vfs->d_data && vfs->num_files > 0) {
            std::unordered_set<int32_t> needed_fids;
            needed_fids.reserve(64);
            for (const auto& c : smap->flat_chunks) {
                int32_t fid = c.file_id;
                if (fid < 0 || (uint32_t)fid >= vfs->num_files) {
                    fid = find_vfs_file_for_offset(c.src_off);
                }
                if (fid >= 0 && (uint32_t)fid < vfs->num_files) {
                    needed_fids.insert(fid);
                }
            }
            for (int32_t fid : needed_fids) {
                const VfsFileEntry& fe = vfs->d_files[(size_t)fid];
                uint32_t fstart = fe.data_off;
                uint32_t fend   = fe.data_off + fe.data_len;
                if (fend > vfs->data_size) fend = vfs->data_size;
                if (fstart < fend) {
                    auto& nl = vfs_file_nl[fid];
                    index_newlines_fast(vfs->d_data, fstart, fend - fstart, nl);
                }
            }
        }
    }

    int32_t find_vfs_file_for_offset(uint32_t off) const {
        if (!vfs || !vfs->d_files || vfs->num_files == 0) return -1;
        uint32_t l = 0, r = vfs->num_files;
        while (l < r) {
            uint32_t m = (l + r) >> 1;
            if (vfs->d_files[m].data_off + vfs->d_files[m].data_len <= off) l = m + 1;
            else r = m;
        }
        if (l < vfs->num_files &&
            off >= vfs->d_files[l].data_off &&
            off <= vfs->d_files[l].data_off + vfs->d_files[l].data_len) {
            return (int32_t)l;
        }
        for (uint32_t i = 0; i < vfs->num_files; i++) {
            if (off >= vfs->d_files[i].data_off &&
                off <= vfs->d_files[i].data_off + vfs->d_files[i].data_len) {
                return (int32_t)i;
            }
        }
        return -1;
    }

    std::string resolve_display_file(int32_t fid, const std::string& fallback) const {
        if (fid >= 0 && vfs && vfs->d_files && vfs->d_paths && (uint32_t)fid < vfs->num_files) {
            const VfsFileEntry& fe = vfs->d_files[(size_t)fid];
            if (fe.path_off <= vfs->paths_size && fe.path_len <= vfs->paths_size - fe.path_off) {
                return std::string(vfs->d_paths + fe.path_off, fe.path_len);
            }
        } else if (fid <= -2 && smap) {
            uint32_t vid = (uint32_t)(-(fid + 2));
            if (vid < smap->vfiles.size()) {
                const PpVFileEntry& vf = smap->vfiles[vid];
                if (vf.off <= smap->vfile_text.size() && vf.len <= smap->vfile_text.size() - vf.off) {
                    return std::string(smap->vfile_text.data() + vf.off, vf.len);
                }
            }
        }
        return fallback.empty() ? std::string("<input>") : fallback;
    }

    static uint32_t count_nl_in_vec(const std::vector<uint32_t>& nl, uint32_t a, uint32_t b) {
        if (a >= b || nl.empty()) return 0u;
        auto it1 = std::lower_bound(nl.begin(), nl.end(), a);
        auto it2 = std::lower_bound(it1, nl.end(), b);
        return (uint32_t)(it2 - it1);
    }

    static uint32_t col_from_nl_vec(const std::vector<uint32_t>& nl, uint32_t base, uint32_t pos) {
        if (pos <= base) return 1u;
        auto it = std::lower_bound(nl.begin(), nl.end(), pos);
        uint32_t line_start = base;
        if (it != nl.begin()) {
            uint32_t prev_nl = *(it - 1);
            if (prev_nl + 1u > line_start) line_start = prev_nl + 1u;
        }
        return (pos - line_start) + 1u;
    }

    static uint32_t map_out_nl_to_phys_nl(
        const char* data, uint32_t src_off, uint32_t src_len, uint32_t target_out_nl)
    {
        uint32_t p = src_off;
        uint32_t end = src_off + src_len;
        uint32_t cur_out = 0;
        uint32_t cur_phys = 0;
        while (p < end && cur_out < target_out_nl) {
            char c = data[p];
            if (c == '\\') {
                if (p + 1u < end && data[p + 1u] == '\n') { cur_phys++; p += 2u; continue; }
                if (p + 2u < end && data[p + 1u] == '\r' && data[p + 2u] == '\n') { cur_phys++; p += 3u; continue; }
            }
            if (c == '\n') { cur_phys++; cur_out++; }
            p++;
        }
        return cur_phys;
    }

    ResolvedLoc resolve(const TuDebugSnapshot& tu, uint32_t tagged_pp_off, int8_t /*tu_pch_id*/) const {
        ResolvedLoc out;
        uint32_t loc_no_prol = tagged_pp_off & ~DBG_LOC_PROLOGUE_END;
        if (loc_no_prol == 0u) return out;

        const bool is_pch = (loc_no_prol & DBG_LOC_PCH_BIT) != 0u;
        const uint32_t pp_off = loc_no_prol & DBG_LOC_OFF_MASK;
        const std::string fallback_file = tu.primary_file.empty() ? std::string("<input>") : tu.primary_file;

        if (is_pch) {
            out.valid = true;
            out.file  = "<pch>";
            if (!wave.pch_src.empty()) {
                uint32_t clamped = (pp_off <= wave.pch_src.size()) ? pp_off : (uint32_t)wave.pch_src.size();
                out.line = 1u + count_nl_in_vec(pch_nl, 0u, clamped);
                out.col  = col_from_nl_vec(pch_nl, 0u, clamped);
            } else {
                out.line = 1u;
                out.col  = 1u;
            }
            return out;
        }

        // Primary path: PpSourceMapSnapshot + host GpuVfs
        if (smap && vfs && vfs->d_files && vfs->d_data &&
            tu.tu_id < smap->num_tus && !smap->flat_chunks.empty() &&
            tu.tu_id + 1u < smap->tu_coff.size())
        {
            uint32_t cs = smap->tu_coff[tu.tu_id];
            uint32_t ce = smap->tu_coff[tu.tu_id + 1u];
            if (ce > smap->total_chunks) ce = smap->total_chunks;
            if (cs < ce && ce < smap->cout_off.size()) {
                uint32_t cid = cs;
                bool at_eof_clamp = false;
                if (pp_off >= smap->cout_off[ce]) {
                    cid = ce - 1u;
                    at_eof_clamp = true;
                } else if (pp_off <= smap->cout_off[cs]) {
                    cid = cs;
                } else {
                    uint32_t lo = cs, hi = ce;
                    while (lo + 1u < hi) {
                        uint32_t mid = (lo + hi) >> 1;
                        if (smap->cout_off[mid] <= pp_off) lo = mid;
                        else hi = mid;
                    }
                    cid = lo;
                }

                if ((smap->flat_chunks[cid].flags & (CHK_TU_END | CHK_CONT_PREV)) != 0u ||
                    smap->flat_chunks[cid].src_len == 0u)
                {
                    at_eof_clamp = true;
                    bool found_real = false;
                    for (uint32_t k = cid; k > cs; ) {
                        k--;
                        const PpChunk& pc = smap->flat_chunks[k];
                        if (!(pc.flags & (CHK_TU_END | CHK_TMPL_BLOB | CHK_CONT_PREV)) && pc.src_len > 0u) {
                            cid = k;
                            found_real = true;
                            break;
                        }
                    }
                    if (!found_real) {
                        out.valid = true;
                        out.file  = resolve_display_file(smap->flat_chunks[cid].file_id, fallback_file);
                        out.line  = 1u;
                        out.col   = 1u;
                        return out;
                    }
                }

                const PpChunk& c = smap->flat_chunks[cid];
                out.valid = true;
                out.file  = resolve_display_file(c.file_id, fallback_file);
                int32_t phys_fid = (c.file_id >= 0 && (uint32_t)c.file_id < vfs->num_files)
                                       ? c.file_id
                                       : find_vfs_file_for_offset(c.src_off);
                uint32_t c_out_s = smap->cout_off[cid];
                uint32_t c_out_l = (cid < smap->cout_len.size()) ? smap->cout_len[cid] : 0u;
                uint32_t rel = at_eof_clamp ? c_out_l : ((pp_off >= c_out_s) ? (pp_off - c_out_s) : 0u);

                if ((c.flags & CHK_RAW_COPY_SAFE) != 0u && phys_fid >= 0) {
                    const VfsFileEntry& fe = vfs->d_files[(size_t)phys_fid];
                    uint32_t rclamp = (rel <= c.src_len) ? rel : c.src_len;
                    if (at_eof_clamp && rclamp > 0u &&
                        c.src_off + rclamp - 1u < vfs->data_size &&
                        vfs->d_data[c.src_off + rclamp - 1u] == '\n') {
                        rclamp--;
                    }
                    uint32_t vfs_pos = c.src_off + rclamp;
                    if (vfs_pos > vfs->data_size) vfs_pos = vfs->data_size;
                    auto it = vfs_file_nl.find(phys_fid);
                    if (it != vfs_file_nl.end()) {
                        out.line = c.line_start + count_nl_in_vec(it->second, c.src_off, vfs_pos);
                        out.col  = col_from_nl_vec(it->second, fe.data_off, vfs_pos);
                    } else {
                        uint32_t nl = 0;
                        for (uint32_t p = c.src_off; p < vfs_pos; p++) if (vfs->d_data[p] == '\n') nl++;
                        out.line = c.line_start + nl;
                        out.col  = 1u;
                    }
                    return out;
                } else if (phys_fid >= 0) {
                    const VfsFileEntry& fe = vfs->d_files[(size_t)phys_fid];
                    uint32_t fend = fe.data_off + fe.data_len;
                    if (fend > vfs->data_size) fend = vfs->data_size;
                    if (at_eof_clamp || wave.wave_src.empty()) {
                        uint32_t vfs_pos = c.src_off + c.src_len;
                        if (vfs_pos > fend) vfs_pos = fend;
                        if (vfs_pos > c.src_off && vfs->d_data[vfs_pos - 1u] == '\n') vfs_pos--;
                        auto it = vfs_file_nl.find(phys_fid);
                        if (it != vfs_file_nl.end()) {
                            out.line = c.line_start + count_nl_in_vec(it->second, c.src_off, vfs_pos);
                            out.col  = col_from_nl_vec(it->second, fe.data_off, vfs_pos);
                        } else {
                            out.line = c.line_start;
                            out.col  = 1u;
                        }
                        return out;
                    }
                    uint32_t out_s = c_out_s;
                    uint32_t out_e = c_out_s + c_out_l;
                    if (out_e > wave.wave_src.size()) out_e = (uint32_t)wave.wave_src.size();
                    if (out_s > out_e) out_s = out_e;
                    uint32_t clamped_pp = (pp_off < out_e) ? pp_off : out_e;
                    uint32_t nl_in_out = 0;
                    uint32_t pp_line_s = out_s;
                    for (uint32_t p = out_s; p < clamped_pp; p++) {
                        if (wave.wave_src[p] == '\n') {
                            nl_in_out++;
                            pp_line_s = p + 1u;
                        }
                    }
                    uint32_t body_out_e = (out_e > out_s && wave.wave_src[out_e - 1u] == '\n') ? (out_e - 1u) : out_e;
                    uint32_t total_out_nl = nl_in_out;
                    for (uint32_t p = clamped_pp; p < body_out_e; p++) {
                        if (wave.wave_src[p] == '\n') total_out_nl++;
                    }
                    uint32_t raw_c_end = c.src_off + c.src_len;
                    if (raw_c_end > fend) raw_c_end = fend;
                    uint32_t total_raw_nl = 0;
                    auto it = vfs_file_nl.find(phys_fid);
                    if (it != vfs_file_nl.end()) {
                        total_raw_nl = count_nl_in_vec(it->second, c.src_off, raw_c_end);
                    }
                    uint32_t phys_nl = (total_out_nl < total_raw_nl)
                                           ? map_out_nl_to_phys_nl(vfs->d_data, c.src_off, raw_c_end - c.src_off, nl_in_out)
                                           : nl_in_out;
                    out.line = c.line_start + phys_nl;
                    out.col  = (clamped_pp - pp_line_s) + 1u;
                    return out;
                } else {
                    out.line = c.line_start ? c.line_start : 1u;
                    out.col  = 1u;
                    return out;
                }
            }
        }

        // Fallback path (no pp_smap or no host VFS): count newlines in wave.wave_src from tu.pp_off
        out.valid = true;
        out.file  = fallback_file;
        if (!wave.wave_src.empty()) {
            uint32_t base = (tu.pp_off <= wave.wave_src.size()) ? tu.pp_off : 0u;
            uint32_t pos  = (pp_off <= wave.wave_src.size()) ? pp_off : (uint32_t)wave.wave_src.size();
            if (pos < base) pos = base;
            if (!wave_nl.empty()) {
                out.line = 1u + count_nl_in_vec(wave_nl, base, pos);
                out.col  = col_from_nl_vec(wave_nl, base, pos);
            } else {
                uint32_t nl = 0;
                uint32_t ls = base;
                for (uint32_t p = base; p < pos; p++) {
                    if (wave.wave_src[p] == '\n') { nl++; ls = p + 1u; }
                }
                out.line = 1u + nl;
                out.col  = (pos - ls) + 1u;
            }
        } else {
            out.line = 1u;
            out.col  = 1u;
        }
        return out;
    }
};

// ============================================================
// String Extraction Helper for TuDebugSnapshot
// ============================================================
static std::string_view read_tu_str(
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    uint32_t off,
    uint32_t len)
{
    if (len == 0u) return {};
    uint32_t clean = off & 0x3FFFFFFFu;
    if ((off & 0x80000000u) != 0u) {
        if (clean <= tu.synth_names.size() && len <= tu.synth_names.size() - clean) {
            return std::string_view(tu.synth_names.data() + clean, len);
        }
        return {};
    }
    if ((off & 0x40000000u) != 0u) {
        if (clean <= wave.pch_src.size() && len <= wave.pch_src.size() - clean) {
            return std::string_view(wave.pch_src.data() + clean, len);
        }
        return {};
    }
    if (clean <= wave.wave_src.size() && len <= wave.wave_src.size() - clean) {
        return std::string_view(wave.wave_src.data() + clean, len);
    }
    return {};
}

static std::string_view sym_c_name(
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    const SymRec& sr)
{
    auto n = read_tu_str(tu, wave, sr.name_off, sr.name_len);
    if (!n.empty()) return n;
    return read_tu_str(tu, wave, sr.asm_name_off, sr.asm_name_len);
}

static std::string_view sym_elf_name(
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    const SymRec& sr)
{
    if (sr.asm_name_len > 0u) {
        auto an = read_tu_str(tu, wave, sr.asm_name_off, sr.asm_name_len);
        if (!an.empty()) return an;
    }
    return read_tu_str(tu, wave, sr.name_off, sr.name_len);
}

// ============================================================
// Parsed Input ELF64 Object View
// ============================================================
struct ElfSymInfo {
    uint32_t sym_idx = 0;
    uint16_t shndx   = 0;
    uint8_t  bind    = 0;
    uint8_t  type    = 0;
    uint64_t value   = 0;
    uint64_t size    = 0;
};

struct InputElfView {
    const uint8_t*      buf      = nullptr;
    size_t              sz       = 0;
    const elf64::Ehdr*  eh       = nullptr;
    const elf64::Shdr*  sh       = nullptr;
    uint32_t            nsh      = 0;
    const char*         shstr    = nullptr;
    size_t              shstr_sz = 0;
    uint32_t            symtab_idx = 0;
    uint32_t            strtab_idx = 0;
    const elf64::Sym*   syms     = nullptr;
    uint32_t            nsyms    = 0;
    uint32_t            first_global = 1;
    const char*         strtab   = nullptr;
    size_t              strtab_sz = 0;

    uint32_t text_shndx   = 0;
    uint32_t rodata_shndx = 0;
    uint32_t data_shndx   = 0;
    uint32_t bss_shndx    = 0;

    std::vector<uint32_t> sec_sym_idx; // orig_shndx -> existing STT_SECTION sym idx (0 if none)
    std::unordered_map<std::string_view, std::vector<ElfSymInfo>> func_syms;
    std::unordered_map<std::string_view, std::vector<ElfSymInfo>> obj_syms;

    bool parse(const uint8_t* data, size_t len, std::string* err) {
        buf = data;
        sz  = len;
        if (!data || len < sizeof(elf64::Ehdr)) {
            if (err) *err = "dwarf_builder: input ELF too small";
            return false;
        }
        eh = reinterpret_cast<const elf64::Ehdr*>(data);
        if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' ||
            eh->e_ident[2] != 'L'  || eh->e_ident[3] != 'F' ||
            eh->e_ident[4] != 2    || eh->e_ident[5] != 1   ||
            eh->e_type != elf64::ET_REL || eh->e_machine != elf64::EM_X86_64) {
            if (err) *err = "dwarf_builder: input is not an x86-64 ET_REL ELF64 object";
            return false;
        }
        if (eh->e_shnum == 0 || eh->e_shentsize != sizeof(elf64::Shdr)) {
            if (err) *err = "dwarf_builder: invalid section header table";
            return false;
        }
        size_t sht_bytes = (size_t)eh->e_shnum * sizeof(elf64::Shdr);
        if (eh->e_shoff > len || sht_bytes > len - eh->e_shoff) {
            if (err) *err = "dwarf_builder: section header table out of bounds";
            return false;
        }
        sh  = reinterpret_cast<const elf64::Shdr*>(data + eh->e_shoff);
        nsh = eh->e_shnum;
        if (eh->e_shstrndx >= nsh || sh[eh->e_shstrndx].sh_type != elf64::SHT_STRTAB) {
            if (err) *err = "dwarf_builder: invalid shstrtab";
            return false;
        }
        if (sh[eh->e_shstrndx].sh_offset > len || sh[eh->e_shstrndx].sh_size > len - sh[eh->e_shstrndx].sh_offset) {
            if (err) *err = "dwarf_builder: shstrtab out of bounds";
            return false;
        }
        shstr    = reinterpret_cast<const char*>(data + sh[eh->e_shstrndx].sh_offset);
        shstr_sz = (size_t)sh[eh->e_shstrndx].sh_size;

        for (uint32_t i = 1; i < nsh; i++) {
            const char* nm = sec_name(i);
            if (sh[i].sh_type == elf64::SHT_SYMTAB) {
                symtab_idx = i;
                strtab_idx = sh[i].sh_link;
            } else if (std::strcmp(nm, ".text") == 0) {
                text_shndx = i;
            } else if (std::strcmp(nm, ".rodata") == 0) {
                rodata_shndx = i;
            } else if (std::strcmp(nm, ".data") == 0) {
                data_shndx = i;
            } else if (std::strcmp(nm, ".bss") == 0) {
                bss_shndx = i;
            }
        }
        if (symtab_idx == 0 || strtab_idx >= nsh || sh[strtab_idx].sh_type != elf64::SHT_STRTAB) {
            if (err) *err = "dwarf_builder: missing SHT_SYMTAB or SHT_STRTAB";
            return false;
        }
        if (sh[symtab_idx].sh_offset > len || sh[symtab_idx].sh_size > len - sh[symtab_idx].sh_offset ||
            sh[strtab_idx].sh_offset > len || sh[strtab_idx].sh_size > len - sh[strtab_idx].sh_offset) {
            if (err) *err = "dwarf_builder: symtab/strtab out of bounds";
            return false;
        }
        syms         = reinterpret_cast<const elf64::Sym*>(data + sh[symtab_idx].sh_offset);
        nsyms        = (uint32_t)(sh[symtab_idx].sh_size / sizeof(elf64::Sym));
        first_global = sh[symtab_idx].sh_info;
        if (first_global > nsyms) first_global = nsyms;
        strtab       = reinterpret_cast<const char*>(data + sh[strtab_idx].sh_offset);
        strtab_sz    = (size_t)sh[strtab_idx].sh_size;

        sec_sym_idx.assign(nsh, 0u);
        for (uint32_t s = 1; s < nsyms; s++) {
            const elf64::Sym& sym = syms[s];
            uint8_t bind = sym.st_info >> 4;
            uint8_t stt  = sym.st_info & 0x0Fu;
            if (stt == elf64::STT_SECTION && sym.st_shndx < nsh && sec_sym_idx[sym.st_shndx] == 0u) {
                sec_sym_idx[sym.st_shndx] = s;
                continue;
            }
            if (sym.st_shndx == elf64::SHN_UNDEF || sym.st_shndx >= elf64::SHN_LORESERVE) continue;
            if (sym.st_name == 0 || sym.st_name >= strtab_sz) continue;
            std::string_view nsv(strtab + sym.st_name);
            if (nsv.empty()) continue;
            ElfSymInfo info{s, sym.st_shndx, bind, stt, sym.st_value, sym.st_size};
            if (stt == elf64::STT_FUNC) {
                func_syms[nsv].push_back(info);
            } else {
                obj_syms[nsv].push_back(info);
            }
        }
        return true;
    }

    const char* sec_name(uint32_t i) const {
        if (i >= nsh || sh[i].sh_name >= shstr_sz) return "";
        return shstr + sh[i].sh_name;
    }
};

// ============================================================
// Relocation Tracking & Section Slots
// ============================================================
enum DebugSecSlot : uint32_t {
    DBG_SLOT_ABBREV  = 0,
    DBG_SLOT_STR     = 1,
    DBG_SLOT_LINE    = 2,
    DBG_SLOT_INFO    = 3,
    DBG_SLOT_ARANGES = 4,
    DBG_SLOT_FRAME   = 5,
    DBG_SLOT_COUNT   = 6
};

enum class RelocSymKind : uint8_t {
    ExistingSec = 0, // id = orig_shndx in in_elf
    NewDebugSec = 1, // id = DebugSecSlot (0..5)
    ExistingSym = 2  // id = orig_sym_idx in in_elf
};

struct PendingReloc {
    uint64_t     offset = 0;
    uint32_t     rtype  = 0;
    RelocSymKind kind   = RelocSymKind::ExistingSec;
    uint32_t     id     = 0;
    int64_t      addend = 0;
};

// ============================================================
// Deduplicated .debug_str Pool
// ============================================================
struct DebugStrPool {
    std::vector<uint8_t> bytes;
    std::unordered_map<std::string, uint32_t> index;

    DebugStrPool() {
        bytes.reserve(4096);
        bytes.push_back(0);
    }

    uint32_t intern(std::string_view sv) {
        if (sv.empty()) return 0u;
        std::string key(sv);
        auto it = index.find(key);
        if (it != index.end()) return it->second;
        uint32_t off = (uint32_t)bytes.size();
        append_cstr(bytes, key.data(), key.size());
        index.emplace(std::move(key), off);
        return off;
    }
};

// ============================================================
// Dynamic DWARF v4 .debug_abbrev Builder
// ============================================================
struct AbbrevKey {
    uint16_t tag = 0;
    uint8_t  has_children = 0;
    std::vector<std::pair<uint16_t, uint16_t>> attrs;

    bool operator==(const AbbrevKey& o) const {
        return tag == o.tag && has_children == o.has_children && attrs == o.attrs;
    }
};

struct AbbrevKeyHash {
    size_t operator()(const AbbrevKey& k) const {
        size_t h = ((size_t)k.tag << 8) ^ (size_t)k.has_children;
        for (const auto& af : k.attrs) {
            h ^= ((size_t)af.first << 16) ^ (size_t)af.second;
            h *= 1099511628211ULL;
        }
        return h;
    }
};

struct DebugAbbrevBuilder {
    std::vector<AbbrevKey> specs;
    std::unordered_map<AbbrevKey, uint32_t, AbbrevKeyHash> map;

    uint32_t get_or_add(const AbbrevKey& k) {
        auto it = map.find(k);
        if (it != map.end()) return it->second;
        uint32_t code = (uint32_t)specs.size() + 1u;
        specs.push_back(k);
        map.emplace(specs.back(), code);
        return code;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        out.reserve(specs.size() * 24u + 16u);
        for (size_t i = 0; i < specs.size(); i++) {
            const auto& sp = specs[i];
            append_uleb128(out, (uint64_t)(i + 1u));
            append_uleb128(out, sp.tag);
            append_u8(out, sp.has_children);
            for (const auto& af : sp.attrs) {
                append_uleb128(out, af.first);
                append_uleb128(out, af.second);
            }
            append_u8(out, 0);
            append_u8(out, 0);
        }
        append_u8(out, 0); // abbrev table terminator
        return out;
    }
};

// ============================================================
// .debug_line Directory & File Table
// ============================================================
struct LineFileTable {
    std::string comp_dir;
    std::vector<std::string> dirs; // 1-based in DWARF (0 = comp_dir)
    std::unordered_map<std::string, uint32_t> dir_map;

    struct FileEntry {
        std::string basename;
        uint32_t    dir_idx = 0;
    };
    std::vector<FileEntry> files; // 1-based in DWARF (1 = primary_file)
    std::unordered_map<std::string, uint32_t> file_map;

    explicit LineFileTable(std::string cd, std::string primary) : comp_dir(std::move(cd)) {
        if (comp_dir.empty()) comp_dir = ".";
        while (comp_dir.size() > 1 && comp_dir.back() == '/') comp_dir.pop_back();
        if (primary.empty()) primary = "<input>";
        get_or_add_file(primary);
    }

    uint32_t get_or_add_dir(const std::string& d) {
        if (d.empty() || d == "." || d == comp_dir) return 0u;
        auto it = dir_map.find(d);
        if (it != dir_map.end()) return it->second;
        uint32_t idx = (uint32_t)dirs.size() + 1u;
        dirs.push_back(d);
        dir_map.emplace(d, idx);
        return idx;
    }

    uint32_t get_or_add_file(const std::string& raw_path) {
        std::string path = raw_path.empty() ? std::string("<input>") : raw_path;
        auto it = file_map.find(path);
        if (it != file_map.end()) return it->second;

        std::string dir;
        std::string base = path;
        size_t slash = path.find_last_of('/');
        if (slash != std::string::npos) {
            dir  = (slash == 0) ? std::string("/") : path.substr(0, slash);
            base = path.substr(slash + 1);
            if (base.empty()) base = path;
        }
        uint32_t didx = get_or_add_dir(dir);
        uint32_t fidx = (uint32_t)files.size() + 1u;
        files.push_back(FileEntry{std::move(base), didx});
        file_map.emplace(std::move(path), fidx);
        return fidx;
    }
};

// ============================================================
// Resolved Function & Line Sample Descriptors
// ============================================================
struct ResolvedSample {
    uint32_t code_off     = 0;
    uint32_t file_idx     = 1;
    uint32_t line         = 1;
    uint32_t col          = 1;
    bool     prologue_end = false;
};

struct ResolvedFunc {
    const DbgFuncRec* rec = nullptr;
    uint32_t sym_id       = 0;
    std::string name;
    uint32_t elf_shndx    = 0;
    uint64_t elf_code_off = 0;
    uint64_t elf_code_len = 0;
    uint32_t decl_file    = 0;
    uint32_t decl_line    = 0;
    bool     is_external  = true;
    std::vector<ResolvedSample> samples;
};

// ============================================================
// DIE Attribute Staging & Emission Helper
// ============================================================
static uint64_t canonicalize_type_key(const TuDebugSnapshot& tu, uint32_t tid, uint8_t cm = 0u) {
    cm &= 0x3Fu;
    if (tid >= tu.types.size()) return (uint64_t)tid;
    const TypeRec& tr = tu.types[tid];
    // Bits 1..5 qualify pointees through TY_PTR (or TY_ARRAY element pointers);
    // strip unused upper bits on non-pointer/non-array types to avoid duplicate DIEs.
    if (tr.kind != TY_PTR && tr.kind != TY_ARRAY) {
        cm &= 1u;
    }
    return ((uint64_t)cm << 32) | (uint64_t)tid;
}

static bool is_valid_type_for_ref(const TuDebugSnapshot& tu, uint32_t tid, uint8_t cm = 0u) {
    if (tid >= tu.types.size()) return false;
    if (tu.types[tid].kind != TY_VOID) return true;
    return (cm & 1u) != 0u; // `const void` emits DW_TAG_const_type with no DW_AT_type
}

struct AttrVal {
    uint16_t attr = 0;
    uint16_t form = 0;
    uint64_t uval = 0;
    int64_t  sval = 0;
    // Relocation target for DW_FORM_strp / DW_FORM_sec_offset / DW_FORM_addr / DW_OP_addr
    bool         has_reloc  = false;
    RelocSymKind reloc_kind = RelocSymKind::ExistingSec;
    uint32_t     reloc_id   = 0;
    int64_t      reloc_add  = 0;
    // Type ref4 target (backpatched after type worklist drains)
    bool     is_type_ref4 = false;
    uint64_t target_tkey  = 0;
    // Exprloc raw bytes (with optional embedded 8-byte addr reloc at expr_reloc_off)
    std::vector<uint8_t> expr;
    int32_t              expr_reloc_off = -1;
};

struct Ref4Patch {
    uint32_t info_pos    = 0;
    uint64_t target_tkey = 0;
};

struct DebugInfoBuilder {
    std::vector<uint8_t>      info;
    std::vector<PendingReloc> relocs;
    DebugAbbrevBuilder        abbrev;
    DebugStrPool              strpool;
    std::vector<Ref4Patch>    ref4_patches;

    // On-demand type worklist (0-recursion, 100% cycle-safe!)
    std::unordered_map<uint64_t, uint32_t> type_die_off;
    std::unordered_set<uint64_t>           type_queued;
    std::vector<uint64_t>                  type_worklist;

    void queue_type(uint64_t tkey) {
        if (type_queued.insert(tkey).second) {
            type_worklist.push_back(tkey);
        }
    }

    uint32_t emit_die(uint16_t tag, uint8_t has_children, const std::vector<AttrVal>& attrs) {
        uint32_t die_off = (uint32_t)info.size();
        AbbrevKey key;
        key.tag          = tag;
        key.has_children = has_children;
        key.attrs.reserve(attrs.size());
        for (const auto& a : attrs) key.attrs.emplace_back(a.attr, a.form);
        uint32_t code = abbrev.get_or_add(key);
        append_uleb128(info, code);

        for (const auto& a : attrs) {
            switch (a.form) {
                case DW_FORM_flag_present:
                    break;
                case DW_FORM_data1:
                case DW_FORM_flag:
                    append_u8(info, (uint8_t)a.uval);
                    break;
                case DW_FORM_data2:
                    append_u16(info, (uint16_t)a.uval);
                    break;
                case DW_FORM_data4:
                    append_u32(info, (uint32_t)a.uval);
                    break;
                case DW_FORM_data8:
                    append_u64(info, a.uval);
                    break;
                case DW_FORM_udata:
                    append_uleb128(info, a.uval);
                    break;
                case DW_FORM_sdata:
                    append_sleb128(info, a.sval);
                    break;
                case DW_FORM_strp:
                case DW_FORM_sec_offset: {
                    uint64_t pos = info.size();
                    append_u32(info, 0u);
                    if (a.has_reloc) {
                        relocs.push_back(PendingReloc{pos, R_X86_64_32, a.reloc_kind, a.reloc_id, a.reloc_add});
                    }
                    break;
                }
                case DW_FORM_addr: {
                    uint64_t pos = info.size();
                    append_u64(info, 0ULL);
                    if (a.has_reloc) {
                        relocs.push_back(PendingReloc{pos, R_X86_64_64, a.reloc_kind, a.reloc_id, a.reloc_add});
                    }
                    break;
                }
                case DW_FORM_ref4: {
                    uint32_t pos = (uint32_t)info.size();
                    append_u32(info, (uint32_t)a.uval);
                    if (a.is_type_ref4) {
                        queue_type(a.target_tkey);
                        ref4_patches.push_back(Ref4Patch{pos, a.target_tkey});
                    }
                    break;
                }
                case DW_FORM_exprloc: {
                    append_uleb128(info, (uint64_t)a.expr.size());
                    uint64_t base_pos = info.size();
                    info.insert(info.end(), a.expr.begin(), a.expr.end());
                    if (a.has_reloc && a.expr_reloc_off >= 0) {
                        relocs.push_back(PendingReloc{
                            base_pos + (uint64_t)a.expr_reloc_off,
                            R_X86_64_64,
                            a.reloc_kind,
                            a.reloc_id,
                            a.reloc_add
                        });
                    }
                    break;
                }
                default:
                    break;
            }
        }
        return die_off;
    }

    AttrVal make_strp(uint16_t attr, std::string_view sv) {
        uint32_t off = strpool.intern(sv);
        AttrVal v;
        v.attr       = attr;
        v.form       = DW_FORM_strp;
        v.has_reloc  = true;
        v.reloc_kind = RelocSymKind::NewDebugSec;
        v.reloc_id   = DBG_SLOT_STR;
        v.reloc_add  = (int64_t)off;
        return v;
    }

    AttrVal make_data1(uint16_t attr, uint8_t val) {
        AttrVal v; v.attr = attr; v.form = DW_FORM_data1; v.uval = val; return v;
    }
    AttrVal make_data8(uint16_t attr, uint64_t val) {
        AttrVal v; v.attr = attr; v.form = DW_FORM_data8; v.uval = val; return v;
    }
    AttrVal make_udata(uint16_t attr, uint64_t val) {
        AttrVal v; v.attr = attr; v.form = DW_FORM_udata; v.uval = val; return v;
    }
    AttrVal make_sdata(uint16_t attr, int64_t val) {
        AttrVal v; v.attr = attr; v.form = DW_FORM_sdata; v.sval = val; return v;
    }
    AttrVal make_flag_present(uint16_t attr) {
        AttrVal v; v.attr = attr; v.form = DW_FORM_flag_present; return v;
    }
    AttrVal make_type_ref4(const TuDebugSnapshot& tu, uint32_t tid, uint8_t cm = 0u) {
        AttrVal v;
        v.attr         = DW_AT_type;
        v.form         = DW_FORM_ref4;
        v.is_type_ref4 = true;
        v.target_tkey  = canonicalize_type_key(tu, tid, cm);
        return v;
    }
    AttrVal make_sec_offset(uint16_t attr, DebugSecSlot slot, int64_t add = 0) {
        AttrVal v;
        v.attr       = attr;
        v.form       = DW_FORM_sec_offset;
        v.has_reloc  = true;
        v.reloc_kind = RelocSymKind::NewDebugSec;
        v.reloc_id   = slot;
        v.reloc_add  = add;
        return v;
    }
    AttrVal make_addr_sec(uint16_t attr, uint32_t orig_shndx, int64_t add) {
        AttrVal v;
        v.attr       = attr;
        v.form       = DW_FORM_addr;
        v.has_reloc  = true;
        v.reloc_kind = RelocSymKind::ExistingSec;
        v.reloc_id   = orig_shndx;
        v.reloc_add  = add;
        return v;
    }
    AttrVal make_exprloc(uint16_t attr, std::vector<uint8_t> expr) {
        AttrVal v;
        v.attr = attr;
        v.form = DW_FORM_exprloc;
        v.expr = std::move(expr);
        return v;
    }
    AttrVal make_exprloc_addr(uint16_t attr, RelocSymKind kind, uint32_t id, int64_t add) {
        AttrVal v;
        v.attr           = attr;
        v.form           = DW_FORM_exprloc;
        v.expr.resize(9, 0);
        v.expr[0]        = DW_OP_addr;
        v.has_reloc      = true;
        v.reloc_kind     = kind;
        v.reloc_id       = id;
        v.reloc_add      = add;
        v.expr_reloc_off = 1;
        return v;
    }
};

// ============================================================
// Helper: Resolve SymRec Storage Target in Input ELF
// ============================================================
static bool resolve_var_elf_target(
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    const InputElfView& elf,
    const SymRec& sr,
    RelocSymKind& out_kind,
    uint32_t& out_id,
    int64_t& out_addend)
{
    std::string_view enm = sym_elf_name(tu, wave, sr);
    if (!enm.empty()) {
        auto it = elf.obj_syms.find(enm);
        if (it != elf.obj_syms.end() && !it->second.empty()) {
            const ElfSymInfo* best = &it->second[0];
            for (const auto& cand : it->second) {
                if (sr.linkage == LINK_STATIC && cand.bind == elf64::STB_LOCAL) { best = &cand; break; }
                if (sr.linkage != LINK_STATIC && cand.bind != elf64::STB_LOCAL) { best = &cand; break; }
            }
            if (best->bind != elf64::STB_LOCAL) {
                out_kind   = RelocSymKind::ExistingSym;
                out_id     = best->sym_idx;
                out_addend = 0;
                return true;
            }
            out_kind   = RelocSymKind::ExistingSec;
            out_id     = best->shndx;
            out_addend = (int64_t)best->value;
            return true;
        }
    }
    uint32_t shndx = 0;
    if (sr.section == SEC_RODATA)      shndx = elf.rodata_shndx;
    else if (sr.section == SEC_DATA)   shndx = elf.data_shndx;
    else if (sr.section == SEC_BSS)    shndx = elf.bss_shndx;
    else if (sr.section == SEC_TEXT)   shndx = elf.text_shndx;
    if (shndx == 0 || sr.val < 0) return false;
    if ((uint64_t)sr.val > elf.sh[shndx].sh_size) return false;
    out_kind   = RelocSymKind::ExistingSec;
    out_id     = shndx;
    out_addend = sr.val;
    return true;
}

// ============================================================
// .debug_line Builder (DWARF v4 §6.2)
// ============================================================
static void build_debug_line(
    const LineFileTable& lft,
    const std::vector<ResolvedFunc>& funcs,
    std::vector<uint8_t>& out_line,
    std::vector<PendingReloc>& out_relocs)
{
    out_line.clear();
    out_relocs.clear();
    out_line.reserve(512 + funcs.size() * 64u);

    // 1. Header
    append_u32(out_line, 0u);  // unit_length (patched at end)
    append_u16(out_line, 4u);  // DWARF v4
    size_t hdr_len_pos = out_line.size();
    append_u32(out_line, 0u);  // header_length (patched after file_names)

    size_t hdr_body_start = out_line.size();
    constexpr int8_t  kLineBase   = -5;
    constexpr uint8_t kLineRange  = 14;
    constexpr uint8_t kOpcodeBase = 13;

    append_u8(out_line, 1u);                      // minimum_instruction_length
    append_u8(out_line, 1u);                      // maximum_operations_per_instruction (REQUIRED in DWARF v4!)
    append_u8(out_line, 1u);                      // default_is_stmt
    append_u8(out_line, (uint8_t)kLineBase);      // line_base = -5
    append_u8(out_line, kLineRange);              // line_range = 14
    append_u8(out_line, kOpcodeBase);             // opcode_base = 13

    static constexpr uint8_t kStdOpcodeLens[12] = {0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1};
    out_line.insert(out_line.end(), kStdOpcodeLens, kStdOpcodeLens + 12);

    // include_directories
    for (const auto& d : lft.dirs) {
        append_cstr(out_line, d.data(), d.size());
    }
    append_u8(out_line, 0u); // end of include_directories

    // file_names
    for (const auto& fe : lft.files) {
        append_cstr(out_line, fe.basename.data(), fe.basename.size());
        append_uleb128(out_line, fe.dir_idx);
        append_uleb128(out_line, 0u); // mtime
        append_uleb128(out_line, 0u); // size
    }
    append_u8(out_line, 0u); // end of file_names

    patch_u32(out_line, hdr_len_pos, (uint32_t)(out_line.size() - hdr_body_start));

    // 2. Line number program (one sequence per function sorted by code offset)
    for (const auto& f : funcs) {
        if (f.elf_code_len == 0 || f.elf_shndx == 0) continue;

        uint64_t cur_addr = f.elf_code_off;
        uint32_t cur_file = 1u;
        uint32_t cur_line = 1u;
        uint32_t cur_col  = 0u;

        // DW_LNE_set_address (extended opcode: 0x00, len=9, op=2, 8-byte addr reloc)
        append_u8(out_line, 0u);
        append_uleb128(out_line, 9u);
        append_u8(out_line, DW_LNE_set_address);
        uint64_t addr_pos = out_line.size();
        append_u64(out_line, 0ULL);
        out_relocs.push_back(PendingReloc{
            addr_pos, R_X86_64_64, RelocSymKind::ExistingSec, f.elf_shndx, (int64_t)f.elf_code_off
        });

        for (const auto& smp : f.samples) {
            uint64_t target_addr = f.elf_code_off + smp.code_off;
            if (target_addr < cur_addr) target_addr = cur_addr;
            uint32_t fidx = smp.file_idx ? smp.file_idx : 1u;
            uint32_t line = smp.line ? smp.line : 1u;
            uint32_t col  = smp.col;

            if (fidx != cur_file) {
                append_u8(out_line, DW_LNS_set_file);
                append_uleb128(out_line, fidx);
                cur_file = fidx;
            }
            if (col != cur_col) {
                append_u8(out_line, DW_LNS_set_column);
                append_uleb128(out_line, col);
                cur_col = col;
            }
            if (smp.prologue_end) {
                append_u8(out_line, DW_LNS_set_prologue_end);
            }

            uint64_t dpc   = target_addr - cur_addr;
            int64_t  dline = (int64_t)line - (int64_t)cur_line;

            bool emitted_special = false;
            if (dline >= kLineBase && dline < kLineBase + (int64_t)kLineRange) {
                uint64_t adj = (uint64_t)(dline - kLineBase) + (uint64_t)kLineRange * dpc + (uint64_t)kOpcodeBase;
                if (adj <= 255ULL) {
                    append_u8(out_line, (uint8_t)adj);
                    emitted_special = true;
                }
            }
            if (!emitted_special) {
                if (dpc > 0) {
                    append_u8(out_line, DW_LNS_advance_pc);
                    append_uleb128(out_line, dpc);
                }
                if (dline != 0) {
                    append_u8(out_line, DW_LNS_advance_line);
                    append_sleb128(out_line, dline);
                }
                append_u8(out_line, DW_LNS_copy);
            }
            cur_addr = target_addr;
            cur_line = line;
        }

        uint64_t end_addr = f.elf_code_off + f.elf_code_len;
        if (end_addr > cur_addr) {
            append_u8(out_line, DW_LNS_advance_pc);
            append_uleb128(out_line, end_addr - cur_addr);
        }
        // DW_LNE_end_sequence
        append_u8(out_line, 0u);
        append_uleb128(out_line, 1u);
        append_u8(out_line, DW_LNE_end_sequence);
    }

    patch_u32(out_line, 0, (uint32_t)(out_line.size() - 4u));
}

// ============================================================
// .debug_aranges Builder (DWARF v4 §6.1.2, version=2)
// ============================================================
static void build_debug_aranges(
    const InputElfView& elf,
    std::vector<uint8_t>& out_aranges,
    std::vector<PendingReloc>& out_relocs)
{
    out_aranges.clear();
    out_relocs.clear();
    out_aranges.reserve(64);

    append_u32(out_aranges, 0u); // unit_length (patched at end)
    append_u16(out_aranges, 2u); // aranges version = 2 (per DWARF v4 §6.1.2)
    uint64_t info_off_pos = out_aranges.size();
    append_u32(out_aranges, 0u); // debug_info_offset -> .debug_info + 0
    out_relocs.push_back(PendingReloc{
        info_off_pos, R_X86_64_32, RelocSymKind::NewDebugSec, DBG_SLOT_INFO, 0
    });
    append_u8(out_aranges, 8u);  // address_size = 8
    append_u8(out_aranges, 0u);  // segment_size = 0

    // Header is 12 bytes; pad 4 bytes to 16-byte alignment (2 * address_size)
    append_u32(out_aranges, 0u);

    // Emit range entry for every non-empty executable section (starting with .text)
    for (uint32_t i = 1; i < elf.nsh; i++) {
        if ((elf.sh[i].sh_flags & elf64::SHF_EXECINSTR) != 0 && elf.sh[i].sh_size > 0) {
            uint64_t addr_pos = out_aranges.size();
            append_u64(out_aranges, 0ULL);
            out_relocs.push_back(PendingReloc{
                addr_pos, R_X86_64_64, RelocSymKind::ExistingSec, i, 0
            });
            append_u64(out_aranges, elf.sh[i].sh_size);
        }
    }

    // Terminator tuple (0, 0)
    append_u64(out_aranges, 0ULL);
    append_u64(out_aranges, 0ULL);

    patch_u32(out_aranges, 0, (uint32_t)(out_aranges.size() - 4u));
}

// ============================================================
// .debug_frame Builder (DWARF v4 §6.4.1, CIE v4 + per-func FDEs)
// ============================================================
static void build_debug_frame(
    const std::vector<ResolvedFunc>& funcs,
    std::vector<uint8_t>& out_frame,
    std::vector<PendingReloc>& out_relocs)
{
    out_frame.clear();
    out_relocs.clear();
    out_frame.reserve(64 + funcs.size() * 48u);

    // 1. CIE (DWARF v4 32-bit format, padded to 8-byte boundary)
    size_t cie_start = out_frame.size();
    append_u32(out_frame, 0u);          // length (patched at end)
    append_u32(out_frame, 0xFFFFFFFFu); // CIE_id (32-bit DWARF)
    append_u8(out_frame, 4u);           // version = 4
    append_u8(out_frame, 0u);           // augmentation = ""
    append_u8(out_frame, 8u);           // address_size = 8 (DWARF v4)
    append_u8(out_frame, 0u);           // segment_size = 0 (DWARF v4)
    append_uleb128(out_frame, 1u);      // code_alignment_factor = 1
    append_sleb128(out_frame, -8);      // data_alignment_factor = -8
    append_uleb128(out_frame, 16u);     // return_address_register = 16 (%rip)
    // Initial instructions: CFA = %rsp + 8, %rip saved at CFA - 8 (offset 1 * -8)
    append_u8(out_frame, DW_CFA_def_cfa);
    append_uleb128(out_frame, 7u);      // %rsp (DWARF reg 7)
    append_uleb128(out_frame, 8u);      // offset 8
    append_u8(out_frame, (uint8_t)(DW_CFA_offset | 16u));
    append_uleb128(out_frame, 1u);      // 1 * (-8) = -8
    while ((out_frame.size() & 7u) != 0u) append_u8(out_frame, DW_CFA_nop);
    patch_u32(out_frame, cie_start, (uint32_t)(out_frame.size() - cie_start - 4u));

    // 2. Per-function FDEs
    for (const auto& f : funcs) {
        if (f.elf_code_len == 0 || f.elf_shndx == 0) continue;
        size_t fde_start = out_frame.size();
        append_u32(out_frame, 0u); // length (patched at end)
        uint64_t cie_ptr_pos = out_frame.size();
        append_u32(out_frame, 0u); // CIE_pointer -> .debug_frame + 0
        out_relocs.push_back(PendingReloc{
            cie_ptr_pos, R_X86_64_32, RelocSymKind::NewDebugSec, DBG_SLOT_FRAME, 0
        });
        uint64_t init_loc_pos = out_frame.size();
        append_u64(out_frame, 0ULL); // initial_location -> code_sec + elf_code_off
        out_relocs.push_back(PendingReloc{
            init_loc_pos, R_X86_64_64, RelocSymKind::ExistingSec, f.elf_shndx, (int64_t)f.elf_code_off
        });
        append_u64(out_frame, f.elf_code_len); // address_range

        if (f.rec && f.rec->has_frame_ptr != 0u && f.elf_code_len >= 4u) {
            // Standard prologue: push %rbp (1B); mov %rsp, %rbp (3B)
            append_u8(out_frame, (uint8_t)(DW_CFA_advance_loc | 1u));
            append_u8(out_frame, DW_CFA_def_cfa_offset);
            append_uleb128(out_frame, 16u);
            append_u8(out_frame, (uint8_t)(DW_CFA_offset | 6u)); // %rbp (DWARF reg 6)
            append_uleb128(out_frame, 2u);                       // 2 * (-8) = -16
            append_u8(out_frame, (uint8_t)(DW_CFA_advance_loc | 3u));
            append_u8(out_frame, DW_CFA_def_cfa_register);
            append_uleb128(out_frame, 6u);                       // CFA = %rbp + 16
        }
        while ((out_frame.size() & 7u) != 0u) append_u8(out_frame, DW_CFA_nop);
        patch_u32(out_frame, fde_start, (uint32_t)(out_frame.size() - fde_start - 4u));
    }
}

// ============================================================
// .debug_info + .debug_abbrev + .debug_str Builder (DWARF v4)
// ============================================================
static void emit_queued_type_die(
    uint64_t tkey,
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    const std::unordered_map<uint32_t, std::string_view>& tag_names,
    const std::unordered_map<uint32_t, std::vector<std::pair<std::string_view, int64_t>>>& enum_vals,
    DebugInfoBuilder& dib)
{
    uint32_t tid = (uint32_t)(tkey & 0xFFFFFFFFULL);
    uint8_t  cm  = (uint8_t)((tkey >> 32) & 0x3Fu);
    if (tid >= tu.types.size()) return;
    const TypeRec& tr = tu.types[tid];
    std::vector<AttrVal> attrs;
    attrs.reserve(6);

    if ((cm & 1u) != 0u) {
        uint8_t inner_cm = (uint8_t)(cm & ~1u);
        if (is_valid_type_for_ref(tu, tid, inner_cm)) {
            attrs.push_back(dib.make_type_ref4(tu, tid, inner_cm));
        }
        dib.type_die_off[tkey] = dib.emit_die(DW_TAG_const_type, DW_CHILDREN_no, attrs);
        return;
    }

    auto emit_base = [&](const char* name, uint8_t enc, uint32_t sz) {
        attrs.push_back(dib.make_strp(DW_AT_name, name));
        attrs.push_back(dib.make_data1(DW_AT_encoding, enc));
        attrs.push_back(dib.make_udata(DW_AT_byte_size, sz));
        dib.type_die_off[tkey] = dib.emit_die(DW_TAG_base_type, DW_CHILDREN_no, attrs);
    };

    switch (tr.kind) {
        case TY_BOOL:
            emit_base("_Bool", DW_ATE_boolean, tr.size ? tr.size : 1u);
            return;
        case TY_I8:
            emit_base(((tu.compile_flags & CF_UNSIGNED_CHAR) == 0u) ? "char" : "signed char",
                      DW_ATE_signed_char, 1u);
            return;
        case TY_U8:
            emit_base("unsigned char", DW_ATE_unsigned_char, 1u);
            return;
        case TY_I16:
            emit_base("short", DW_ATE_signed, 2u);
            return;
        case TY_U16:
            emit_base("unsigned short", DW_ATE_unsigned, 2u);
            return;
        case TY_I32:
            emit_base("int", DW_ATE_signed, 4u);
            return;
        case TY_U32:
            emit_base("unsigned int", DW_ATE_unsigned, 4u);
            return;
        case TY_I64:
            emit_base("long", DW_ATE_signed, 8u);
            return;
        case TY_U64:
            emit_base("unsigned long", DW_ATE_unsigned, 8u);
            return;
        case TY_I128:
            emit_base("__int128", DW_ATE_signed, 16u);
            return;
        case TY_U128:
            emit_base("unsigned __int128", DW_ATE_unsigned, 16u);
            return;
        case TY_F32:
            emit_base("float", DW_ATE_float, 4u);
            return;
        case TY_F64:
            emit_base("double", DW_ATE_float, 8u);
            return;
        case TY_F80:
            emit_base("long double", DW_ATE_float, tr.size ? tr.size : 16u);
            return;
        case TY_VA_LIST:
            attrs.push_back(dib.make_strp(DW_AT_name, "__builtin_va_list"));
            attrs.push_back(dib.make_udata(DW_AT_byte_size, tr.size ? tr.size : 24u));
            dib.type_die_off[tkey] = dib.emit_die(DW_TAG_structure_type, DW_CHILDREN_no, attrs);
            return;
        case TY_NULLPTR:
            attrs.push_back(dib.make_udata(DW_AT_byte_size, 8u));
            dib.type_die_off[tkey] = dib.emit_die(DW_TAG_pointer_type, DW_CHILDREN_no, attrs);
            return;
        case TY_PTR: {
            uint8_t next_cm = (uint8_t)(cm >> 1);
            attrs.push_back(dib.make_udata(DW_AT_byte_size, 8u));
            if (is_valid_type_for_ref(tu, tr.base, next_cm)) {
                attrs.push_back(dib.make_type_ref4(tu, tr.base, next_cm));
            }
            dib.type_die_off[tkey] = dib.emit_die(DW_TAG_pointer_type, DW_CHILDREN_no, attrs);
            return;
        }
        case TY_ARRAY: {
            uint8_t elem_cm = (uint8_t)(cm & ~1u);
            if (is_valid_type_for_ref(tu, tr.base, elem_cm)) {
                attrs.push_back(dib.make_type_ref4(tu, tr.base, elem_cm));
            }
            dib.type_die_off[tkey] = dib.emit_die(DW_TAG_array_type, DW_CHILDREN_yes, attrs);
            std::vector<AttrVal> sub_attrs;
            if (tr.array_len > 0u) {
                sub_attrs.push_back(dib.make_udata(DW_AT_count, tr.array_len));
            }
            dib.emit_die(DW_TAG_subrange_type, DW_CHILDREN_no, sub_attrs);
            append_u8(dib.info, 0u); // end of array children
            return;
        }
        case TY_STRUCT:
        case TY_UNION: {
            // Follow canonical definition if this TypeRec is a forward-decl alias pointing to complete def
            const TypeRec* def = &tr;
            uint32_t def_tid = tid;
            if (!tr.is_complete && tr.array_len != 0u && tr.array_len < tu.types.size() &&
                tu.types[tr.array_len].kind == tr.kind && tu.types[tr.array_len].is_complete) {
                def     = &tu.types[tr.array_len];
                def_tid = tr.array_len;
            }
            auto nit = tag_names.find(def_tid);
            if (nit == tag_names.end()) nit = tag_names.find(tid);
            if (nit != tag_names.end() && !nit->second.empty()) {
                attrs.push_back(dib.make_strp(DW_AT_name, nit->second));
            }
            bool has_members = (def->is_complete != 0u) && (def->members_count > 0u) &&
                               (def->members_start < tu.fields.size());
            if (def->is_complete != 0u) {
                attrs.push_back(dib.make_udata(DW_AT_byte_size, def->size));
            } else {
                attrs.push_back(dib.make_flag_present(DW_AT_declaration));
            }
            uint16_t tag = (tr.kind == TY_STRUCT) ? DW_TAG_structure_type : DW_TAG_union_type;
            dib.type_die_off[tkey] = dib.emit_die(tag, has_members ? DW_CHILDREN_yes : DW_CHILDREN_no, attrs);
            if (has_members) {
                uint32_t f_end = def->members_start + def->members_count;
                if (f_end > tu.fields.size()) f_end = (uint32_t)tu.fields.size();
                for (uint32_t fi = def->members_start; fi < f_end; fi++) {
                    const FieldRec& f = tu.fields[fi];
                    std::vector<AttrVal> mattrs;
                    mattrs.reserve(5);
                    std::string_view fnm = read_tu_str(tu, wave, f.name_off, f.name_len);
                    if (!fnm.empty() && f.is_anon == 0u) {
                        mattrs.push_back(dib.make_strp(DW_AT_name, fnm));
                    }
                    uint8_t fcm = (uint8_t)(f.const_mask & 0x3Fu);
                    if (is_valid_type_for_ref(tu, f.type_id, fcm)) {
                        mattrs.push_back(dib.make_type_ref4(tu, f.type_id, fcm));
                    }
                    if (f.bit_width > 0u) {
                        mattrs.push_back(dib.make_udata(DW_AT_bit_size, f.bit_width));
                        uint64_t bit_off = (uint64_t)f.offset * 8ULL + (uint64_t)f.bit_offset;
                        mattrs.push_back(dib.make_udata(DW_AT_data_bit_offset, bit_off));
                    } else {
                        mattrs.push_back(dib.make_udata(DW_AT_data_member_location, f.offset));
                    }
                    dib.emit_die(DW_TAG_member, DW_CHILDREN_no, mattrs);
                }
                append_u8(dib.info, 0u); // end of struct/union children
            }
            return;
        }
        case TY_ENUM: {
            auto nit = tag_names.find(tid);
            if (nit != tag_names.end() && !nit->second.empty()) {
                attrs.push_back(dib.make_strp(DW_AT_name, nit->second));
            }
            attrs.push_back(dib.make_data1(DW_AT_encoding, tr.is_unsigned ? DW_ATE_unsigned : DW_ATE_signed));
            attrs.push_back(dib.make_udata(DW_AT_byte_size, tr.size ? tr.size : 4u));
            auto eit = enum_vals.find(tid);
            bool has_vals = (eit != enum_vals.end() && !eit->second.empty());
            dib.type_die_off[tkey] = dib.emit_die(
                DW_TAG_enumeration_type, has_vals ? DW_CHILDREN_yes : DW_CHILDREN_no, attrs);
            if (has_vals) {
                for (const auto& ev : eit->second) {
                    std::vector<AttrVal> eattrs;
                    eattrs.push_back(dib.make_strp(DW_AT_name, ev.first));
                    eattrs.push_back(dib.make_sdata(DW_AT_const_value, ev.second));
                    dib.emit_die(DW_TAG_enumerator, DW_CHILDREN_no, eattrs);
                }
                append_u8(dib.info, 0u);
            }
            return;
        }
        case TY_FUNC: {
            attrs.push_back(dib.make_flag_present(DW_AT_prototyped));
            if (is_valid_type_for_ref(tu, tr.base, 0u)) {
                attrs.push_back(dib.make_type_ref4(tu, tr.base, 0u));
            }
            uint32_t p_end = (tr.members_start < tu.params.size())
                                 ? std::min<uint32_t>(tr.members_start + tr.members_count, (uint32_t)tu.params.size())
                                 : tr.members_start;
            bool has_children = (p_end > tr.members_start) || (tr.is_variadic != 0u);
            dib.type_die_off[tkey] = dib.emit_die(
                DW_TAG_subroutine_type, has_children ? DW_CHILDREN_yes : DW_CHILDREN_no, attrs);
            if (has_children) {
                for (uint32_t pi = tr.members_start; pi < p_end; pi++) {
                    const FuncParamRec& p = tu.params[pi];
                    std::vector<AttrVal> pattrs;
                    std::string_view pnm = read_tu_str(tu, wave, p.name_off, p.name_len);
                    if (!pnm.empty()) pattrs.push_back(dib.make_strp(DW_AT_name, pnm));
                    uint8_t pcm = (uint8_t)(p.const_mask & 0x3Fu);
                    if (is_valid_type_for_ref(tu, p.type_id, pcm)) {
                        pattrs.push_back(dib.make_type_ref4(tu, p.type_id, pcm));
                    }
                    dib.emit_die(DW_TAG_formal_parameter, DW_CHILDREN_no, pattrs);
                }
                if (tr.is_variadic != 0u) {
                    std::vector<AttrVal> vattrs;
                    dib.emit_die(DW_TAG_unspecified_parameters, DW_CHILDREN_no, vattrs);
                }
                append_u8(dib.info, 0u);
            }
            return;
        }
        default:
            emit_base("int", DW_ATE_signed, tr.size ? tr.size : 4u);
            return;
    }
}

static void build_debug_info(
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    const WaveSourceResolver& resolver,
    int8_t tu_pch_id,
    const InputElfView& elf,
    LineFileTable& lft,
    const std::vector<ResolvedFunc>& funcs,
    DebugInfoBuilder& dib)
{
    const bool line_only = (tu.compile_flags & kCfDebugLineOnly) != 0u;

    // 1. DWARF v4 CU Header (11 bytes)
    dib.info.reserve(2048);
    append_u32(dib.info, 0u); // unit_length (patched at end)
    append_u16(dib.info, 4u); // version = 4
    uint64_t abbrev_off_pos = dib.info.size();
    append_u32(dib.info, 0u); // debug_abbrev_offset -> .debug_abbrev + 0
    dib.relocs.push_back(PendingReloc{
        abbrev_off_pos, R_X86_64_32, RelocSymKind::NewDebugSec, DBG_SLOT_ABBREV, 0
    });
    append_u8(dib.info, 8u);  // address_size = 8

    // 2. DW_TAG_compile_unit
    std::vector<AttrVal> cu_attrs;
    cu_attrs.reserve(8);
    cu_attrs.push_back(dib.make_strp(DW_AT_producer, "gpucc DWARF-4"));

    uint8_t dw_lang = (uint8_t)DW_LANG_C99;
    if ((tu.compile_flags & CF_STD_C89) != 0u)      dw_lang = (uint8_t)DW_LANG_C89;
    else if (cf_is_c11_plus(tu.compile_flags))      dw_lang = (uint8_t)DW_LANG_C11;
    cu_attrs.push_back(dib.make_data1(DW_AT_language, dw_lang));

    const std::string primary = tu.primary_file.empty() ? std::string("<input>") : tu.primary_file;
    const std::string compdir = tu.comp_dir.empty() ? std::string(".") : tu.comp_dir;
    cu_attrs.push_back(dib.make_strp(DW_AT_name, primary));
    cu_attrs.push_back(dib.make_strp(DW_AT_comp_dir, compdir));
    cu_attrs.push_back(dib.make_sec_offset(DW_AT_stmt_list, DBG_SLOT_LINE, 0));

    uint64_t text_sz = (elf.text_shndx != 0) ? elf.sh[elf.text_shndx].sh_size : (uint64_t)tu.text_size;
    if (elf.text_shndx != 0 && text_sz > 0) {
        cu_attrs.push_back(dib.make_addr_sec(DW_AT_low_pc, elf.text_shndx, 0));
        cu_attrs.push_back(dib.make_data8(DW_AT_high_pc, text_sz));
    }

    dib.emit_die(DW_TAG_compile_unit, DW_CHILDREN_yes, cu_attrs);

    // Pre-scan SYM_TAG and SYM_ENUMVAL for full -g mode
    std::unordered_map<uint32_t, std::string_view> tag_names;
    std::unordered_map<uint32_t, std::vector<std::pair<std::string_view, int64_t>>> enum_vals;
    if (!line_only) {
        for (const auto& sr : tu.syms) {
            if (sr.kind == SYM_TAG) {
                auto nm = read_tu_str(tu, wave, sr.name_off, sr.name_len);
                if (!nm.empty() && sr.type_id < tu.types.size()) {
                    tag_names.emplace(sr.type_id, nm);
                }
            } else if (sr.kind == SYM_ENUMVAL) {
                auto nm = read_tu_str(tu, wave, sr.name_off, sr.name_len);
                uint32_t etid = (sr.type_id < tu.types.size() && tu.types[sr.type_id].kind == TY_ENUM)
                                    ? sr.type_id
                                    : sr.body_start;
                if (!nm.empty() && etid < tu.types.size() && tu.types[etid].kind == TY_ENUM) {
                    enum_vals[etid].emplace_back(nm, sr.val);
                }
            }
        }
    }

    std::unordered_set<uint32_t> emitted_static_syms;

    // 3. Emit DW_TAG_subprogram for each live function
    for (const auto& f : funcs) {
        if (f.elf_code_len == 0 || f.elf_shndx == 0 || !f.rec) continue;
        const SymRec& fsym = tu.syms[f.sym_id];

        std::vector<AttrVal> fattrs;
        fattrs.reserve(10);
        if (!f.name.empty()) fattrs.push_back(dib.make_strp(DW_AT_name, f.name));
        if (f.decl_file > 0) fattrs.push_back(dib.make_udata(DW_AT_decl_file, f.decl_file));
        if (f.decl_line > 0) fattrs.push_back(dib.make_udata(DW_AT_decl_line, f.decl_line));

        if (!line_only) {
            fattrs.push_back(dib.make_flag_present(DW_AT_prototyped));
            if (fsym.type_id < tu.types.size() && tu.types[fsym.type_id].kind == TY_FUNC) {
                uint32_t ret_tid = tu.types[fsym.type_id].base;
                if (is_valid_type_for_ref(tu, ret_tid, 0u)) {
                    fattrs.push_back(dib.make_type_ref4(tu, ret_tid, 0u));
                }
            }
        }
        if (f.is_external) fattrs.push_back(dib.make_flag_present(DW_AT_external));
        fattrs.push_back(dib.make_addr_sec(DW_AT_low_pc, f.elf_shndx, (int64_t)f.elf_code_off));
        fattrs.push_back(dib.make_data8(DW_AT_high_pc, f.elf_code_len));

        if (!line_only) {
            std::vector<uint8_t> fb_expr(1, (f.rec->has_frame_ptr != 0u) ? DW_OP_reg6 : DW_OP_reg7);
            fattrs.push_back(dib.make_exprloc(DW_AT_frame_base, std::move(fb_expr)));
        }

        uint32_t v_start = f.rec->var_start;
        uint32_t v_end   = (v_start < tu.local_vars.size())
                               ? std::min<uint32_t>(v_start + f.rec->var_count, (uint32_t)tu.local_vars.size())
                               : v_start;
        bool emit_vars = !line_only && (v_end > v_start);

        dib.emit_die(DW_TAG_subprogram, emit_vars ? DW_CHILDREN_yes : DW_CHILDREN_no, fattrs);

        if (emit_vars) {
            for (uint32_t vi = v_start; vi < v_end; vi++) {
                const DbgLocalVar& v = tu.local_vars[vi];
                uint16_t vtag = (v.kind == DBG_VAR_PARAM) ? DW_TAG_formal_parameter : DW_TAG_variable;
                std::vector<AttrVal> vattrs;
                vattrs.reserve(6);

                std::string_view vnm = read_tu_str(tu, wave, v.name_off, v.name_len);
                if (!vnm.empty()) vattrs.push_back(dib.make_strp(DW_AT_name, vnm));

                if (v.decl_loc != 0u) {
                    ResolvedLoc dl = resolver.resolve(tu, v.decl_loc, tu_pch_id);
                    if (dl.valid && dl.line > 0u) {
                        uint32_t df = lft.get_or_add_file(dl.file);
                        vattrs.push_back(dib.make_udata(DW_AT_decl_file, df));
                        vattrs.push_back(dib.make_udata(DW_AT_decl_line, dl.line));
                    }
                }
                uint8_t vcm = (uint8_t)(v.const_mask & 0x3Fu);
                if (is_valid_type_for_ref(tu, v.type_id, vcm)) {
                    vattrs.push_back(dib.make_type_ref4(tu, v.type_id, vcm));
                }

                if (v.kind == DBG_VAR_CONST_VAL) {
                    vattrs.push_back(dib.make_sdata(DW_AT_const_value, v.const_val));
                } else if (v.kind == DBG_VAR_STATIC_SYM) {
                    uint32_t sid = (uint32_t)v.rbp_off;
                    if (sid < tu.syms.size()) {
                        emitted_static_syms.insert(sid);
                        RelocSymKind rk = RelocSymKind::ExistingSec;
                        uint32_t rid = 0;
                        int64_t radd = 0;
                        if (resolve_var_elf_target(tu, wave, elf, tu.syms[sid], rk, rid, radd)) {
                            vattrs.push_back(dib.make_exprloc_addr(DW_AT_location, rk, rid, radd));
                        }
                    }
                } else if (v.reg_dwarf != 0xFFu) {
                    std::vector<uint8_t> expr;
                    if (v.reg_dwarf < 32u) {
                        expr.push_back((uint8_t)(DW_OP_reg0 + v.reg_dwarf));
                    } else {
                        expr.push_back(DW_OP_regx);
                        append_uleb128(expr, v.reg_dwarf);
                    }
                    vattrs.push_back(dib.make_exprloc(DW_AT_location, std::move(expr)));
                } else {
                    std::vector<uint8_t> expr;
                    expr.push_back(DW_OP_fbreg);
                    append_sleb128(expr, v.rbp_off);
                    vattrs.push_back(dib.make_exprloc(DW_AT_location, std::move(expr)));
                }

                dib.emit_die(vtag, DW_CHILDREN_no, vattrs);
            }
            append_u8(dib.info, 0u); // end of subprogram children
        }
    }

    // 4. Global & file-scope static variables + TU-local typedefs (full -g mode only)
    if (!line_only) {
        uint32_t typedefs_emitted = 0;
        for (uint32_t sid = 0; sid < tu.syms.size(); sid++) {
            const SymRec& sr = tu.syms[sid];
            if (sr.kind == SYM_VAR && sr.is_defined != 0u && sr.linkage != LINK_LOCAL &&
                sr.section != SEC_UNDEF && sr.section != SEC_REGVAR)
            {
                if (emitted_static_syms.count(sid) != 0u) continue;
                std::string_view vnm = sym_c_name(tu, wave, sr);
                if (vnm.empty()) continue;
                if (vnm.size() >= 2 && vnm[0] == '.' && vnm[1] == 'L') continue;
                if (vnm == "__func__" || vnm == "__FUNCTION__" || vnm == "__PRETTY_FUNCTION__") continue;

                RelocSymKind rk = RelocSymKind::ExistingSec;
                uint32_t rid = 0;
                int64_t radd = 0;
                if (!resolve_var_elf_target(tu, wave, elf, sr, rk, rid, radd)) continue;

                std::vector<AttrVal> gattrs;
                gattrs.reserve(5);
                gattrs.push_back(dib.make_strp(DW_AT_name, vnm));
                uint8_t gcm = (uint8_t)(sr.const_mask & 0x3Fu);
                if (is_valid_type_for_ref(tu, sr.type_id, gcm)) {
                    gattrs.push_back(dib.make_type_ref4(tu, sr.type_id, gcm));
                }
                if (sr.linkage != LINK_STATIC) {
                    gattrs.push_back(dib.make_flag_present(DW_AT_external));
                }
                gattrs.push_back(dib.make_exprloc_addr(DW_AT_location, rk, rid, radd));
                dib.emit_die(DW_TAG_variable, DW_CHILDREN_no, gattrs);
            } else if (sr.kind == SYM_TYPEDEF && (sr.name_off & DBG_LOC_PCH_BIT) == 0u && typedefs_emitted < 512u) {
                std::string_view tnm = read_tu_str(tu, wave, sr.name_off, sr.name_len);
                uint8_t tcm = (uint8_t)(sr.const_mask & 0x3Fu);
                if (!tnm.empty() && is_valid_type_for_ref(tu, sr.type_id, tcm)) {
                    std::vector<AttrVal> tattrs;
                    tattrs.push_back(dib.make_strp(DW_AT_name, tnm));
                    tattrs.push_back(dib.make_type_ref4(tu, sr.type_id, tcm));
                    dib.emit_die(DW_TAG_typedef, DW_CHILDREN_no, tattrs);
                    typedefs_emitted++;
                }
            }
        }

        // 5. Drain on-demand type worklist (0-recursion, 100% cycle-safe!)
        for (size_t wi = 0; wi < dib.type_worklist.size(); wi++) {
            emit_queued_type_die(dib.type_worklist[wi], tu, wave, tag_names, enum_vals, dib);
        }

        // 6. Backpatch all DW_FORM_ref4 CU-relative offsets
        for (const auto& p : dib.ref4_patches) {
            auto it = dib.type_die_off.find(p.target_tkey);
            if (it != dib.type_die_off.end() && it->second != 0u) {
                patch_u32(dib.info, p.info_pos, it->second);
            }
        }
    }

    // End of DW_TAG_compile_unit children
    append_u8(dib.info, 0u);
    patch_u32(dib.info, 0, (uint32_t)(dib.info.size() - 4u));
}

// ============================================================
// ELF64 ET_REL Object Injector (Preserves 100% of Original Sections)
// ============================================================
struct DebugSecPayload {
    const char* name       = "";
    uint64_t    sh_flags   = 0;
    uint64_t    sh_align   = 1;
    uint64_t    sh_entsize = 0;
    std::vector<uint8_t>      data;
    std::vector<PendingReloc> relocs;
};

static bool serialize_injected_elf(
    const InputElfView& in,
    const DebugSecPayload secs[DBG_SLOT_COUNT],
    std::vector<uint8_t>& out,
    std::string* err)
{
    // 1. Identify any existing sections referenced by DWARF relocs that lack an STT_SECTION symbol
    std::vector<uint32_t> extra_existing_sec_syms;
    std::unordered_map<uint32_t, uint32_t> existing_sec_to_sym;
    for (uint32_t i = 0; i < in.nsh; i++) {
        if (in.sec_sym_idx[i] != 0u) existing_sec_to_sym[i] = in.sec_sym_idx[i];
    }
    for (uint32_t d = 0; d < DBG_SLOT_COUNT; d++) {
        for (const auto& r : secs[d].relocs) {
            if (r.kind == RelocSymKind::ExistingSec) {
                if (r.id >= in.nsh) {
                    if (err) *err = "dwarf_builder: relocation references invalid section index";
                    return false;
                }
                if (existing_sec_to_sym.find(r.id) == existing_sec_to_sym.end()) {
                    existing_sec_to_sym[r.id] = 0u; // placeholder, assigned below
                    extra_existing_sec_syms.push_back(r.id);
                }
            }
        }
    }

    // 2. Build updated .symtab by inserting new local STT_SECTION symbols right before orig first_global
    const uint32_t orig_fg = in.first_global;
    const uint32_t num_added_locals = (uint32_t)extra_existing_sec_syms.size() + DBG_SLOT_COUNT;
    const uint32_t new_fg = orig_fg + num_added_locals;
    const uint32_t new_nsyms = in.nsyms + num_added_locals;

    std::vector<elf64::Sym> new_syms(new_nsyms);
    if (orig_fg > 0) {
        std::memcpy(new_syms.data(), in.syms, (size_t)orig_fg * sizeof(elf64::Sym));
    }
    uint32_t cur_loc = orig_fg;
    for (uint32_t orig_sh : extra_existing_sec_syms) {
        elf64::Sym s{};
        s.st_info  = elf64::STT_SECTION; // STB_LOCAL | STT_SECTION
        s.st_shndx = (uint16_t)orig_sh;
        new_syms[cur_loc] = s;
        existing_sec_to_sym[orig_sh] = cur_loc;
        cur_loc++;
    }
    uint32_t dbg_sec_shndx[DBG_SLOT_COUNT];
    uint32_t dbg_sec_sym[DBG_SLOT_COUNT];
    for (uint32_t d = 0; d < DBG_SLOT_COUNT; d++) {
        dbg_sec_shndx[d] = in.nsh + d;
        elf64::Sym s{};
        s.st_info  = elf64::STT_SECTION;
        s.st_shndx = (uint16_t)dbg_sec_shndx[d];
        new_syms[cur_loc] = s;
        dbg_sec_sym[d] = cur_loc;
        cur_loc++;
    }
    if (in.nsyms > orig_fg) {
        std::memcpy(new_syms.data() + new_fg, in.syms + orig_fg,
                    (size_t)(in.nsyms - orig_fg) * sizeof(elf64::Sym));
    }

    auto remap_orig_sym = [&](uint32_t s) -> uint32_t {
        return (s < orig_fg) ? s : (s + num_added_locals);
    };

    // 3. Resolve DWARF PendingRelocs into final elf64::Rela arrays
    std::vector<elf64::Rela> dbg_relas[DBG_SLOT_COUNT];
    uint32_t num_dbg_rela_secs = 0;
    for (uint32_t d = 0; d < DBG_SLOT_COUNT; d++) {
        if (secs[d].relocs.empty()) continue;
        num_dbg_rela_secs++;
        dbg_relas[d].reserve(secs[d].relocs.size());
        for (const auto& r : secs[d].relocs) {
            uint32_t sym_idx = 0;
            if (r.kind == RelocSymKind::ExistingSec) {
                sym_idx = existing_sec_to_sym[r.id];
            } else if (r.kind == RelocSymKind::NewDebugSec) {
                sym_idx = dbg_sec_sym[r.id];
            } else {
                sym_idx = remap_orig_sym(r.id);
            }
            dbg_relas[d].push_back(elf64::Rela{
                r.offset, ((uint64_t)sym_idx << 32) | (uint64_t)r.rtype, r.addend
            });
        }
    }

    // 4. Extend .shstrtab with new section names
    std::vector<char> new_shstr(in.shstr, in.shstr + in.shstr_sz);
    if (new_shstr.empty() || new_shstr.back() != '\0') new_shstr.push_back('\0');
    auto add_shstr = [&](const char* prefix, const char* nm) -> uint32_t {
        uint32_t off = (uint32_t)new_shstr.size();
        if (prefix && prefix[0]) {
            size_t pl = std::strlen(prefix);
            new_shstr.insert(new_shstr.end(), prefix, prefix + pl);
        }
        size_t nl = std::strlen(nm);
        new_shstr.insert(new_shstr.end(), nm, nm + nl);
        new_shstr.push_back('\0');
        return off;
    };

    uint32_t dbg_shname[DBG_SLOT_COUNT];
    uint32_t dbg_rela_shname[DBG_SLOT_COUNT] = {};
    for (uint32_t d = 0; d < DBG_SLOT_COUNT; d++) {
        dbg_shname[d] = add_shstr(nullptr, secs[d].name);
        if (!dbg_relas[d].empty()) {
            dbg_rela_shname[d] = add_shstr(".rela", secs[d].name);
        }
    }

    // 5. Serialize complete ELF64 output buffer
    const uint32_t total_shdrs = in.nsh + DBG_SLOT_COUNT + num_dbg_rela_secs;
    size_t est = in.sz + new_syms.size() * sizeof(elf64::Sym) + new_shstr.size() + 4096;
    for (uint32_t d = 0; d < DBG_SLOT_COUNT; d++) {
        est += secs[d].data.size() + dbg_relas[d].size() * sizeof(elf64::Rela) + 64;
    }

    out.clear();
    out.reserve(est);
    out.resize(sizeof(elf64::Ehdr), 0);

    auto pad_to = [&](uint64_t al) -> uint64_t {
        uint64_t pos = align_up64(out.size(), al);
        if (pos > out.size()) out.resize((size_t)pos, 0);
        return pos;
    };
    auto append_raw = [&](const void* ptr, size_t n) {
        if (n == 0) return;
        size_t pos = out.size();
        out.resize(pos + n);
        std::memcpy(out.data() + pos, ptr, n);
    };

    std::vector<elf64::Shdr> shdrs(total_shdrs);
    std::memset(shdrs.data(), 0, shdrs.size() * sizeof(elf64::Shdr));

    // Preserve all original sections 0 .. in.nsh - 1 at identical indices
    for (uint32_t i = 1; i < in.nsh; i++) {
        shdrs[i] = in.sh[i];
        if (i == in.symtab_idx) {
            shdrs[i].sh_offset    = pad_to(8);
            shdrs[i].sh_size      = new_syms.size() * sizeof(elf64::Sym);
            shdrs[i].sh_info      = new_fg;
            shdrs[i].sh_addralign = 8;
            shdrs[i].sh_entsize   = sizeof(elf64::Sym);
            append_raw(new_syms.data(), new_syms.size() * sizeof(elf64::Sym));
        } else if (i == in.eh->e_shstrndx) {
            shdrs[i].sh_offset    = pad_to(1);
            shdrs[i].sh_size      = new_shstr.size();
            shdrs[i].sh_addralign = 1;
            append_raw(new_shstr.data(), new_shstr.size());
        } else if (in.sh[i].sh_type == elf64::SHT_NOBITS) {
            shdrs[i].sh_offset = pad_to(16);
        } else if (in.sh[i].sh_type == elf64::SHT_RELA && in.sh[i].sh_link == in.symtab_idx) {
            uint32_t nr = (uint32_t)(in.sh[i].sh_size / sizeof(elf64::Rela));
            shdrs[i].sh_offset = pad_to(8);
            if (nr > 0) {
                const auto* orig_r = reinterpret_cast<const elf64::Rela*>(in.buf + in.sh[i].sh_offset);
                size_t pos = out.size();
                out.resize(pos + (size_t)nr * sizeof(elf64::Rela));
                auto* dst_r = reinterpret_cast<elf64::Rela*>(out.data() + pos);
                for (uint32_t r = 0; r < nr; r++) {
                    uint32_t osym  = (uint32_t)(orig_r[r].r_info >> 32);
                    uint32_t rtype = (uint32_t)(orig_r[r].r_info & 0xFFFFFFFFULL);
                    uint32_t nsym  = remap_orig_sym(osym);
                    dst_r[r] = elf64::Rela{orig_r[r].r_offset, ((uint64_t)nsym << 32) | rtype, orig_r[r].r_addend};
                }
            }
        } else {
            uint64_t al = in.sh[i].sh_addralign ? in.sh[i].sh_addralign : 1;
            if (al > 4096) al = 4096;
            shdrs[i].sh_offset = pad_to(al);
            if (in.sh[i].sh_size > 0) {
                append_raw(in.buf + in.sh[i].sh_offset, (size_t)in.sh[i].sh_size);
            }
        }
    }

    // Append new .debug_* content sections
    for (uint32_t d = 0; d < DBG_SLOT_COUNT; d++) {
        uint32_t idx = dbg_sec_shndx[d];
        shdrs[idx].sh_name      = dbg_shname[d];
        shdrs[idx].sh_type      = elf64::SHT_PROGBITS;
        shdrs[idx].sh_flags     = secs[d].sh_flags;
        shdrs[idx].sh_addralign = secs[d].sh_align;
        shdrs[idx].sh_entsize   = secs[d].sh_entsize;
        shdrs[idx].sh_offset    = pad_to(secs[d].sh_align);
        shdrs[idx].sh_size      = secs[d].data.size();
        append_raw(secs[d].data.data(), secs[d].data.size());
    }

    // Append new .rela.debug_* sections
    uint32_t ridx = in.nsh + DBG_SLOT_COUNT;
    for (uint32_t d = 0; d < DBG_SLOT_COUNT; d++) {
        if (dbg_relas[d].empty()) continue;
        shdrs[ridx].sh_name      = dbg_rela_shname[d];
        shdrs[ridx].sh_type      = elf64::SHT_RELA;
        shdrs[ridx].sh_flags     = elf64::SHF_INFO_LINK;
        shdrs[ridx].sh_link      = in.symtab_idx;
        shdrs[ridx].sh_info      = dbg_sec_shndx[d];
        shdrs[ridx].sh_addralign = 8;
        shdrs[ridx].sh_entsize   = sizeof(elf64::Rela);
        shdrs[ridx].sh_offset    = pad_to(8);
        shdrs[ridx].sh_size      = dbg_relas[d].size() * sizeof(elf64::Rela);
        append_raw(dbg_relas[d].data(), dbg_relas[d].size() * sizeof(elf64::Rela));
        ridx++;
    }

    uint64_t shoff = pad_to(8);
    append_raw(shdrs.data(), shdrs.size() * sizeof(elf64::Shdr));

    elf64::Ehdr eh = *in.eh;
    eh.e_shoff = shoff;
    eh.e_shnum = (uint16_t)total_shdrs;
    std::memcpy(out.data(), &eh, sizeof(elf64::Ehdr));
    return true;
}

// ============================================================
// Core Single-TU Injection Entry (uses pre-built WaveSourceResolver)
// ============================================================
static bool inject_dwarf_single_tu(
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    const WaveSourceResolver& resolver,
    int8_t tu_pch_id,
    const uint8_t* in_elf,
    size_t in_elf_sz,
    std::vector<uint8_t>& out_elf,
    std::string* err_out)
{
    InputElfView elf;
    if (!elf.parse(in_elf, in_elf_sz, err_out)) return false;

    const std::string primary = tu.primary_file.empty() ? std::string("<input>") : tu.primary_file;
    const std::string compdir = tu.comp_dir.empty() ? std::string(".") : tu.comp_dir;
    LineFileTable lft(compdir, primary);

    // 1. Resolve all live functions against in_elf .symtab + resolve their line samples
    std::vector<ResolvedFunc> funcs;
    funcs.reserve(tu.funcs.size());
    for (const auto& f : tu.funcs) {
        if (f.code_len == 0 || f.sym_id >= tu.syms.size()) continue;
        const SymRec& fsym = tu.syms[f.sym_id];
        std::string_view cname = sym_c_name(tu, wave, fsym);
        std::string_view ename = sym_elf_name(tu, wave, fsym);

        ResolvedFunc rf;
        rf.rec         = &f;
        rf.sym_id      = f.sym_id;
        rf.name        = std::string(cname);
        rf.is_external = (fsym.linkage != LINK_STATIC);
        rf.elf_shndx   = elf.text_shndx;
        rf.elf_code_off = f.code_off;
        rf.elf_code_len = f.code_len;

        // Match exact ELF STT_FUNC symbol offset (handles elf_merge .text shifts & custom exec sections!)
        if (!ename.empty()) {
            auto it = elf.func_syms.find(ename);
            if (it != elf.func_syms.end() && !it->second.empty()) {
                const ElfSymInfo* best = &it->second[0];
                for (const auto& cand : it->second) {
                    if (cand.value == f.code_off && (cand.size == 0 || cand.size == f.code_len)) {
                        best = &cand;
                        break;
                    }
                    if (cand.size == f.code_len) best = &cand;
                }
                rf.elf_shndx    = best->shndx;
                rf.elf_code_off = best->value;
                if (best->size > 0) rf.elf_code_len = best->size;
            }
        }
        if (rf.elf_shndx == 0 || rf.elf_shndx >= elf.nsh) continue;
        uint64_t sec_sz = elf.sh[rf.elf_shndx].sh_size;
        if (rf.elf_code_off >= sec_sz) continue;
        if (rf.elf_code_off + rf.elf_code_len > sec_sz) {
            rf.elf_code_len = sec_sz - rf.elf_code_off;
        }
        if (rf.elf_code_len == 0) continue;

        if (f.decl_loc != 0u) {
            ResolvedLoc dl = resolver.resolve(tu, f.decl_loc, tu_pch_id);
            if (dl.valid && dl.line > 0u) {
                rf.decl_file = lft.get_or_add_file(dl.file);
                rf.decl_line = dl.line;
            }
        }

        // Gather, sort, and deduplicate line samples
        std::vector<GpuLineSample> raw_samples;
        if (f.line_count > 0 && f.line_start < tu.line_samples.size()) {
            uint32_t end = std::min<uint32_t>(f.line_start + f.line_count, (uint32_t)tu.line_samples.size());
            raw_samples.assign(tu.line_samples.begin() + f.line_start, tu.line_samples.begin() + end);
            std::stable_sort(raw_samples.begin(), raw_samples.end(), [](const GpuLineSample& a, const GpuLineSample& b) {
                return a.code_off < b.code_off;
            });
        }

        // If first sample starts after offset 0 and we have a decl_loc, emit prologue entry at offset 0
        if ((raw_samples.empty() || raw_samples[0].code_off > 0u) && rf.decl_line > 0u) {
            rf.samples.push_back(ResolvedSample{0u, rf.decl_file ? rf.decl_file : 1u, rf.decl_line, 1u, false});
        }

        for (size_t si = 0; si < raw_samples.size(); ) {
            uint32_t coff = raw_samples[si].code_off;
            if (coff >= rf.elf_code_len) coff = (uint32_t)(rf.elf_code_len - 1u);
            bool any_prol = false;
            uint32_t last_tagged = raw_samples[si].tagged_pp_off;
            while (si < raw_samples.size()) {
                uint32_t next_coff = raw_samples[si].code_off;
                if (next_coff >= rf.elf_code_len) next_coff = (uint32_t)(rf.elf_code_len - 1u);
                if (next_coff != coff) break;
                if ((raw_samples[si].tagged_pp_off & DBG_LOC_PROLOGUE_END) != 0u) any_prol = true;
                if ((raw_samples[si].tagged_pp_off & ~DBG_LOC_PROLOGUE_END) != 0u) last_tagged = raw_samples[si].tagged_pp_off;
                si++;
            }
            ResolvedLoc rl = resolver.resolve(tu, last_tagged, tu_pch_id);
            if (!rl.valid || rl.line == 0u) continue;
            uint32_t fidx = lft.get_or_add_file(rl.file);
            if (!rf.samples.empty() && !any_prol) {
                const auto& prev = rf.samples.back();
                if (prev.file_idx == fidx && prev.line == rl.line && prev.col == rl.col) continue;
            }
            rf.samples.push_back(ResolvedSample{coff, fidx, rl.line, rl.col, any_prol});
        }

        // Ensure every function has at least 1 line sample so addr2line/gdb always resolve it
        if (rf.samples.empty()) {
            rf.samples.push_back(ResolvedSample{0u, rf.decl_file ? rf.decl_file : 1u, rf.decl_line ? rf.decl_line : 1u, 1u, false});
        }

        funcs.push_back(std::move(rf));
    }

    std::stable_sort(funcs.begin(), funcs.end(), [](const ResolvedFunc& a, const ResolvedFunc& b) {
        if (a.elf_shndx != b.elf_shndx) return a.elf_shndx < b.elf_shndx;
        return a.elf_code_off < b.elf_code_off;
    });

    // 2. Build .debug_info (which also registers any additional var decl files into lft & populates .debug_abbrev + .debug_str!)
    DebugInfoBuilder dib;
    build_debug_info(tu, wave, resolver, tu_pch_id, elf, lft, funcs, dib);

    // 3. Build .debug_line, .debug_aranges, .debug_frame
    DebugSecPayload secs[DBG_SLOT_COUNT];
    secs[DBG_SLOT_ABBREV].name     = ".debug_abbrev";
    secs[DBG_SLOT_ABBREV].sh_align = 1;
    secs[DBG_SLOT_ABBREV].data     = dib.abbrev.serialize();

    secs[DBG_SLOT_STR].name       = ".debug_str";
    secs[DBG_SLOT_STR].sh_flags   = kShfMerge | kShfStrings;
    secs[DBG_SLOT_STR].sh_align   = 1;
    secs[DBG_SLOT_STR].sh_entsize = 1;
    secs[DBG_SLOT_STR].data       = std::move(dib.strpool.bytes);

    secs[DBG_SLOT_LINE].name     = ".debug_line";
    secs[DBG_SLOT_LINE].sh_align = 1;
    build_debug_line(lft, funcs, secs[DBG_SLOT_LINE].data, secs[DBG_SLOT_LINE].relocs);

    secs[DBG_SLOT_INFO].name     = ".debug_info";
    secs[DBG_SLOT_INFO].sh_align = 1;
    secs[DBG_SLOT_INFO].data     = std::move(dib.info);
    secs[DBG_SLOT_INFO].relocs   = std::move(dib.relocs);

    secs[DBG_SLOT_ARANGES].name     = ".debug_aranges";
    secs[DBG_SLOT_ARANGES].sh_align = 1;
    build_debug_aranges(elf, secs[DBG_SLOT_ARANGES].data, secs[DBG_SLOT_ARANGES].relocs);

    secs[DBG_SLOT_FRAME].name     = ".debug_frame";
    secs[DBG_SLOT_FRAME].sh_align = 8;
    build_debug_frame(funcs, secs[DBG_SLOT_FRAME].data, secs[DBG_SLOT_FRAME].relocs);

    // 4. Inject into ELF64 ET_REL object
    return serialize_injected_elf(elf, secs, out_elf, err_out);
}

} // namespace

bool inject_dwarf_into_elf64_obj(
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    const PpSourceMapSnapshot* pp_smap,
    const GpuVfs* vfs,
    int8_t tu_pch_id,
    const uint8_t* in_elf,
    size_t in_elf_sz,
    std::vector<uint8_t>& out_elf,
    std::string* err_out)
{
    WaveSourceResolver resolver(wave, pp_smap, vfs);
    return inject_dwarf_single_tu(tu, wave, resolver, tu_pch_id, in_elf, in_elf_sz, out_elf, err_out);
}

bool inject_dwarf_wave_parallel(
    const WaveDebugSnapshot& wave,
    const PpSourceMapSnapshot* pp_smap,
    const GpuVfs* vfs,
    const int8_t* tu_pch_ids,
    const std::vector<const uint8_t*>& in_elf_ptrs,
    const std::vector<uint32_t>& in_elf_sizes,
    std::vector<std::vector<uint8_t>>& out_elfs,
    std::string* err_out)
{
    const size_t n = wave.tus.size();
    if (in_elf_ptrs.size() != n || in_elf_sizes.size() != n) {
        if (err_out) *err_out = "dwarf_builder: wave array size mismatch";
        return false;
    }
    out_elfs.clear();
    out_elfs.resize(n);
    if (n == 0) return true;

    WaveSourceResolver resolver(wave, pp_smap, vfs);

    unsigned nthr = std::thread::hardware_concurrency();
    if (nthr == 0) nthr = 4;
    if (nthr > 16) nthr = 16;
    if (n < nthr) nthr = (unsigned)n;

    if (nthr <= 1) {
        for (size_t i = 0; i < n; i++) {
            if (!in_elf_ptrs[i] || in_elf_sizes[i] == 0) continue;
            int8_t pch_id = tu_pch_ids ? tu_pch_ids[i] : (int8_t)-1;
            if (!inject_dwarf_single_tu(wave.tus[i], wave, resolver, pch_id,
                                        in_elf_ptrs[i], in_elf_sizes[i], out_elfs[i], err_out)) {
                return false;
            }
        }
        return true;
    }

    std::atomic<size_t> next_idx{0};
    std::atomic<bool>   failed{false};
    std::mutex          err_mu;
    std::string         first_err;

    std::vector<std::thread> workers;
    workers.reserve(nthr);
    for (unsigned t = 0; t < nthr; t++) {
        workers.emplace_back([&]() {
            while (!failed.load(std::memory_order_relaxed)) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                if (!in_elf_ptrs[i] || in_elf_sizes[i] == 0) continue;
                int8_t pch_id = tu_pch_ids ? tu_pch_ids[i] : (int8_t)-1;
                std::string local_err;
                if (!inject_dwarf_single_tu(wave.tus[i], wave, resolver, pch_id,
                                            in_elf_ptrs[i], in_elf_sizes[i], out_elfs[i], &local_err)) {
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err.empty()) first_err = std::move(local_err);
                    break;
                }
            }
        });
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    if (failed.load()) {
        if (err_out) *err_out = first_err;
        return false;
    }
    return true;
}

} // namespace gpucc::dwarf
