#include "core/elf_format.hpp"
#include "driver/vram_obj_view.hpp"
#include "linker/kernel/gpu_kernel_link.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

namespace {

struct SynthSec {
    std::string          name;
    uint32_t             sh_type  = elf64::SHT_PROGBITS;
    uint64_t             sh_flags = elf64::SHF_ALLOC;
    uint64_t             sh_align = 16;
    uint64_t             nobits_sz = 0;
    std::vector<uint8_t> data;
};

struct SynthSym {
    std::string name;
    uint16_t    shndx = 0;
    uint8_t     bind  = elf64::STB_GLOBAL;
    uint8_t     type  = elf64::STT_NOTYPE;
    uint8_t     other = 0;
    uint64_t    value = 0;
    uint64_t    size  = 0;
};

struct SynthRela {
    uint32_t target_sec = 1;
    uint32_t sym_idx    = 0;
    uint32_t r_type     = 2; // R_X86_64_PC32
    uint64_t r_offset   = 0;
    int64_t  r_addend   = -4;
};

struct SynthObjPair {
    std::vector<uint8_t>          elf_bytes;
    std::vector<VramViewSecDesc>  vsecs;
    std::vector<VramViewSymDesc>  vsyms;
    std::vector<VramViewRelaDesc> vrelas;
    std::vector<char>             shstrtab;
    std::vector<char>             strtab;
    uint8_t*                      d_payload = nullptr;
    VramObjView                   view{};

    ~SynthObjPair() {
        if (d_payload) {
            cudaFree(d_payload);
            d_payload = nullptr;
        }
    }
};

static size_t align16(size_t v) { return (v + 15u) & ~size_t(15u); }

// Build BOTH a canonical ELF64 ET_REL blob AND a matching VramObjView with VRAM section payloads!
static bool build_synth_pair(
    const std::vector<SynthSec>& secs_in,
    const std::vector<SynthSym>& local_syms,
    const std::vector<SynthSym>& global_syms,
    const std::vector<SynthRela>& relas_in,
    uint64_t view_id,
    SynthObjPair& out)
{
    const uint32_t n_alloc = (uint32_t)secs_in.size(); // secs 1..n_alloc
    // 1. Pack section payloads on GPU VRAM for VramObjView
    std::vector<uint64_t> pay_offs(n_alloc + 1, 0);
    std::vector<uint8_t> h_pay;
    for (uint32_t i = 0; i < n_alloc; ++i) {
        const auto& sc = secs_in[i];
        if (sc.sh_type != elf64::SHT_NOBITS && !sc.data.empty()) {
            size_t off = align16(h_pay.size());
            h_pay.resize(off + sc.data.size(), 0);
            std::memcpy(h_pay.data() + off, sc.data.data(), sc.data.size());
            pay_offs[i + 1] = off;
        }
    }
    if (!h_pay.empty()) {
        if (cudaMalloc(&out.d_payload, h_pay.size()) != cudaSuccess) return false;
        if (cudaMemcpy(out.d_payload, h_pay.data(), h_pay.size(), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }

    // 2. Build VramObjView shstrtab & secs[0..n_alloc]
    out.shstrtab.clear();
    out.shstrtab.push_back('\0');
    out.vsecs.resize(n_alloc + 1);
    out.vsecs[0] = {0, 0, elf64::SHT_NULL, 0, 0, 0, 0, 0, nullptr};
    for (uint32_t i = 0; i < n_alloc; ++i) {
        const auto& sc = secs_in[i];
        uint32_t noff = (uint32_t)out.shstrtab.size();
        out.shstrtab.insert(out.shstrtab.end(), sc.name.begin(), sc.name.end());
        out.shstrtab.push_back('\0');
        uint64_t sz = (sc.sh_type == elf64::SHT_NOBITS) ? sc.nobits_sz : sc.data.size();
        const uint8_t* dp = (sc.sh_type != elf64::SHT_NOBITS && sz > 0) ? (out.d_payload + pay_offs[i + 1]) : nullptr;
        out.vsecs[i + 1] = {noff, (uint32_t)sc.name.size(), sc.sh_type, 0, sc.sh_flags, sz, sc.sh_align, pay_offs[i + 1], dp};
    }

    // 3. Build VramObjView strtab & syms (0=UNDEF, 1..n_alloc=STT_SECTION, then locals, then globals)
    out.strtab.clear();
    out.strtab.push_back('\0');
    out.vsyms.clear();
    out.vsyms.push_back({0, 0, 0, 0, 0, 0, {0, 0, 0}, 0, 0});
    for (uint32_t i = 1; i <= n_alloc; ++i) {
        out.vsyms.push_back({0, 0, (uint16_t)i, elf64::STB_LOCAL, elf64::STT_SECTION, 0, {0, 0, 0}, 0, 0});
    }
    auto push_sym = [&](const SynthSym& s) {
        uint32_t noff = 0;
        if (!s.name.empty()) {
            noff = (uint32_t)out.strtab.size();
            out.strtab.insert(out.strtab.end(), s.name.begin(), s.name.end());
            out.strtab.push_back('\0');
        }
        out.vsyms.push_back({noff, (uint32_t)s.name.size(), s.shndx, s.bind, s.type, s.other, {0, 0, 0}, s.value, s.size});
    };
    for (const auto& s : local_syms) push_sym(s);
    uint32_t sym_local_cnt = (uint32_t)out.vsyms.size();
    for (const auto& s : global_syms) push_sym(s);

    // 4. Build VramObjView relas grouped by target_sec ascending (matching ELF .rela.<sec> order!)
    out.vrelas.clear();
    std::vector<std::vector<SynthRela>> relas_by_sec(n_alloc + 1);
    for (const auto& r : relas_in) {
        if (r.target_sec >= 1 && r.target_sec <= n_alloc) relas_by_sec[r.target_sec].push_back(r);
    }
    for (uint32_t si = 1; si <= n_alloc; ++si) {
        for (const auto& r : relas_by_sec[si]) {
            out.vrelas.push_back({r.target_sec, r.sym_idx, r.r_type, 0, r.r_offset, r.r_addend});
        }
    }

    out.view.version       = VRAM_OBJ_VIEW_VERSION;
    out.view.tu_index      = (uint32_t)view_id;
    out.view.view_id       = view_id;
    out.view.slab_generation = 1;
    out.view.num_secs      = (uint32_t)out.vsecs.size();
    out.view.num_syms      = (uint32_t)out.vsyms.size();
    out.view.sym_local_cnt = sym_local_cnt;
    out.view.num_relas     = (uint32_t)out.vrelas.size();
    out.view.shstrtab_sz   = (uint32_t)out.shstrtab.size();
    out.view.strtab_sz     = (uint32_t)out.strtab.size();
    out.view.secs          = out.vsecs.data();
    out.view.syms          = out.vsyms.data();
    out.view.relas         = out.vrelas.empty() ? nullptr : out.vrelas.data();
    out.view.shstrtab      = out.shstrtab.data();
    out.view.strtab        = out.strtab.data();
    out.view.valid         = true;

    // 5. Emit equivalent canonical ELF64 ET_REL blob
    std::vector<char> elf_shstr = out.shstrtab;
    auto add_shstr = [&](const std::string& s) -> uint32_t {
        uint32_t off = (uint32_t)elf_shstr.size();
        elf_shstr.insert(elf_shstr.end(), s.begin(), s.end());
        elf_shstr.push_back('\0');
        return off;
    };
    uint32_t shn_symtab = add_shstr(".symtab");
    uint32_t shn_strtab = add_shstr(".strtab");
    uint32_t shn_shstr  = add_shstr(".shstrtab");
    std::vector<uint32_t> rela_sec_ids;
    std::vector<uint32_t> rela_shnames;
    for (uint32_t si = 1; si <= n_alloc; ++si) {
        if (!relas_by_sec[si].empty()) {
            rela_sec_ids.push_back(si);
            rela_shnames.push_back(add_shstr(".rela" + secs_in[si - 1].name));
        }
    }

    uint32_t idx_symtab = n_alloc + 1;
    uint32_t idx_strtab = n_alloc + 2;
    uint32_t idx_shstr  = n_alloc + 3;
    uint32_t num_elf_secs = idx_shstr + 1 + (uint32_t)rela_sec_ids.size();

    std::vector<uint8_t>& buf = out.elf_bytes;
    buf.assign(sizeof(elf64::Ehdr), 0);
    std::vector<elf64::Shdr> shdrs(num_elf_secs);
    std::memset(shdrs.data(), 0, sizeof(elf64::Shdr) * num_elf_secs);

    for (uint32_t i = 0; i < n_alloc; ++i) {
        const auto& sc = secs_in[i];
        uint32_t si = i + 1;
        size_t off = align16(buf.size());
        if (sc.sh_type != elf64::SHT_NOBITS && !sc.data.empty()) {
            buf.resize(off + sc.data.size(), 0);
            std::memcpy(buf.data() + off, sc.data.data(), sc.data.size());
        }
        shdrs[si].sh_name      = out.vsecs[si].name_off;
        shdrs[si].sh_type      = sc.sh_type;
        shdrs[si].sh_flags     = sc.sh_flags;
        shdrs[si].sh_offset    = off;
        shdrs[si].sh_size      = out.vsecs[si].sh_size;
        shdrs[si].sh_addralign = sc.sh_align;
    }

    // .symtab
    size_t sym_off = align16(buf.size());
    buf.resize(sym_off + out.vsyms.size() * sizeof(elf64::Sym), 0);
    auto* esyms = reinterpret_cast<elf64::Sym*>(buf.data() + sym_off);
    for (size_t j = 0; j < out.vsyms.size(); ++j) {
        const auto& vs = out.vsyms[j];
        esyms[j].st_name  = vs.name_off;
        esyms[j].st_info  = (uint8_t)((vs.bind << 4) | (vs.type & 0xf));
        esyms[j].st_other = vs.other;
        esyms[j].st_shndx = vs.shndx;
        esyms[j].st_value = vs.value;
        esyms[j].st_size  = vs.size;
    }
    shdrs[idx_symtab] = {shn_symtab, elf64::SHT_SYMTAB, 0, 0, sym_off,
                         out.vsyms.size() * sizeof(elf64::Sym), idx_strtab, sym_local_cnt, 8, sizeof(elf64::Sym)};

    // .strtab
    size_t str_off = align16(buf.size());
    buf.resize(str_off + out.strtab.size(), 0);
    std::memcpy(buf.data() + str_off, out.strtab.data(), out.strtab.size());
    shdrs[idx_strtab] = {shn_strtab, elf64::SHT_STRTAB, 0, 0, str_off, out.strtab.size(), 0, 0, 1, 0};

    // .shstrtab
    size_t shs_off = align16(buf.size());
    buf.resize(shs_off + elf_shstr.size(), 0);
    std::memcpy(buf.data() + shs_off, elf_shstr.data(), elf_shstr.size());
    shdrs[idx_shstr] = {shn_shstr, elf64::SHT_STRTAB, 0, 0, shs_off, elf_shstr.size(), 0, 0, 1, 0};

    // .rela.*
    for (size_t ri = 0; ri < rela_sec_ids.size(); ++ri) {
        uint32_t tsec = rela_sec_ids[ri];
        const auto& vec = relas_by_sec[tsec];
        size_t roff = align16(buf.size());
        buf.resize(roff + vec.size() * sizeof(elf64::Rela), 0);
        auto* er = reinterpret_cast<elf64::Rela*>(buf.data() + roff);
        for (size_t k = 0; k < vec.size(); ++k) {
            er[k].r_offset = vec[k].r_offset;
            er[k].r_info   = ((uint64_t)vec[k].sym_idx << 32) | (uint64_t)vec[k].r_type;
            er[k].r_addend = vec[k].r_addend;
        }
        uint32_t rsec_idx = idx_shstr + 1 + (uint32_t)ri;
        shdrs[rsec_idx] = {rela_shnames[ri], elf64::SHT_RELA, elf64::SHF_INFO_LINK, 0, roff,
                           vec.size() * sizeof(elf64::Rela), idx_symtab, tsec, 8, sizeof(elf64::Rela)};
    }

    size_t shdr_off = align16(buf.size());
    buf.resize(shdr_off + shdrs.size() * sizeof(elf64::Shdr), 0);
    std::memcpy(buf.data() + shdr_off, shdrs.data(), shdrs.size() * sizeof(elf64::Shdr));

    auto* eh = reinterpret_cast<elf64::Ehdr*>(buf.data());
    eh->e_ident[0] = 0x7F; eh->e_ident[1] = 'E'; eh->e_ident[2] = 'L'; eh->e_ident[3] = 'F';
    eh->e_ident[4] = 2; eh->e_ident[5] = 1; eh->e_ident[6] = 1;
    eh->e_type      = elf64::ET_REL;
    eh->e_machine   = elf64::EM_X86_64;
    eh->e_version   = 1;
    eh->e_shoff     = shdr_off;
    eh->e_ehsize    = sizeof(elf64::Ehdr);
    eh->e_shentsize = sizeof(elf64::Shdr);
    eh->e_shnum     = (uint16_t)num_elf_secs;
    eh->e_shstrndx  = (uint16_t)idx_shstr;
    out.view.elf_size = (uint32_t)buf.size();
    return true;
}

static int test_experiments_env_parser() {
    unsetenv("GPUCC_EXPERIMENTS");
    CHECK(!gpucc_exp_views_enabled());
    setenv("GPUCC_EXPERIMENTS", "none", 1);
    CHECK(!gpucc_exp_views_enabled());
    setenv("GPUCC_EXPERIMENTS", "views", 1);
    CHECK(gpucc_exp_views_enabled());
    setenv("GPUCC_EXPERIMENTS", "parse, views, writev", 1);
    CHECK(gpucc_exp_views_enabled());
    setenv("GPUCC_EXPERIMENTS", "views,none", 1);
    CHECK(!gpucc_exp_views_enabled());
    setenv("GPUCC_EXPERIMENTS", "none,views", 1);
    CHECK(!gpucc_exp_views_enabled());
    setenv("GPUCC_EXPERIMENTS", "views_extra", 1);
    CHECK(!gpucc_exp_views_enabled());
    unsetenv("GPUCC_EXPERIMENTS");
    return 0;
}

// Exercises:
// - Duplicate STB_LOCAL names across TUs ("dup_local_fn", "dup_local_var")
// - STB_WEAK override by STB_GLOBAL ("weak_hook")
// - SHN_ABS ("abs_magic_const" = 0x12345678)
// - SHN_COMMON ("common_shared_buf" size=64, align=16)
// - SHT_NOBITS (.bss size=128)
// - Custom kernel sections: .init.text, __ksymtab_gpl, __ex_table, .orc_unwind, .data..percpu
// - Negative signed r_addend (-4 for PC32/PLT32, -16 for R_X86_64_64)
// - Lazy archive member extraction referenced by a VramObjView undefined symbol ("lazy_ar_fn")
static int test_vram_view_parity_and_link_equivalence() {
    using namespace gpucc::klink;
    static constexpr uint16_t kShnAbs    = 0xfff1;
    static constexpr uint16_t kShnCommon = 0xfff2;

    // TU 0 (VramObjView): _start calls dup_local_fn, weak_hook, lazy_ar_fn; references abs_magic_const, common_shared_buf, .bss, custom kernel sections!
    std::vector<SynthSec> s0 = {
        {".text",          elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16, 0,
         {0xe8, 0, 0, 0, 0,  0xe8, 0, 0, 0, 0,  0xe8, 0, 0, 0, 0,  0xc3,   // _start (0..15)
          0xb8, 1, 0, 0, 0,  0xc3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,            // dup_local_fn (16..31)
          0xb8, 7, 0, 0, 0,  0xc3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},          // weak_hook (32..47)
        {".rodata",        elf64::SHT_PROGBITS, elf64::SHF_ALLOC, 16, 0, {1, 2, 3, 4, 5, 6, 7, 8}},
        {".data",          elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_WRITE, 16, 0,
         std::vector<uint8_t>(24, 0)}, // 3x 64-bit reloc slots (abs, common, bss)
        {".bss",           elf64::SHT_NOBITS,   elf64::SHF_ALLOC | elf64::SHF_WRITE, 16, 128, {}},
        {".init.text",     elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16, 0, {0x90, 0xc3}},
        {"__ksymtab_gpl",  elf64::SHT_PROGBITS, elf64::SHF_ALLOC, 8, 0, std::vector<uint8_t>(8, 0)},
        {"__ex_table",     elf64::SHT_PROGBITS, elf64::SHF_ALLOC, 4, 0, std::vector<uint8_t>(8, 0)},
        {".orc_unwind",    elf64::SHT_PROGBITS, elf64::SHF_ALLOC, 2, 0, {0x11, 0x22, 0x33, 0x44}},
        {".data..percpu",  elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_WRITE, 8, 0, {0xaa, 0xbb, 0xcc, 0xdd, 0, 0, 0, 0}},
    };
    // Section syms are indices 1..9 (n_alloc = 9)
    // Locals start at 10:
    //   10: dup_local_fn (.text + 16)
    //   11: dup_local_var (.bss + 16)
    //   12: init_helper (.init.text + 0)
    //   13: pcpu_slot (.data..percpu + 0)
    std::vector<SynthSym> loc0 = {
        {"dup_local_fn",  1, elf64::STB_LOCAL, elf64::STT_FUNC,   0, 16, 6},
        {"dup_local_var", 4, elf64::STB_LOCAL, elf64::STT_OBJECT, 0, 16, 8},
        {"init_helper",   5, elf64::STB_LOCAL, elf64::STT_FUNC,   0,  0, 2},
        {"pcpu_slot",     9, elf64::STB_LOCAL, elf64::STT_OBJECT, 0,  0, 8},
    };
    // Globals start at 14:
    //   14: _start (.text + 0)
    //   15: weak_hook (STB_WEAK, .text + 32)
    //   16: abs_magic_const (SHN_ABS = 0x12345678)
    //   17: common_shared_buf (SHN_COMMON align=16 size=64)
    //   18: lazy_ar_fn (SHN_UNDEF)
    std::vector<SynthSym> glb0 = {
        {"_start",            1,          elf64::STB_GLOBAL, elf64::STT_FUNC,   0, 0,          16},
        {"weak_hook",         1,          elf64::STB_WEAK,   elf64::STT_FUNC,   0, 32,          6},
        {"abs_magic_const",   kShnAbs,    elf64::STB_GLOBAL, elf64::STT_NOTYPE, 0, 0x12345678,  0},
        {"common_shared_buf", kShnCommon, elf64::STB_GLOBAL, elf64::STT_OBJECT, 0, 16,         64},
        {"lazy_ar_fn",        0,          elf64::STB_GLOBAL, elf64::STT_NOTYPE, 0, 0,           0},
    };
    std::vector<SynthRela> rel0 = {
        {1, 10, 4,  1, -4},  // call dup_local_fn (PLT32, negative addend -4)
        {1, 15, 4,  6, -4},  // call weak_hook (overridden by TU 1 strong global!)
        {1, 18, 2, 11, -4},  // call lazy_ar_fn (PC32, triggers lazy archive extraction!)
        {3, 16, 1,  0, -16}, // .data[0] = abs_magic_const - 16 (negative R_X86_64_64 addend!)
        {3, 17, 1,  8,  0},  // .data[8] = common_shared_buf
        {3, 11, 1, 16,  4},  // .data[16] = dup_local_var + 4 (.bss local sym)
        {6, 14, 1,  0,  0},  // __ksymtab_gpl -> _start
        {7, 12, 2,  0,  0},  // __ex_table -> init_helper (PC32)
    };

    SynthObjPair tu0;
    CHECK(build_synth_pair(s0, loc0, glb0, rel0, 1001, tu0));

    // TU 1 (VramObjView): SAME duplicate local names ("dup_local_fn", "dup_local_var") + STRONG override of "weak_hook"!
    std::vector<SynthSec> s1 = {
        {".text", elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16, 0,
         {0xb8, 42, 0, 0, 0, 0xc3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          0xe8, 0, 0, 0, 0,  0xc3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {".bss",  elf64::SHT_NOBITS, elf64::SHF_ALLOC | elf64::SHF_WRITE, 16, 32, {}},
    };
    // Section syms: 1..2; locals start at 3; globals start at 5
    std::vector<SynthSym> loc1 = {
        {"dup_local_fn",  1, elf64::STB_LOCAL, elf64::STT_FUNC,   0,  0, 6},
        {"dup_local_var", 2, elf64::STB_LOCAL, elf64::STT_OBJECT, 0,  8, 8},
    };
    std::vector<SynthSym> glb1 = {
        {"weak_hook", 1, elf64::STB_GLOBAL, elf64::STT_FUNC, 0, 16, 6}, // strong override!
    };
    std::vector<SynthRela> rel1 = {
        {1, 3, 2, 17, -4}, // weak_hook calls TU1's own dup_local_fn!
    };

    SynthObjPair tu1;
    CHECK(build_synth_pair(s1, loc1, glb1, rel1, 1002, tu1));

    // TU 2 (External host-only lazy archive member in group 0): defines "lazy_ar_fn"
    std::vector<SynthSec> s2 = {
        {".text", elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16, 0,
         {0xb8, 99, 0, 0, 0, 0xc3}},
    };
    std::vector<SynthSym> glb2 = {
        {"lazy_ar_fn", 1, elf64::STB_GLOBAL, elf64::STT_FUNC, 0, 0, 6},
    };
    SynthObjPair ar_used;
    CHECK(build_synth_pair(s2, {}, glb2, {}, 1003, ar_used));

    // TU 3 (External unreferenced lazy archive member in group 0): defines "unused_ar_fn" (must NOT be extracted!)
    std::vector<SynthSec> s3 = {
        {".text", elf64::SHT_PROGBITS, elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16, 0,
         {0xcc, 0xcc, 0xcc, 0xcc}},
    };
    std::vector<SynthSym> glb3 = {
        {"unused_ar_fn", 1, elf64::STB_GLOBAL, elf64::STT_FUNC, 0, 0, 4},
    };
    SynthObjPair ar_unused;
    CHECK(build_synth_pair(s3, {}, glb3, {}, 1004, ar_unused));

    // 1) Positive normalized tuple + GPU payload parity verification on TU 0 and TU 1
    std::string err;
    CHECK(verify_vram_view_against_elf64(tu0.view, tu0.elf_bytes.data(), tu0.elf_bytes.size(), "tu0.c", true, err));
    CHECK(verify_vram_view_against_elf64(tu1.view, tu1.elf_bytes.data(), tu1.elf_bytes.size(), "tu1.c", true, err));

    // 2) Negative parity checks: mutating addend, section flags, symbol bind, or VRAM payload MUST fail!
    {
        auto bad_relas = tu0.vrelas;
        bad_relas[0].r_addend = -8;
        VramObjView bad = tu0.view;
        bad.relas = bad_relas.data();
        std::string berr;
        CHECK(!verify_vram_view_against_elf64(bad, tu0.elf_bytes.data(), tu0.elf_bytes.size(), "tu0_bad_addend", false, berr));
    }
    {
        auto bad_syms = tu0.vsyms;
        bad_syms[15].bind = elf64::STB_GLOBAL; // was STB_WEAK
        VramObjView bad = tu0.view;
        bad.syms = bad_syms.data();
        std::string berr;
        CHECK(!verify_vram_view_against_elf64(bad, tu0.elf_bytes.data(), tu0.elf_bytes.size(), "tu0_bad_bind", false, berr));
    }
    {
        auto bad_secs = tu0.vsecs;
        bad_secs[4].d_ptr = tu0.d_payload; // SHT_NOBITS must have nullptr d_ptr!
        VramObjView bad = tu0.view;
        bad.secs = bad_secs.data();
        std::string berr;
        CHECK(!verify_vram_view_against_elf64(bad, tu0.elf_bytes.data(), tu0.elf_bytes.size(), "tu0_bad_nobits", false, berr));
    }

    // 3) Full kernel-linker equivalence: ELF64 path vs Direct VramObjView path MUST produce
    //    100% BYTE-FOR-BYTE IDENTICAL linked ELF output!
    const std::string lds = R"(
ENTRY(_start)
SECTIONS {
    . = 0xffffffff81000000;
    _text = .;
    .text : { *(.text) }
    .rodata : { *(.rodata*) }
    __ksymtab_gpl : { *(__ksymtab_gpl) }
    __ex_table : { *(__ex_table) }
    .orc_unwind : { *(.orc_unwind) }
    .data : { *(.data) }
    .data..percpu : { *(.data..percpu) }
    .init.text : { *(.init.text) }
    __bss_start = .;
    .bss : { *(.bss) *(COMMON) }
    _end = .;
}
)";

    KernelLinkOptions opt_elf;
    opt_elf.lds_text = lds;
    opt_elf.enable_kallsyms = false;
    opt_elf.enable_sorttable = false;
    opt_elf.build_id_sha1 = true;
    opt_elf.emit_symtab = true;
    opt_elf.memory_objects = {
        {"tu0.o",      tu0.elf_bytes.data(),       tu0.elf_bytes.size(),       true,  -1, nullptr, nullptr, 0, true},
        {"tu1.o",      tu1.elf_bytes.data(),       tu1.elf_bytes.size(),       true,  -1, nullptr, nullptr, 0, true},
        {"lib.a(u.o)", ar_used.elf_bytes.data(),   ar_used.elf_bytes.size(),   false,  0, nullptr, nullptr, 0, true},
        {"lib.a(n.o)", ar_unused.elf_bytes.data(), ar_unused.elf_bytes.size(), false,  0, nullptr, nullptr, 0, true},
    };

    KernelLinkOptions opt_view = opt_elf;
    opt_view.memory_objects = {
        // Pure-GPU TU 0 & TU 1 passed ONLY as VramObjView (data == nullptr, dev_data == nullptr!)
        {"tu0.o",      nullptr,                    tu0.elf_bytes.size(),       true,  -1, nullptr, &tu0.view, tu0.view.view_id, true},
        {"tu1.o",      nullptr,                    tu1.elf_bytes.size(),       true,  -1, nullptr, &tu1.view, tu1.view.view_id, true},
        // Mixed external lazy archive members on the existing ELF path in group 0!
        {"lib.a(u.o)", ar_used.elf_bytes.data(),   ar_used.elf_bytes.size(),   false,  0, nullptr, nullptr, 0, true},
        {"lib.a(n.o)", ar_unused.elf_bytes.data(), ar_unused.elf_bytes.size(), false,  0, nullptr, nullptr, 0, true},
    };

    KernelLinkResult res_elf, res_view;
    CHECK(gpu_kernel_link(opt_elf, res_elf, err));
    CHECK(gpu_kernel_link(opt_view, res_view, err));

    CHECK(res_elf.num_objects == 3); // tu0 + tu1 + ar_used (ar_unused NOT extracted!)
    CHECK(res_view.num_objects == 3);
    CHECK(res_elf.num_relocs == res_view.num_relocs);
    CHECK(res_elf.entry_vaddr == res_view.entry_vaddr);
    CHECK(res_elf.elf_bytes.size() == res_view.elf_bytes.size());
    CHECK(res_elf.elf_bytes == res_view.elf_bytes);

    return 0;
}

} // namespace

int main() {
    if (test_experiments_env_parser() != 0) return 1;
    if (test_vram_view_parity_and_link_equivalence() != 0) return 1;
    printf("ALL VRAM_OBJ_VIEW PARITY & DIRECT KERNEL LINK EQUIVALENCE TESTS PASSED!\n");
    return 0;
}
