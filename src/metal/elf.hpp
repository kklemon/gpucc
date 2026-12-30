#pragma once

#include <stdexcept>
#include "host.hpp"

namespace gpucc {

// Host counterpart of k_elf_emit_tus for the four standard sections.
inline Bytes elf(const TuEnv& env, const char* source, const Bytes& text,
                 const std::vector<RelocRec>& relocations) {
    enum { SYMTAB = 5, STRTAB, REL_TEXT, REL_DATA, STACK, SHSTRTAB, COUNT };
    using Sym = Elf64_Sym_Dev;
    using Rela = Elf64_Rela_Dev;
    using Header = Elf64_Ehdr_Dev;
    using Section = Elf64_Shdr_Dev;

    std::vector<Sym> symbols(1);
    for (uint16_t i = 1; i <= ELF_SEC_BSS; ++i)
        symbols.push_back({0, 3, 0, i, 0, 0});  // STT_SECTION
    std::vector<uint32_t> map(env.num_syms);
    std::string strings(1, '\0');
    uint32_t first_global = 0;
    for (int local : {1, 0}) {
        if (!local) first_global = symbols.size();
        for (uint32_t i = 0; i < env.num_syms; ++i) {
            const SymRec& s = env.syms[i];
            if ((s.kind != SYM_VAR && s.kind != SYM_FUNC) || s.linkage == LINK_LOCAL ||
                (s.linkage == LINK_STATIC) != local) continue;
            if (s.is_alias || s.section >= SEC_FIRST_CUSTOM)
                throw std::runtime_error("unsupported ELF alias or custom section");
            uint32_t name = strings.size();
            uint32_t off = s.asm_name_len ? s.asm_name_off : s.name_off;
            strings.append(tu_str_ptr(env, source, off), s.asm_name_len ? s.asm_name_len : s.name_len);
            strings.push_back(0);
            uint8_t binding = local ? 0 : (s.is_weak ? 2 : 1);
            uint8_t type = !s.is_defined ? 0 : (s.kind == SYM_FUNC ? 2 : 1);
            uint16_t section = s.is_defined ? s.section : 0;
            uint64_t size = type == 1 && s.type_id < env.num_types ? env.types[s.type_id].size : 0;
            map[i] = symbols.size();
            symbols.push_back({name, uint8_t((binding << 4) | type), 0, section,
                               section ? uint64_t(s.val) : 0, size});
        }
    }

    auto rebase = [&](const RelocRec* records, size_t n) {
        std::vector<Rela> out;
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& r = records[i];
            uint32_t symbol = 0;
            int64_t addend = r.addend;
            if (r.target_kind == REL_SYM) {
                symbol = map.at(r.target_id);
                if (!symbol) throw std::runtime_error("unresolved relocation");
            } else {
                symbol = r.target_kind + 1;
                addend += r.target_id;
            }
            out.push_back({r.offset, (uint64_t(symbol) << 32) | r.type, addend});
        }
        return out;
    };
    auto rt = rebase(relocations.data(), relocations.size());
    auto rd = rebase(env.data_relocs, env.num_data_relocs);

    Bytes out(sizeof(Header));
    Section sections[COUNT]{};
    std::string names(1, '\0');
    auto add = [&](int i, const char* name, unsigned type, unsigned flags, size_t align,
                   const void* ptr, size_t n, unsigned link = 0, unsigned info = 0, unsigned ent = 0) {
        out.resize((out.size() + align - 1) & ~(align - 1));
        sections[i] = {uint32_t(names.size()), type, flags, 0, out.size(), n, link, info, align, ent};
        if (ptr && n) {
            const auto* bytes = static_cast<const uint8_t*>(ptr);
            out.insert(out.end(), bytes, bytes + n);
        }
        names.append(name).push_back(0);
    };
    add(ELF_SEC_TEXT, ".text", 1, 6, 16, text.data(), text.size());
    add(ELF_SEC_RODATA, ".rodata", 1, 2, 64, env.rodata, env.rodata_size);
    add(ELF_SEC_DATA, ".data", 1, 3, 64, env.data, env.data_size);
    add(ELF_SEC_BSS, ".bss", 8, 3, 64, nullptr, env.bss_size);
    add(SYMTAB, ".symtab", 2, 0, 8, symbols.data(), symbols.size()*sizeof(Sym), STRTAB, first_global, sizeof(Sym));
    add(STRTAB, ".strtab", 3, 0, 1, strings.data(), strings.size());
    add(REL_TEXT, ".rela.text", 4, 64, 8, rt.data(), rt.size()*sizeof(Rela), SYMTAB, ELF_SEC_TEXT, sizeof(Rela));
    add(REL_DATA, ".rela.data", 4, 64, 8, rd.data(), rd.size()*sizeof(Rela), SYMTAB, ELF_SEC_DATA, sizeof(Rela));
    add(STACK, ".note.GNU-stack", 1, 0, 1, nullptr, 0);
    add(SHSTRTAB, ".shstrtab", 3, 0, 1, nullptr, 0);
    sections[SHSTRTAB].sh_size = names.size();
    out.insert(out.end(), names.begin(), names.end());
    out.resize((out.size() + 7) & ~size_t(7));
    Header h{{0x7f, 'E', 'L', 'F', 2, 1, 1}, 1, 62, 1, 0, 0, out.size(), 0,
             sizeof(Header), 0, 0, sizeof(Section), COUNT, SHSTRTAB};
    memcpy(out.data(), &h, sizeof(h));
    out.resize(h.e_shoff + sizeof(sections));
    memcpy(out.data() + h.e_shoff, sections, sizeof(sections));
    return out;
}
} // namespace gpucc
