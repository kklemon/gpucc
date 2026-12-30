#pragma once

#include <stdexcept>
#include "assembly.hpp"
#include "../gpu_elf.cuh"
#include <unordered_map>

namespace gpucc {

struct CodeSection {
    Bytes bytes;
    std::vector<RelocRec> relocs;
};

struct Sections {
    CodeSection text;
    std::vector<CodeSection> custom;

    void append(TuEnv& env, uint32_t sid, const uint8_t* code, uint32_t size,
                const RelocRec* relocs, uint32_t n, uint32_t base = 0) {
        auto& sym = env.syms[sid];
        bool special = sym.section >= SEC_FIRST_CUSTOM;
        uint32_t idx = sym.section - SEC_FIRST_CUSTOM;
        auto& dest = special ? custom.at(idx) : text;
        size_t align = special ? std::max(16u, env.custom_secs[idx].align) : 16;
        dest.bytes.resize((dest.bytes.size() + align-1) & ~(align-1), 0x90);
        sym.val = dest.bytes.size();
        for (uint32_t j = 0; j < n; ++j) {
            auto r = relocs[j];
            r.offset = r.offset - base + sym.val;
            dest.relocs.push_back(r);
        }
        dest.bytes.insert(dest.bytes.end(), code, code + size);
    }
};

// Match k_elf_layout_tus. Custom initializers are staged in the data pool.
// Pack them into their final sections and rebase the source of each relocation.
inline void layout_data(TuEnv& e, Sections& output, const std::vector<Alias>& aliases) {
    for (uint32_t i = 0; i < e.num_cdata_items; ++i) {
        auto& item = e.cdata_items[i];
        auto& bytes = output.custom.at(item.sec_idx).bytes;
        auto& sec = e.custom_secs[item.sec_idx];
        size_t align = std::max(1u, item.align);
        item.sec_off = (bytes.size() + align-1) & ~(align-1);
        if (item.sym_id < e.num_syms) e.syms[item.sym_id].val = item.sec_off;
        bytes.resize(item.sec_off + item.size);
        if (item.data_off != UINT32_MAX && item.size) {
            if (uint64_t(item.data_off) + item.size > e.data_size)
                throw std::runtime_error("invalid custom data offset");
            memcpy(bytes.data() + item.sec_off, e.data + item.data_off, item.size);
        }
        sec.align = std::max(sec.align, item.align);
    }
    if (e.num_custom_secs) {
        uint32_t keep = 0;
        for (uint32_t r = 0; r < e.num_data_relocs; ++r) {
            auto rr = e.data_relocs[r];
            if (rr.src_sec < SEC_FIRST_CUSTOM) {
                e.data_relocs[keep++] = rr;
                continue;
            }
            auto idx = rr.src_sec - SEC_FIRST_CUSTOM;
            uint32_t i = 0;
            for (; i < e.num_cdata_items; ++i) {
                auto& item = e.cdata_items[i];
                if (item.sec_idx == idx && item.data_off != UINT32_MAX &&
                    rr.offset >= item.data_off && rr.offset - item.data_off < item.size) {
                    rr.offset += item.sec_off - item.data_off;
                    output.custom.at(idx).relocs.push_back(rr);
                    break;
                }
            }
            if (i == e.num_cdata_items) throw std::runtime_error("missing custom relocation source");
        }
        e.num_data_relocs = keep;
    }

    for (auto pair : aliases) {
        auto& a = e.syms[pair.symbol];
        if (!a.is_alias) continue; // already defined by the assembler
        const auto& target = e.syms[pair.target];
        if (!target.is_defined) throw std::runtime_error("undefined alias target");
        a.val = target.val;
        a.section = target.section;
        a.is_defined = 1;
    }
}

// Collapse alias chains before splitting assembly from GPU functions. Both
// writers need the final target, even if the alias is declared first.
inline std::vector<Alias> resolve_aliases(TuEnv& e, const char* source) {
    std::vector<Alias> aliases;
    std::unordered_map<std::string_view, const SymRec*> names;
    for (uint32_t i = 0; i < e.num_syms; ++i) {
        auto& a = e.syms[i];
        if (!a.is_alias) continue;
        if (names.empty()) {
            for (uint32_t k = 0; k < e.num_syms; ++k) {
                auto& s = e.syms[k];
                if (s.kind == SYM_FUNC || s.kind == SYM_VAR)
                    names[symbol_name(e, source, s)] = &s;
            }
        }
        auto* target = static_cast<const SymRec*>(&a);
        for (uint32_t depth = 0; target->is_alias; ++depth) {
            if (depth >= names.size()) throw std::runtime_error("cyclic symbol alias");
            auto pos = names.find({tu_str_ptr(e, source, target->alias_off), target->alias_len});
            if (pos == names.end()) throw std::runtime_error("unknown alias target");
            target = pos->second;
        }
        aliases.push_back({i, uint32_t(target - e.syms)});
    }
    return aliases;
}

// Linkage and symbol order are known before Metal produces relocations.
// Keep the original indices until code offsets and alias values are final.
struct ElfPlan {
    static constexpr uint32_t needs_reference = 1u << 31;
    std::vector<uint32_t> map;
    std::vector<uint32_t> indices[2];
    size_t definitions, name_bytes;

    void prepare(const std::vector<SymRec>& syms) {
        map.assign(syms.size(), 0);
        for (auto& list : indices) list.clear();
        definitions = name_bytes = 0;
        for (uint32_t i = 0; i < syms.size(); ++i) {
            const auto& s = syms[i];
            if ((s.kind != SYM_VAR && s.kind != SYM_FUNC) || s.linkage == LINK_LOCAL) continue;
            // Aliases can become defined during final section layout.
            bool required = s.is_defined || s.is_weak || s.is_alias;
            if (required) {
                ++definitions;
                name_bytes += (s.asm_name_len ? s.asm_name_len : s.name_len) + 1;
            }
            indices[s.linkage == LINK_STATIC].push_back(required ? i : i | needs_reference);
        }
    }
};

inline Bytes elf(TuEnv& env, const char* source, Sections& output,
                 const std::vector<Alias>& aliases, const uint32_t* sizes = nullptr,
                 ElfPlan* plan = nullptr) {
    layout_data(env, output, aliases);
    const auto& text = output.text.bytes;
    const auto& relocations = output.text.relocs;
    const unsigned SYMTAB = SEC_FIRST_CUSTOM + env.num_custom_secs, STRTAB = SYMTAB+1,
                   REL_TEXT = STRTAB+1, REL_DATA = REL_TEXT+1, STACK = REL_DATA+1, SHSTRTAB = STACK+1;
    using Sym = Elf64_Sym_Dev;
    using Rela = Elf64_Rela_Dev;
    using Header = Elf64_Ehdr_Dev;
    using Section = Elf64_Shdr_Dev;

    std::vector<Sym> symbols(1);
    if (plan) symbols.reserve(SYMTAB + plan->definitions);
    for (uint16_t i = 1; i < SYMTAB; ++i)
        symbols.push_back({0, 3, 0, i, 0, 0});  // STT_SECTION
    std::vector<uint32_t> host_map(plan ? 0 : env.num_syms);
    auto& map = plan ? plan->map : host_map;
    // Header-heavy TUs can have thousands of unused extern declarations.
    // Emit undefined names for actual references. The assembly object
    // contributes any additional references during the merge.
    auto mark = [&](const RelocRec* records, size_t n) {
        for (size_t i = 0; i < n; ++i)
            if (records[i].target_kind == REL_SYM) map.at(records[i].target_id) = UINT32_MAX;
    };
    mark(relocations.data(), relocations.size());
    mark(env.data_relocs, env.num_data_relocs);
    for (auto& sec : output.custom) mark(sec.relocs.data(), sec.relocs.size());
    std::string strings(1, '\0');
    if (plan) strings.reserve(1 + plan->name_bytes);
    uint32_t first_global = 0;
    for (int local : {1, 0}) {
        if (!local) first_global = symbols.size();
        auto emit = [&](uint32_t i) {
            const SymRec& s = env.syms[i];
            if (!s.is_defined && !s.is_weak && !map[i]) return;
            if (s.section >= SYMTAB) throw std::runtime_error("invalid symbol section");
            uint32_t name = strings.size();
            uint32_t off = s.asm_name_len ? s.asm_name_off : s.name_off;
            strings.append(tu_str_ptr(env, source, off), s.asm_name_len ? s.asm_name_len : s.name_len);
            strings.push_back(0);
            uint8_t binding = local ? 0 : (s.is_weak ? 2 : 1);
            uint8_t type = !s.is_defined ? 0 : (s.kind == SYM_FUNC ? 2 : 1);
            uint16_t section = s.is_defined ? s.section : 0;
            uint64_t size = 0;
            if (type == 1 && s.type_id < env.num_types)
                size = sizes ? sizes[s.type_id] : env.types[s.type_id].size;
            map[i] = symbols.size();
            symbols.push_back({name, uint8_t((binding << 4) | type), 0, section,
                               section ? uint64_t(s.val) : 0, size});
        };
        if (plan) {
            for (auto entry : plan->indices[local]) {
                uint32_t i = entry & ~ElfPlan::needs_reference;
                if (!(entry & ElfPlan::needs_reference) || map[i]) emit(i);
            }
        } else {
            for (uint32_t i = 0; i < env.num_syms; ++i) {
                const auto& s = env.syms[i];
                if ((s.kind == SYM_VAR || s.kind == SYM_FUNC) && s.linkage != LINK_LOCAL &&
                    (s.linkage == LINK_STATIC) == local) emit(i);
            }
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
                if (!symbol || symbol == UINT32_MAX) {
                    auto name = symbol_name(env, source, env.syms[r.target_id]);
                    throw std::runtime_error("unresolved relocation to " + std::string(name));
                }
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
    out.reserve(sizeof(Header) + text.size() + env.rodata_size + env.data_size +
                symbols.size()*sizeof(Sym) + strings.size() + (rt.size()+rd.size())*sizeof(Rela) + 1024);
    std::vector<Section> sections(SHSTRTAB+1);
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
    for (size_t i = 0; i < output.custom.size(); ++i) {
        auto& sec = env.custom_secs[i];
        auto& data = output.custom[i];
        std::string name(tu_str_ptr(env, source, sec.name_off), sec.name_len);
        unsigned flags = 2 | (sec.is_exec ? 4 : 0) | (sec.is_write ? 1 : 0);
        unsigned align = std::max(sec.is_exec ? 16u : 1u, sec.align);
        add(SEC_FIRST_CUSTOM + i, name.c_str(), sec.is_nobits ? 8 : 1, flags, align,
            sec.is_nobits ? nullptr : data.bytes.data(), data.bytes.size());
        if (!data.relocs.empty()) {
            auto records = rebase(data.relocs.data(), data.relocs.size());
            sections.emplace_back();
            add(sections.size()-1, (".rela" + name).c_str(), 4, 64, 8, records.data(),
                records.size()*sizeof(Rela), SYMTAB, SEC_FIRST_CUSTOM + i, sizeof(Rela));
        }
    }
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
             sizeof(Header), 0, 0, sizeof(Section), uint16_t(sections.size()), uint16_t(SHSTRTAB)};
    memcpy(out.data(), &h, sizeof(h));
    out.resize(h.e_shoff + sections.size()*sizeof(Section));
    memcpy(out.data() + h.e_shoff, sections.data(), sections.size()*sizeof(Section));
    return out;
}
} // namespace gpucc
