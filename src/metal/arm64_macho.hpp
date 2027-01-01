#pragma once
#include "compiler.hpp"
#include "arm64_writer.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace gpucc {

// Read the little-endian Mach-O emitted by the integrated assembler without
// depending on Darwin SDK headers on the Linux cross-compilation path.
struct MachReader {
    const Bytes& bytes;
    const uint8_t* slice(uint64_t at, uint64_t length) const {
        if (at > bytes.size() || length > bytes.size()-at)
            throw std::runtime_error("truncated ARM64 object");
        return bytes.data()+at;
    }
    uint32_t word(uint64_t at) const {
        uint32_t v;
        memcpy(&v,slice(at,4),4);
        return v;
    }
    uint64_t wide(uint64_t at) const {
        return word(at) | (uint64_t(word(at+4)) << 32);
    }
    std::string_view name(uint64_t at, uint32_t length, bool fixed = false) const {
        auto s = reinterpret_cast<const char*>(slice(at,length));
        auto zero = static_cast<const char*>(memchr(s,0,length));
        if (!zero && !fixed) throw std::runtime_error("unterminated ARM64 name");
        return {s,zero ? size_t(zero-s) : length};
    }
};

// MH_OBJECT for Darwin arm64. The same writer runs on Linux without a
// Darwin SDK. Section and symbol indices are remapped after all inputs
// have contributed their definitions, imports and relocation records.
struct MachImage {
    enum : uint32_t { text, constants, data, bss, thread_vars, thread_data, thread_bss, module_init, undefined = UINT32_MAX };
    enum : uint32_t {
        address = 0x0e000000, branch = 0x2d000000,
        page = 0x3d000000, pageoff = 0x4c000000,
        got = 0x5d000000, gotoff = 0x6c000000, tlvp = 0x8d000000, tlvpoff = 0x9c000000
    };
    struct Fixup { uint32_t offset, kind, symbol; };
    struct Section {
        std::string_view section, segment;
        uint32_t flags, align;
        uint32_t size = 0, number = 0, addr = 0, reloc = 0;
        std::vector<Fixup> fixups{};
    };
    struct Symbol {
        std::string_view name;
        uint32_t section, offset;
        bool local;
        uint16_t descriptor;
        bool raw = false, hidden = false;
        uint32_t size = 0;
    };
    std::vector<Section> sections = {
        {"__text", "__TEXT", 0x80000400, 2},
        {"__const", "__TEXT", 0, 3},
        {"__data", "__DATA", 0, 3},
        {"__bss", "__DATA", 1, 3},
        {"__thread_vars", "__DATA", 0x13, 3},
        {"__thread_data", "__DATA", 0x11, 0},
        {"__thread_bss", "__DATA", 0x12, 0},
        {"__mod_init_func", "__DATA", 0x09, 3}
    };
    std::vector<Symbol> symbols;
    uint32_t content = 0;
    bool linux_abi = false;
    Bytes elf(const std::vector<Bytes>& payloads, const std::string& assembly) const;

    static uint32_t checked(uint64_t n) {
        if (n > UINT32_MAX) throw std::runtime_error("Mach-O object exceeds 32-bit file offsets");
        return uint32_t(n);
    }

    // Darwin uses "segment,section". A single section name inherits the
    // segment of the ordinary code or data it replaces.
    uint32_t custom(std::string_view spec, bool code, uint32_t base) {
        if (spec.empty()) return base;
        if (linux_abi) {
            if (spec.find_first_of(", \t\r\n\\\"") != spec.npos)
                throw std::runtime_error("invalid ELF section name");
            auto segment = sections[base].segment;
            auto flags = code ? 0x80000400u : 0u;
            for (uint32_t i = 0; i < sections.size(); ++i) {
                auto& sec = sections[i];
                if (spec != sec.section) continue;
                if (sec.flags != flags || sec.segment != segment)
                    throw std::runtime_error("conflicting ARM64 ELF section attributes");
                return i;
            }
            sections.push_back({spec,segment,flags,code ? 2u : 0u});
            return uint32_t(sections.size()-1);
        }
        auto comma = spec.find(',');
        auto segment = comma == spec.npos ? sections[base].segment : spec.substr(0,comma);
        auto name = comma == spec.npos ? spec : spec.substr(comma+1);
        auto suffix = name.find(',');
        if (suffix != spec.npos) {
            auto options = name.substr(suffix+1);
            if (options != "regular" && !(code && options == "regular,pure_instructions"))
                throw std::runtime_error("unsupported Mach-O section options");
            name = name.substr(0,suffix);
        }
        auto valid = [](std::string_view s) {
            return !s.empty() && s.size() <= 16 && std::all_of(s.begin(),s.end(),[](unsigned char c) {
                return c > 32 && c < 127 && c != '\\' && c != ',';
            });
        };
        if (!valid(segment) || !valid(name))
            throw std::runtime_error("invalid Mach-O segment or section name");
        uint32_t flags = code ? 0x80000400u : 0u;
        for (uint32_t i = 0; i < sections.size(); ++i) {
            const auto& s = sections[i];
            if (s.segment != segment || s.section != name) continue;
            if (s.flags != flags) throw std::runtime_error("incompatible Mach-O section attributes");
            return i;
        }
        if (sections.size() == 255) throw std::runtime_error("too many Mach-O sections");
        sections.push_back({name,segment,flags,code ? 2u : 3u});
        return uint32_t(sections.size()-1);
    }

    uint32_t allocate(uint32_t section, uint32_t bytes, uint32_t alignment) {
        auto& sec = sections[section];
        if (!alignment || (alignment & (alignment-1)) || alignment > (1u << 20))
            throw std::runtime_error("invalid Mach-O alignment");
        while ((1u << sec.align) < alignment) ++sec.align;
        uint64_t offset = (uint64_t(sec.size) + alignment-1) & ~uint64_t(alignment-1);
        sec.size = checked(offset+bytes);
        return uint32_t(offset);
    }

    uint32_t add(std::string_view name, uint32_t section = undefined, uint32_t offset = 0,
                 bool local = false, uint16_t descriptor = 0, bool hidden = false) {
        if (symbols.size() >= (1u << 24)) throw std::runtime_error("Mach-O symbol index overflow");
        if (local && (descriptor & 0x80)) throw std::runtime_error("weak definition must be public");
        symbols.push_back({name, section, offset, local, descriptor, false, hidden});
        return uint32_t(symbols.size()-1);
    }

    struct Fragment {
        uint32_t section, start, size, data, relocs, count;
        uint64_t address;
    };
    std::vector<Fragment> merge_assembly(const Bytes& object);
    struct Layout {
        std::vector<uint32_t> order;
        uint64_t memory, file;
        uint32_t sym, str, locals, defined, strings, length;
    };
    Layout plan() {
        uint32_t nsects = 0;
        uint64_t memory = 0, file = 0;
        // All zero-fill sections follow file-backed sections.
        std::vector<uint32_t> order;
        for (uint32_t i = 0; i < sections.size(); ++i)
            if (i != bss && i != thread_bss && (i == text || sections[i].size)) order.push_back(i);
        if (sections[bss].size) order.push_back(bss);
        if (sections[thread_bss].size) order.push_back(thread_bss);
        for (auto i : order) {
            auto& s = sections[i];
            s.number = ++nsects;
            uint64_t mask = (1u << s.align)-1;
            memory = (memory + mask) & ~mask;
            s.addr = checked(memory);
            memory += s.size;
            if (i != bss && i != thread_bss) file = memory;
        }
        uint32_t cmds = 72 + 80*nsects + 24 + 24 + 80;
        content = 32 + cmds;
        uint64_t pos = (content + file + 7) & ~uint64_t(7);
        for (auto& s : sections) {
            if (s.fixups.empty()) continue;
            s.reloc = checked(pos);
            pos += s.fixups.size()*8;
        }
        uint32_t sym = checked(pos), str = checked(pos + symbols.size()*16);
        uint32_t locals = 0, defined = 0;
        uint64_t len = 1;
        for (auto& s : symbols) {
            locals += s.local;
            defined += s.section != undefined;
            len += s.name.size()+1+!s.raw;
        }
        uint32_t strings = checked((len+7) & ~uint64_t(7));
        return {std::move(order),memory,file,sym,str,locals,defined,strings,checked(uint64_t(str)+strings)};
    }

    void stage(const Layout&, bool subsections, MachPacket&) const;
    Bytes layout(const Layout& plan, bool subsections) const {
        auto& [order,memory,file,sym,str,locals,defined,strings,length] = plan;
        uint32_t nsects = uint32_t(order.size()), cmds = content-32;
        Bytes out(length);
        size_t cursor = 0;
        auto put = [&](uint32_t v) { memcpy(out.data()+cursor, &v, 4); cursor += 4; };
        auto wide = [&](uint64_t v) { put(uint32_t(v)); put(uint32_t(v >> 32)); };
        auto label = [&](std::string_view s) { memcpy(out.data()+cursor, s.data(), s.size()); cursor += 16; };

        // mach_header_64, LC_SEGMENT_64 and the nonempty section_64 records.
        put(0xfeedfacf); put(0x0100000c); put(0); put(1);
        put(4); put(cmds); put(subsections ? 0x2000 : 0); put(0); // MH_SUBSECTIONS_VIA_SYMBOLS
        put(0x19); put(72+80*nsects); cursor += 16;
        wide(0); wide(memory); wide(content); wide(file);
        put(7); put(7); put(nsects); put(0);
        for (auto i : order) {
            auto& s = sections[i];
            label(s.section); label(s.segment);
            wide(s.addr); wide(s.size);
            put(i == bss || i == thread_bss ? 0 : content+s.addr);
            put(s.align); put(s.reloc); put(s.fixups.size());
            put(s.flags); cursor += 12;
        }
        put(0x32); put(24); put(1); put(11 << 16); put(0); put(0); // macOS 11.0
        put(2); put(24); put(sym); put(symbols.size()); put(str); put(strings);
        put(0xb); put(80); put(0); put(locals); put(locals); put(defined-locals);
        put(defined); put(symbols.size()-defined); cursor += 48;
        if (cursor != content) throw std::runtime_error("invalid Mach-O command layout");

        // LC_DYSYMTAB requires contiguous local, external and undefined groups.
        uint32_t local = 0, ext = locals, undef = defined, offset = 1;
        std::vector<uint32_t> indices;
        indices.reserve(symbols.size());
        for (auto& s : symbols) {
            bool missing = s.section == undefined;
            uint32_t index = missing ? undef++ : s.local ? local++ : ext++;
            indices.push_back(index);
            cursor = sym + 16*index;
            put(offset);
            put(missing ? 1 : (uint32_t(s.descriptor) << 16) | (sections[s.section].number << 8) |
                              (s.local ? 0x0e : s.hidden ? 0x1f : 0x0f));
            wide(missing ? 0 : uint64_t(sections[s.section].addr) + s.offset);
            if (!s.raw) out[str+offset++] = '_';
            memcpy(out.data()+str+offset, s.name.data(), s.name.size());
            offset += s.name.size()+1;
        }
        for (auto& s : sections) {
            cursor = s.reloc;
            // The compiler records sites in ascending byte order.
            uint32_t previous = s.size;
            for (auto it = s.fixups.rbegin(); it != s.fixups.rend(); ++it) {
                if (it->offset >= previous) throw std::runtime_error("invalid Mach-O relocation order");
                previous = it->offset;
                put(it->offset);
                put(it->kind | indices.at(it->symbol));
            }
        }
        return out;
    }
};
} // namespace gpucc
