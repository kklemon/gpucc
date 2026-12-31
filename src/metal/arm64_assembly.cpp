#include "arm64_macho.hpp"
#include <unordered_map>

namespace gpucc {
namespace {
// Read the little-endian Mach-O emitted by the integrated assembler without
// depending on Darwin SDK headers on the Linux cross-compilation path.
struct ObjectReader {
    const Bytes& bytes;
    const uint8_t* slice(uint64_t at, uint64_t length) const {
        if (at > bytes.size() || length > bytes.size()-at)
            throw std::runtime_error("truncated ARM64 assembly object");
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
        if (!zero && !fixed) throw std::runtime_error("unterminated ARM64 assembly name");
        return {s,zero ? size_t(zero-s) : length};
    }
};
} // namespace

// Allocate assembly fragments after C code and storage in each section.
// The combined image retains a single symbol namespace and relocation table.
Bytes MachImage::merge_assembly(const Bytes& blob) {
    using std::runtime_error;
    ObjectReader obj{blob};
    if (obj.word(0) != 0xfeedfacf || obj.word(4) != 0x0100000c || obj.word(12) != 1)
        throw runtime_error("expected an ARM64 Mach-O assembler object");
    struct Fragment {
        uint32_t section, start, size, data, relocs, count;
        uint64_t address;
    };
    std::vector<Fragment> fragments;
    uint32_t sym = 0, count = 0, str = 0, strings = 0;
    uint64_t cmd = 32, commands = cmd+obj.word(20);
    obj.slice(cmd,commands-cmd);
    for (uint32_t n = 0; n < obj.word(16); ++n) {
        uint32_t kind = obj.word(cmd), length = obj.word(cmd+4);
        if (length < 8 || cmd+length > commands) throw runtime_error("invalid Mach-O command");
        if (kind == 2) { // LC_SYMTAB
            if (length != 24 || sym) throw runtime_error("invalid ARM64 assembly symbol table");
            sym = obj.word(cmd+8);
            count = obj.word(cmd+12);
            str = obj.word(cmd+16);
            strings = obj.word(cmd+20);
            obj.slice(sym,16ull*count);
            obj.slice(str,strings);
        } else if (kind == 0x19) { // LC_SEGMENT_64
            if (length < 72 || length != 72+80ull*obj.word(cmd+64))
                throw runtime_error("invalid ARM64 assembly segment");
            for (auto h = cmd+72; h < cmd+length; h += 80) {
                auto name = obj.name(h,16,true), segment = obj.name(h+16,16,true);
                auto size = checked(obj.wide(h+40)), align = obj.word(h+52), flags = obj.word(h+64);
                bool zero = (flags & 255) == 1;
                if (align > 20 || name.empty() || segment.empty() ||
                    (zero ? (name != "__bss" || segment != "__DATA") : (flags & 255) != 0))
                    throw runtime_error("unsupported ARM64 assembly section " + std::string(name));
                uint32_t index = 0;
                while (index < sections.size() && (sections[index].segment != segment ||
                        sections[index].section != name)) ++index;
                if (index == sections.size()) {
                    if (index == 255) throw runtime_error("too many ARM64 assembly sections");
                    sections.push_back({name,segment,flags,align});
                } else if (zero != (index == bss) ||
                           (size && ((flags ^ sections[index].flags) & 0x80000000u))) {
                    throw runtime_error("incompatible ARM64 assembly section attributes");
                }
                auto start = allocate(index,size,1u << align);
                auto offset = obj.word(h+48), relocs = obj.word(h+56), number = obj.word(h+60);
                if (!zero) obj.slice(offset,size);
                obj.slice(relocs,8ull*number);
                fragments.push_back({index,start,size,offset,relocs,number,obj.wide(h+32)});
            }
        }
        cmd += length;
    }
    if (cmd != commands) throw runtime_error("invalid ARM64 assembly command size");

    std::unordered_map<std::string_view,uint32_t> c_names;
    for (uint32_t i = 0; i < symbols.size(); ++i) c_names.emplace(symbols[i].name,i);
    std::vector<uint32_t> handles(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t at = sym + 16ull*i;
        uint32_t offset = obj.word(at), info = obj.word(at+4);
        uint64_t value = obj.wide(at+8);
        if (offset >= strings) throw runtime_error("invalid ARM64 assembly symbol name");
        auto name = obj.name(uint64_t(str)+offset,strings-offset);
        auto type = info & 255, section = (info >> 8) & 255;
        bool defined = type == 0x0e || type == 0x0f;
        if (name.empty() || (!defined && (type != 1 || section || value)) ||
            (defined && (!section || section > fragments.size())))
            throw runtime_error("unsupported ARM64 assembly symbol " + std::string(name));
        auto existing = name.front() == '_' ? c_names.find(name.substr(1)) : c_names.end();
        uint32_t id;
        if (existing == c_names.end()) {
            id = add(name);
            symbols[id].raw = true;
        } else id = existing->second;
        handles[i] = id;
        if (!defined) continue;
        auto& dst = symbols[id];
        const auto& f = fragments[section-1];
        if (dst.section != undefined) throw runtime_error("duplicate definition of " + std::string(name));
        if (value < f.address || value-f.address > f.size)
            throw runtime_error("invalid ARM64 assembly symbol address");
        dst.section = f.section;
        dst.offset = f.start + uint32_t(value-f.address);
        dst.local = !(type & 1);
        dst.descriptor = uint16_t(info >> 16);
    }

    for (auto& f : fragments) {
        auto& fixups = sections[f.section].fixups;
        for (uint32_t i = f.count; i; --i) {
            auto at = f.relocs+8ull*(i-1);
            uint32_t offset = obj.word(at), info = obj.word(at+4);
            uint32_t kind = info & 0xff000000, target = info & 0xffffff;
            if ((kind != branch && kind != page && kind != pageoff && kind != address &&
                 kind != got && kind != gotoff) || target >= count ||
                uint64_t(offset)+(kind == address ? 8 : 4) > f.size)
                throw runtime_error("unsupported ARM64 assembly relocation");
            fixups.push_back({f.start+offset,kind,handles[target]});
        }
    }
    // A file-scope assembler block can use local relative branches across
    // labels. Preserve that adjacency when the linker performs dead stripping.
    Bytes result = layout(false);
    for (auto& f : fragments) {
        if (f.section != bss && f.size)
            memcpy(result.data()+content+sections[f.section].addr+f.start,blob.data()+f.data,f.size);
    }
    return result;
}
} // namespace gpucc
