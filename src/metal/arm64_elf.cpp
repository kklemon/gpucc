// ET_REL for the static, little-endian AArch64 Linux kernel ABI. Consume
// the same unplaced sections and symbolic fixups as the Darwin writer.
// No Mach-O container, target SDK, external assembler or ELF headers needed.
#include "arm64_macho.hpp"
#include <sstream>

namespace gpucc {
namespace {
using std::runtime_error;
struct Header {
    unsigned char ident[16] = {127,'E','L','F',2,1,1};
    uint16_t type = 1, machine = 183;
    uint32_t version = 1;
    uint64_t entry = 0, phoff = 0, shoff = 0;
    uint32_t flags = 0;
    uint16_t ehsize = 64, phentsize = 0, phnum = 0, shentsize = 64, shnum = 0, shstr = 0;
};
struct Shdr {
    uint32_t name, type;
    uint64_t flags, addr, offset, size;
    uint32_t link, info;
    uint64_t align, entsize;
};
struct Sym {
    uint32_t name;
    uint8_t info, other;
    uint16_t section;
    uint64_t value, size;
};
struct Rela { uint64_t offset, info; int64_t addend; };
static_assert(sizeof(Header)==64 && sizeof(Shdr)==64 && sizeof(Sym)==24 && sizeof(Rela)==24);

template<typename T> void append(Bytes& b, const T& item) {
    auto first = reinterpret_cast<const uint8_t*>(&item);
    b.insert(b.end(),first,first+sizeof(T));
}
uint32_t put(Bytes& b, std::string_view name) {
    auto offset = MachImage::checked(b.size());
    b.insert(b.end(),name.begin(),name.end());
    b.push_back(0);
    return offset;
}
struct Output {
    Bytes out = Bytes(sizeof(Header)), names{0};
    std::vector<Shdr> sh = {{}};
    void pad(uint64_t n) {
        out.resize(MachImage::checked((out.size()+n-1)&~(n-1)));
    }
    uint16_t add(std::string_view name, uint32_t type, uint64_t flags, uint64_t align,
                 const Bytes& bytes, uint64_t entsize = 0, uint32_t info = 0, uint32_t link = 0) {
        if (sh.size() >= 0xff00) throw runtime_error("too many AArch64 ELF sections");
        pad(align);
        sh.push_back({put(names,name),type,flags,0,out.size(),bytes.size(),link,info,align,entsize});
        out.insert(out.end(),bytes.begin(),bytes.end());
        return uint16_t(sh.size()-1);
    }
    Bytes finish() {
        Header hdr;
        hdr.shstr = add(".shstrtab",3,0,1,names);
        pad(8);
        hdr.shoff = out.size();
        hdr.shnum = uint16_t(sh.size());
        for (auto& s : sh) append(out,s);
        memcpy(out.data(),&hdr,sizeof(hdr));
        return std::move(out);
    }
};
}

Bytes MachImage::elf(const std::vector<Bytes>& payloads, const std::string& assembly) const {
    Output file;
    Bytes strings{0}, table(sizeof(Sym));
    std::vector<uint16_t> indices(sections.size());
    std::vector<uint32_t> ids(symbols.size());
    auto symbol = [&](std::string_view name, uint8_t info, uint16_t section,
                      uint64_t value, uint64_t size = 0, bool hidden = false) {
        auto id = checked(table.size()/sizeof(Sym));
        append(table,Sym{put(strings,name),info,uint8_t(hidden ? 2 : 0),section,value,size});
        return id;
    };
    for (unsigned i = 0; i < sections.size(); ++i) {
        const auto& sec = sections[i];
        if (i > bss && i <= module_init) {
            if (sec.size) throw runtime_error("Darwin-only section in ELF output");
            continue;
        }
        bool code = sec.flags & 0x80000000u;
        unsigned flags = code ? 6 : sec.segment == "__TEXT" ? 2 : 3;
        indices[i] = file.add(sec.section,i==bss ? 8 : 1,flags,1u<<sec.align,payloads.at(i));
        file.sh.back().size = sec.size;
        if (sec.size) symbol(code ? "$x" : "$d",0,indices[i],0);
    }

    // Kbuild's EXPORT_SYMBOL markers are data, not instructions. Accept
    // exactly this grammar and retain both the license and namespace.
    Bytes exports, export_rela;
    std::vector<uint32_t> exported;
    std::istringstream input(assembly);
    std::string line;
    while (std::getline(input,line)) {
        if (line.empty()) continue;
        std::string_view rest(line);
        auto take = [&](std::string_view prefix) {
            if (rest.substr(0,prefix.size()) != prefix)
                throw runtime_error("unsupported kernel file assembly");
            rest.remove_prefix(prefix.size());
        };
        auto field = [&](char end) {
            auto len = rest.find(end);
            if (len == rest.npos || rest.substr(0,len).find('\\') != rest.npos)
                throw runtime_error("invalid kernel export");
            auto value = rest.substr(0,len);
            rest.remove_prefix(len);
            return value;
        };
        take(".section \".export_symbol\",\"a\" ; ");
        auto label = rest.substr(0,rest.find(':'));
        take("__export_symbol_");
        auto name = field(':');
        auto it = std::find_if(symbols.begin(),symbols.end(),[&](auto& s){ return s.name == name; });
        if (it == symbols.end() || it->section == undefined || it->local)
            throw runtime_error("undefined kernel export");
        exported.push_back(uint32_t(it-symbols.begin()));
        symbol(label,0,uint16_t(file.sh.size()),exports.size());
        take(": ; .asciz \"");
        put(exports,field('"'));
        take("\" ; .asciz \"");
        put(exports,field('"'));
        take("\" ; .balign 8 ; .quad ");
        take(name);
        take(" ; .previous");
        if (!rest.empty()) throw runtime_error("trailing kernel export assembly");
        exports.resize((exports.size()+7)&~size_t(7));
        append(export_rela,Rela{exports.size(),257,0});
        exports.resize(exports.size()+8);
    }
    if (!exports.empty()) file.add(".export_symbol",1,2,8,exports);
    std::vector<unsigned> relocations;
    uint32_t first_global = 0;
    for (bool local : {true,false}) {
        if (!local) first_global = checked(table.size()/sizeof(Sym));
        for (unsigned i = 0; i < symbols.size(); ++i) {
            const auto& s = symbols[i];
            if (s.local != local) continue;
            auto ndx = s.section == undefined ? 0 : indices.at(s.section);
            unsigned type = !ndx ? 0 : file.sh[ndx].flags & 4 ? 2 : 1;
            unsigned binding = local ? 0 : s.descriptor & 0x80 ? 2 : 1;
            ids[i] = symbol(s.name,uint8_t((binding<<4)|type),ndx,s.offset,s.size,s.hidden);
        }
    }
    auto relas = [&](std::string_view name, uint16_t target, const Bytes& bytes) {
        relocations.push_back(file.add(".rela"+std::string(name),4,64,8,bytes,sizeof(Rela),target));
    };
    if (!exports.empty()) {
        for (size_t i = 0; i < exported.size(); ++i)
            memcpy(export_rela.data()+i*sizeof(Rela)+12,&ids[exported[i]],4);
        relas(".export_symbol",uint16_t(file.sh.size()-1),export_rela);
    }
    for (unsigned i = 0; i < sections.size(); ++i) {
        const auto& sec = sections[i];
        if (sec.fixups.empty()) continue;
        Bytes entries;
        for (auto fix : sec.fixups) {
            if (uint64_t(fix.offset)+(fix.kind==address ? 8 : 4) > payloads[i].size())
                throw runtime_error("AArch64 relocation outside section");
            auto slot = file.out.data()+file.sh[indices[i]].offset+fix.offset;
            uint32_t word, type;
            memcpy(&word,slot,4);
            int64_t addend = 0;
            switch (fix.kind) {
            case address:
                type = 257; // ABS64, with explicit addend
                memcpy(&addend,slot,8);
                memset(slot,0,8);
                break;
            case branch:
                if (word != 0x94000000 && word != 0x14000000)
                    throw runtime_error("unexpected AArch64 branch instruction");
                type = word == 0x94000000 ? 283 : 282;
                break;
            case got: case page: type = 275; break; // ADR_PREL_PG_HI21
            case gotoff:
                // The static kernel materializes imported addresses directly.
                word = 0x91000000u | (word&1023);
                memcpy(slot,&word,4);
                [[fallthrough]];
            case pageoff: type = 277; break; // ADD_ABS_LO12_NC
            default: throw runtime_error("unsupported AArch64 ELF relocation");
            }
            append(entries,Rela{fix.offset,(uint64_t(ids.at(fix.symbol))<<32)|type,addend});
        }
        relas(sec.section,indices[i],entries);
    }
    file.add(".note.GNU-stack",1,0,1,{});
    auto strtab = file.add(".strtab",3,0,1,strings);
    auto symtab = file.add(".symtab",2,0,8,table,sizeof(Sym),first_global,strtab);
    for (auto i : relocations) file.sh[i].link = symtab;
    return file.finish();
}
} // namespace gpucc
