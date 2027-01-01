#include "arm64_macho.hpp"

namespace gpucc {
uint32_t MachPacket::append(const void* data, size_t length) {
    auto start = MachImage::checked(pool.size());
    pool.resize(MachImage::checked(pool.size()+length));
    if (length) memcpy(pool.data()+start,data,length);
    return start;
}

void MachPacket::copy(uint32_t dest, size_t length, uint32_t source, size_t start) {
    if (uint64_t(dest)+length > job.sym)
        throw std::runtime_error("invalid Mach-O payload range");
    MachImage::checked(start+length);
    // Bound the longest copy assigned to a single SIMD group.
    while (length) {
        uint32_t n = uint32_t(std::min<size_t>(length,16384));
        copies.push_back({source,uint32_t(start),dest,n});
        length -= n;
        dest += n;
        start += n;
    }
}

void MachImage::stage(const Layout& plan, bool subsections, MachPacket& packet) const {
    auto& j = packet.job;
    j.content = content;
    j.memory_lo = uint32_t(plan.memory);
    j.memory_hi = uint32_t(plan.memory >> 32);
    j.file = checked(plan.file);
    j.sym = plan.sym;
    j.str = plan.str;
    j.strings = plan.strings;
    j.locals = plan.locals;
    j.defined = plan.defined;
    j.length = plan.length;
    j.subsections = subsections;

    packet.sections.reserve(plan.order.size());
    packet.fixups.reserve((j.sym-content-j.file)/8);
    for (auto i : plan.order) {
        auto& s = sections[i];
        MachSection d{};
        memcpy(d.section,s.section.data(),s.section.size());
        memcpy(d.segment,s.segment.data(),s.segment.size());
        d.addr = s.addr;
        d.size = s.size;
        d.align = s.align;
        d.flags = s.flags;
        d.reloc = s.reloc;
        d.count = checked(s.fixups.size());
        packet.sections.push_back(d);

        uint32_t prev = s.size;
        for (auto it = s.fixups.rbegin(); it != s.fixups.rend(); ++it) {
            if (it->offset >= prev || it->symbol >= symbols.size())
                throw std::runtime_error("invalid Mach-O relocation");
            prev = it->offset;
            packet.fixups.push_back({d.reloc,it->offset,it->kind,it->symbol});
            d.reloc += 8;
        }
    }
    packet.symbols.reserve(symbols.size());
    packet.pool.reserve(j.strings);
    uint32_t local = 0, ext = j.locals, undef = j.defined, offset = 1;
    for (auto& s : symbols) {
        uint32_t name = packet.append(s.name.data(),s.name.size());
        uint32_t index = s.section == undefined ? undef++ : s.local ? local++ : ext++;
        uint32_t number = s.section == undefined ? 0 : sections.at(s.section).number;
        if (!number && s.section != undefined) throw std::runtime_error("missing Mach-O section");
        packet.symbols.push_back({name,checked(s.name.size()),offset,index,number,
                                  s.offset,s.descriptor,s.local,s.raw,s.hidden});
        offset += s.name.size()+1+!s.raw;
    }
}
} // namespace gpucc
