#pragma once
#ifndef GPUCC_METAL_SHADER
#include "compiler.hpp"
namespace gpucc {
#endif

// Host and Metal share only fixed-width descriptors. Offsets are in bytes.
// The host resolves section ownership, imports and addresses. The kernel
// emits the load commands, nlists, strings, relocations and section data.
struct MachJob {
    uint32_t base, output, length, lanes;
    uint32_t sections, symbols, fixups, copies, pool;
    uint32_t nsects, nsyms, nfixups, ncopies;
    uint32_t content, memory_lo, memory_hi, file, sym, str, strings, locals, defined, subsections;
};
struct MachTile { uint32_t job, first; };
struct MachSection {
    uint32_t section[4], segment[4];
    uint32_t addr, size, align, flags, reloc, count;
};
struct MachSymbol {
    uint32_t name, length, string_offset, index;
    uint32_t section, offset, descriptor, local, raw, hidden;
};
struct MachFixup {
    uint32_t dest, offset, kind, symbol;
};
struct MachCopy {
    enum : uint32_t { literal, leaf, flow };
    uint32_t source, start, dest, length;
};

#ifndef GPUCC_METAL_SHADER
struct MachPacket {
    MachJob job{};
    std::vector<MachSection> sections;
    std::vector<MachSymbol> symbols;
    std::vector<MachFixup> fixups;
    std::vector<MachCopy> copies;
    Bytes pool;
    uint32_t append(const void* data, size_t length);
    void copy(uint32_t dest, size_t length, uint32_t source, size_t start);
    void literal(uint32_t dest, const void* data, size_t length) {
        copy(dest,length,MachCopy::literal,append(data,length));
    }
};
} // namespace gpucc
#endif
