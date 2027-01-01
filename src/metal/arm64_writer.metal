#include "arm64_writer.hpp"

// A preceding blit clears all padding, reserved fields and terminators.
// Each tile owns disjoint records, and 32 lanes cooperate on each payload.
kernel void arm_macho(device const MachJob* jobs [[buffer(0)]],
                      device const MachTile* tiles [[buffer(1)]],
                      device const uchar* input [[buffer(2)]],
                      device const uchar* leaves [[buffer(3)]],
                      device const uchar* words [[buffer(4)]],
                      device uchar* output [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    auto t = tiles[group];
    device const auto& j = jobs[t.job];
    uint id = t.first+lane;
    auto in = input+j.base;
    auto out = output+j.output;
    auto hdr = (device uint*)out;
    auto secs = (device const MachSection*)(in+j.sections);
    auto syms = (device const MachSymbol*)(in+j.symbols);
    auto pool = in+j.pool;
    if (!id) {
        // mach_header_64, LC_SEGMENT_64
        hdr[0] = 0xfeedfacf;
        hdr[1] = 0x0100000c;
        hdr[3] = 1;
        hdr[4] = 4;
        hdr[5] = j.content-32;
        hdr[6] = j.subsections ? 0x2000 : 0;
        hdr[8] = 0x19;
        hdr[9] = 72+80*j.nsects;
        hdr[16] = j.memory_lo;
        hdr[17] = j.memory_hi;
        hdr[18] = j.content;
        hdr[20] = j.file;
        hdr[22] = 7;
        hdr[23] = 7;
        hdr[24] = j.nsects;
        // LC_BUILD_VERSION, LC_SYMTAB, LC_DYSYMTAB
        auto cmd = hdr+26+20*j.nsects;
        cmd[0] = 0x32;
        cmd[1] = 24;
        cmd[2] = 1;
        cmd[3] = 11 << 16;
        cmd[6] = 2;
        cmd[7] = 24;
        cmd[8] = j.sym;
        cmd[9] = j.nsyms;
        cmd[10] = j.str;
        cmd[11] = j.strings;
        cmd[12] = 0xb;
        cmd[13] = 80;
        cmd[15] = j.locals;
        cmd[16] = j.locals;
        cmd[17] = j.defined-j.locals;
        cmd[18] = j.defined;
        cmd[19] = j.nsyms-j.defined;
    }
    for (uint i = id; i < j.nsects; i += j.lanes) {
        device const auto& s = secs[i];
        auto rec = hdr+26+20*i;
        for (uint k = 0; k < 4; ++k) {
            rec[k] = s.section[k];
            rec[k+4] = s.segment[k];
        }
        rec[8] = s.addr;
        rec[10] = s.size;
        uint type = s.flags & 255;
        rec[12] = type == 1 || type == 0x12 ? 0 : j.content+s.addr;
        rec[13] = s.align;
        rec[14] = s.reloc;
        rec[15] = s.count;
        rec[16] = s.flags;
    }
    for (uint i = id; i < j.nsyms; i += j.lanes) {
        device const auto& s = syms[i];
        auto nlist = (device uint*)(out+j.sym)+4*s.index;
        nlist[0] = s.string_offset;
        if (s.section) {
            nlist[1] = (s.descriptor << 16) | (s.section << 8) |
                       (s.local ? 0x0e : s.hidden ? 0x1f : 0x0f);
            uint addr = secs[s.section-1].addr;
            nlist[2] = addr+s.offset;
            nlist[3] = uint(addr+s.offset < addr);
        } else nlist[1] = 1;
        auto name = out+j.str+s.string_offset;
        if (!s.raw) *name++ = '_';
        for (uint k = 0; k < s.length; ++k) name[k] = pool[s.name+k];
    }
    auto fixups = (device const MachFixup*)(in+j.fixups);
    for (uint i = id; i < j.nfixups; i += j.lanes) {
        auto f = fixups[i];
        auto r = (device uint*)(out+f.dest);
        r[0] = f.offset;
        r[1] = f.kind | syms[f.symbol].index;
    }
    auto copies = (device const MachCopy*)(in+j.copies);
    for (uint i = id/32; i < j.ncopies; i += j.lanes/32) {
        auto c = copies[i];
        auto src = (c.source == MachCopy::leaf ? leaves :
                    c.source == MachCopy::flow ? words : pool)+c.start;
        auto dst = out+c.dest;
        if ((c.start | c.dest | c.length) & 3) {
            for (uint k = id%32; k < c.length; k += 32) dst[k] = src[k];
        } else {
            for (uint k = id%32; k < c.length/4; k += 32)
                ((device uint*)dst)[k] = ((device const uint*)src)[k];
        }
    }
}
