#include "preprocess.hpp"

// Only a Bloom filter has been applied to candidates. Resolve collisions
// and #undef on the device before scanning variable replacement lengths.
kernel void pp_resolve(device PpPiece* pieces, device const PpBase* bases,
                       device const uchar* bytes, device const PpDefinition* defs,
                       device uint* lengths, uint i [[thread_position_in_grid]]) {
    PpPiece p = pieces[i];
    PpBase base = bases[p.unit];
    uint len = p.len;
    if (p.head < PP_SHARED) {
        uint id = p.head;
        p.head = PP_LITERAL;
        while (id != PP_LITERAL) {
            PpDefinition d = defs[base.defs + id];
            id = d.next;
            if (p.epoch >= d.until || d.len != p.len) continue;
            uint j = 0;
            while (j < d.len && bytes[base.bytes+d.name+j] == bytes[base.bytes+p.off+j]) ++j;
            if (j != d.len) continue;
            p.off = d.body;
            p.len = d.size;
            p.head = 0; // replacement, with one space on each side
            len = d.size + 2;
            break;
        }
        pieces[i] = p;
    }
    lengths[i] = len;
}

kernel void pp_emit(device const PpPiece* pieces, device const PpBase* bases,
                    device const uchar* bytes, device const uint* offsets,
                    device uchar* output, device const uchar* pool,
                    uint tid [[thread_position_in_grid]]) {
    uint i = tid / PP_LANES, lane = tid % PP_LANES;
    PpPiece p = pieces[i];
    if (p.head == PP_HOLE) {
        // End each unit before the lexer runs. For a .i hole the host
        // fills the preceding bytes in a separate pass.
        if (!lane) output[offsets[i] + p.len - 1] = 0;
        return;
    }
    uint dst = offsets[i];
    device const uchar* input = p.head == PP_SHARED ? pool : bytes + bases[p.unit].bytes;
    if (p.head < PP_SHARED) {
        if (!lane) output[dst] = output[dst+p.len+1] = ' ';
        ++dst;
    }
    for (uint j = lane; j < p.len; j += PP_LANES) output[dst+j] = input[p.off+j];
}
