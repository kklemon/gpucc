// Use the same typed operations and x86-64 instruction encoder as Arch D.
// Both passes are parallel across individual IR instructions.
#include "../gpu_ir.cuh"
#include "../gpu_types.cuh"
#include "selection.hpp"

// Encode every instruction independently. Large functions (such as the
// SQLite VM) can occupy the whole GPU during the expensive opcode switch.
kernel void encode_x86(device const IrOp* ops [[buffer(0)]],
                       device uchar* raw [[buffer(1)]],
                       device RelocRec* records [[buffer(2)]],
                       device ushort2* offsets [[buffer(3)]],
                       device uint2* groups [[buffer(4)]],
                       device atomic_uint* error [[buffer(5)]],
                       constant uint& n [[buffer(6)]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint i [[thread_position_in_grid]]) {
    // Launch complete SIMD groups, including a sentinel for offset(n).
    uint2 size = 0;
    if (i < n) {
        uchar insn[16];
        RelocRec rr;
        X64Asm a{insn, 0, 16, &rr, 0, 1, false};
        IrOp op = ops[i];
        if (op.op == IR_SCALAR_LOAD || op.op == IR_SCALAR_STORE) {
            scalar_memory(op, a);
        } else if (op.op == IR_INT_CAST || op.op == IR_INT_BINARY || op.op == IR_INT_IMM) {
            select_integer(op, a);
        } else if (op.op == IR_BRANCH_ZERO) {
            a.test_rr64(RAX, RAX);
            a.jcc_rel32(op.r1 ? CC_E : CC_NE);
        } else if (op.op == IR_INLINE_ASM) {
            a.overflow = true;  // textual assembly must have gone to the host
        } else if (op.op == IR_PROLOGUE_SUB_RSP && !op.imm) {
            // Direct Arch A reserves the frame field even for empty frames.
            a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); a.emit32(0);
        } else {
            emit_one_ir_op(op, IrFuncMeta{}, a);
        }
        if (a.overflow) {
            atomic_fetch_min_explicit(error, i, memory_order_relaxed);
        } else {
            for (uint j = 0; j < a.pos; ++j) raw[i*16ul+j] = insn[j];
            if (a.num_relocs) records[i] = rr;
            size = uint2(a.pos, a.num_relocs);
        }
    }
    uint2 start = simd_prefix_exclusive_sum(size);
    offsets[i] = ushort2(start);
    if (lane == 31) groups[i/32] = start + size;
}

// Exclusive prefix sums turn instruction lengths and relocation counts
// into disjoint output intervals. Resolve jumps against the same index.
kernel void lower_x86(device const IrOp* ops [[buffer(0)]],
                      device const ushort2* offsets [[buffer(1)]],
                      device const uint2* groups [[buffer(2)]],
                      device uchar* code [[buffer(3)]],
                      device RelocRec* relocs [[buffer(4)]],
                      device const uchar* raw [[buffer(5)]],
                      device const RelocRec* rawRecords [[buffer(6)]],
                      constant uint& n [[buffer(7)]],
                      device atomic_uint* error [[buffer(8)]],
                      uint i [[thread_position_in_grid]]) {
    uint2 start = groups[i/32] + uint2(offsets[i]);
    uint2 limit = groups[(i+1)/32] + uint2(offsets[i+1]);
    uint begin = start.x, end = limit.x;
    for (uint j = begin; j < end; ++j) code[j] = raw[16ul*i + j-begin];
    if (start.y != limit.y) {
        RelocRec rr = rawRecords[i];
        rr.offset += begin;
        relocs[start.y] = rr;
    }
    if (ops[i].op == IR_JMP || ops[i].op == IR_JCC || ops[i].op == IR_BRANCH_ZERO) {
        // The host recorder stores a relative instruction index.
        uint target = i + uint(ops[i].imm);
        if (target > n || ops[i].imm == 0xfffffffful || end-begin < 4) {
            atomic_fetch_min_explicit(error, i, memory_order_relaxed);
            return;
        }
        uint disp = groups[target/32].x + offsets[target].x - end;
        for (uint j = 0; j < 4; ++j) code[end-4+j] = uchar(disp >> (8*j));
    }
}
