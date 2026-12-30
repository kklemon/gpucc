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
                       device uint* sizes [[buffer(3)]],
                       device uint* relocs [[buffer(4)]],
                       device atomic_uint* error [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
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
        sizes[i] = relocs[i] = 0;
        return;
    }
    for (uint j = 0; j < a.pos; ++j) raw[i*16ul+j] = insn[j];
    if (a.num_relocs) records[i] = rr;
    sizes[i] = a.pos;
    relocs[i] = a.num_relocs;
}

// Exclusive prefix sums turn instruction lengths and relocation counts
// into disjoint output intervals. Resolve jumps against the same index.
kernel void lower_x86(device const IrOp* ops [[buffer(0)]],
                      device const uint* positions [[buffer(1)]],
                      device const uint* records [[buffer(2)]],
                      device uchar* code [[buffer(3)]],
                      device RelocRec* relocs [[buffer(4)]],
                      device const uchar* raw [[buffer(5)]],
                      device const RelocRec* rawRecords [[buffer(6)]],
                      constant uint& n [[buffer(7)]],
                      device atomic_uint* error [[buffer(8)]],
                      uint i [[thread_position_in_grid]]) {
    uint begin = positions[i], end = positions[i+1];
    for (uint j = begin; j < end; ++j) code[j] = raw[16ul*i + j-begin];
    if (records[i] != records[i+1]) {
        RelocRec rr = rawRecords[i];
        rr.offset += begin;
        relocs[records[i]] = rr;
    }
    if (ops[i].op == IR_JMP || ops[i].op == IR_JCC || ops[i].op == IR_BRANCH_ZERO) {
        // The host recorder stores a relative instruction index.
        uint target = i + uint(ops[i].imm);
        if (target > n || ops[i].imm == 0xfffffffful || end-begin < 4) {
            atomic_fetch_min_explicit(error, i, memory_order_relaxed);
            return;
        }
        uint disp = positions[target] - end;
        for (uint j = 0; j < 4; ++j) code[end-4+j] = uchar(disp >> (8*j));
    }
}
