#pragma once

// Low-level, one-slot IR. Keeping slots fixed width makes every fragment
// offset, branch delta and relocation final before instruction selection.
// Tags use bits 28:25 == 0000, outside the A64 classes this emitter uses.
// Target-specific operations (e.g. NEON and inline assembly) can coexist
// as literal words. The scalar reference uses its original direct emitter.
enum : uint32_t {
    AI_CONST = 0x20000000u, AI_OP = 0x21000000u, AI_LOAD = 0x40000000u,
    AI_STORE = 0x60000000u, AI_JUMP = 0x61000000u,
    AI_ADD = 1, AI_SUB, AI_MUL, AI_UDIV, AI_SDIV, AI_MOD,
    AI_AND, AI_OR, AI_XOR, AI_SHL, AI_SHR, AI_ASR, AI_NEG, AI_NOT,
    AI_CMP, AI_ZERO, AI_SET, AI_MOVE, AI_SIGN, AI_RET, AI_CALL, AI_TAIL,
    AI_SAVE, AI_FRAME, AI_PUSH_BASE, AI_ALLOC, AI_BASE, AI_FREE, AI_POP_BASE, AI_RESTORE
};

inline uint32_t arm_op(uint32_t op, bool wide = false, uint32_t dst = 0,
                       uint32_t a = 0, uint32_t b = 0) {
    return AI_OP | (op<<16) | (uint32_t(wide)<<15) | (b<<10) | (a<<5) | dst;
}

inline uint32_t arm_const(bool wide, uint32_t dst, uint32_t value, uint32_t chunk = 0) {
    return AI_CONST | (uint32_t(wide)<<23) | (chunk<<21) | ((value & 65535)<<5) | dst;
}

inline uint32_t arm_access(bool store, uint32_t size, bool sign, uint32_t reg,
                           uint32_t addr, uint32_t index) {
    uint32_t scale = size == 8 ? 3u : size == 4 ? 2u : size == 2 ? 1u : 0u;
    return (store ? AI_STORE : AI_LOAD) | (uint32_t(!store && sign && size < 4)<<24) |
           (scale<<22) | (index<<10) | (addr<<5) | reg;
}

inline bool arm_is_ir(uint32_t x) {
    return (x & 0x1e000000u) == 0 && (x >> 29) >= 1 && (x >> 29) <= 3;
}

// Used by the independent lowering kernel and by the scalar IR tests.
// An unsupported opcode becomes an undefined instruction, never a NOP.
inline uint32_t arm_select(uint32_t x) {
    if (!arm_is_ir(x)) return x;
    uint32_t tag = x & 0xff000000u;
    if (tag == AI_CONST) {
        uint32_t part = (x>>21)&3;
        return ((x&0x800000u) << 8) | (part ? 0x72800000u : 0x52800000u) | (x&0x7fffffu);
    }
    if (tag == AI_JUMP) {
        uint32_t delta = x & 0xffffffu;
        return 0x14000000u | (delta & 0x800000u ? 0x3000000u : 0u) | delta;
    }
    if (tag != AI_OP) {
        uint32_t op = tag == AI_STORE ? 0u : tag == AI_LOAD ? 1u : 3u;
        return 0x39000000u | (((x>>22)&3)<<30) | (op<<22) | (x&0x3fffffu);
    }
    uint32_t sf = (x&0x8000u)<<16;
    uint32_t d = x&31, a = (x>>5)&31, b = (x>>10)&31;
    uint32_t pair = sf | (a<<5) | (b<<16);
    switch ((x>>16)&255) {
        case AI_ADD: return 0x0b000000u | pair | d;
        case AI_SUB: return 0x4b000000u | pair | d;
        case AI_MUL: return 0x1b007c00u | pair | d;
        case AI_UDIV: return 0x1ac00800u | pair | d;
        case AI_SDIV: return 0x1ac00c00u | pair | d;
        case AI_MOD: return 0x1b008200u | sf | (a<<10) | (b<<16) | d;
        case AI_AND: return 0x0a000000u | pair | d;
        case AI_OR: return 0x2a000000u | pair | d;
        case AI_XOR: return 0x4a000000u | pair | d;
        case AI_SHL: return 0x1ac02000u | pair | d;
        case AI_SHR: return 0x1ac02400u | pair | d;
        case AI_ASR: return 0x1ac02800u | pair | d;
        case AI_NEG: return 0x4b0003e0u | sf | (a<<16) | d;
        case AI_NOT: return 0x2a2003e0u | sf | (a<<16) | d;
        case AI_CMP: return 0x6b00001fu | pair;
        case AI_ZERO: return 0x7100001fu | sf | (a<<5);
        case AI_SET: return 0x1a9f07e0u | ((a^1u)<<12) | d;
        case AI_MOVE: return 0x2a0003e0u | sf | (a<<16) | d;
        case AI_SIGN: return 0x93407c00u | (a<<5) | d;
        case AI_RET: return 0xd65f03c0u;
        case AI_CALL: return 0x94000000u;
        case AI_TAIL: return 0x14000000u;
        case AI_SAVE: return 0xa9bf7bfdu;
        case AI_FRAME: return 0x910003fdu;
        case AI_PUSH_BASE: return 0xf81f0ff3u;
        case AI_ALLOC: return 0xcb3363ffu;
        case AI_BASE: return 0x910003f3u;
        case AI_FREE: return 0xd10043bfu;
        case AI_POP_BASE: return 0xf84107f3u;
        case AI_RESTORE: return 0xa8c17bfdu;
    }
    return 0;
}
