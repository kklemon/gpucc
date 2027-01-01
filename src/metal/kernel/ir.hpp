#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <cstdint>
#endif

// The bridge describes typed operations, never A64 encodings. Keeping
// operands inline lets one GPU lane lower any operation independently.
namespace k64 {
using U = uint32_t;
using Wide = uint64_t;
enum Source : U { Zero, Slot, Immediate, Symbol, Frame, Reg };
struct Arg { U type, id; Wide value; };
enum Kind : U {
    Enter, Incoming, Pass, Call, Return, Jump, JumpZero, Move,
    Add, Sub, Mul, SDiv, UDiv, SRem, URem, And, Or, Xor, Shl, LShr, AShr,
    Extend, Load, Store, Index, Select, Compare, Bswap, Clz, Ctz, Rotate,
    Max, Min, UMax, UMin, Barrier, ReadSys, WriteSys, Release, Acquire, Pop, USubSat, BitClear, Trap
};
struct Op { U kind, bits, dst, aux; Arg a, b, c; };
struct Packet {
    U count, branch, fixups;
    U word[28], at[3], symbol[3];
};
enum : U { magic = 0x324b3641, reg_base = 4096 };
static_assert(sizeof(Op)==64 && sizeof(Packet)==148, "kernel IR layout");
} // namespace k64
