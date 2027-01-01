#pragma once
#include "host.hpp"
#include <string_view>
#include "../host_asm_emit.hpp"

namespace gpucc {
inline std::string_view symbol_name(const TuEnv& e, const char* src, const SymRec& s) {
    if (s.asm_name_len) return {tu_str_ptr(e, src, s.asm_name_off), s.asm_name_len};
    return {tu_str_ptr(e, src, s.name_off), s.name_len};
}

struct Alias { uint32_t symbol, target; };

// Only functions still containing textual assembly need a host assembler.
// Raw instructions, including simple inline asm, use normal GPU lowering.
struct Assembly {
    host_asm::MiniGasWavePack pack;
    uint32_t save(std::string_view name);
    void add(const TuEnv&, const char*, uint32_t sid, const IrOp*, uint32_t n);
    Bytes finish(TuEnv&, const char*, const std::vector<Alias>& aliases, bool& external);
};
Bytes merge(Bytes main, const Bytes& extra);
} // namespace gpucc
