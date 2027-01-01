#pragma once
#include "core/compiler_api.hpp"
#include "host/asm/gas_serialize.hpp"
#include <cstdint>
#include <memory>
#include <vector>

namespace arch_d {

// Hint Transparent Huge Pages (MADV_HUGEPAGE) on a 2 MB-aligned host buffer before cudaHostRegister
void hint_transparent_hugepage(void* ptr, size_t bytes);

struct PreAssembledMiniWave;

// Start assembling mini-pack inline-asm TUs on host worker threads concurrently with GPU Lower/ELF/D2H!
std::shared_ptr<PreAssembledMiniWave> start_preassemble_mini_pack(
    host_asm::MiniGasWavePack&& mini_pack);

const host_asm::MiniGasWavePack& get_preassembled_mini_pack(
    const PreAssembledMiniWave& pre);

void attach_hybrid_finalizer(
    CompiledObjResult& out,
    uint32_t num_tus,
    bool used_pinned,
    host_asm::MiniGasWavePack&& mini_pack,
    std::vector<host_asm::TuAsmInput>&& full_asm_inputs,
    std::shared_ptr<std::vector<char>> lazy_pch_src,
    std::shared_ptr<PreAssembledMiniWave> pre_asm = nullptr);

// Zero-D2H In-VRAM Link Mode finalizer:
// Uses ONLY the selectively D2H'd Mini-GAS base slices (NOT pure-GPU TUs!) to finalize
// Mini-GAS and Full-GAS TUs in parallel in host RAM (ZERO disk writes!), consuming
// pre-assembled Mini-GAS objects when overlapped with GPU Lower + ELF emission.
void attach_hybrid_ram_finalizer(
    CompiledObjResult& out,
    uint32_t num_tus,
    const uint8_t* pinned_mini_base,
    std::vector<uint8_t>&& mini_base_buf,
    std::vector<uint32_t>&& mini_tu_off,
    const std::vector<uint32_t>& tu_size,
    const uint32_t* wave_orig_indices,
    host_asm::MiniGasWavePack&& mini_pack,
    std::vector<host_asm::TuAsmInput>&& full_asm_inputs,
    std::shared_ptr<std::vector<char>> lazy_pch_src,
    std::shared_ptr<PreAssembledMiniWave> pre_asm = nullptr);

} // namespace arch_d
