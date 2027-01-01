#pragma once
#include "core/c_types.hpp"
#include "core/elf_format.hpp"
#include "core/types.hpp"
#include "core/x86_defs.hpp"
#include <cstdint>

namespace arch_d {

void launch_elf_layout_tus(
    uint32_t num_tus,
    const TuDesc* d_tus,
    TuEnv* d_envs,
    FuncJob* d_jobs,
    uint32_t num_jobs,
    const RelocRec* d_reloc_arena,
    const char* d_src,
    ElfOutputDesc* d_out,
    uint32_t* d_tu_elf_sizes,
    uint32_t* d_sym_to_elf_all = nullptr,
    uint32_t max_syms_per_tu = 0u);

void launch_elf_emit_tus(
    uint32_t num_tus,
    const TuDesc* d_tus,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const char* d_src,
    ElfOutputDesc* d_out,
    const uint32_t* d_tu_elf_offs,
    uint8_t* d_elf_buf,
    uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    uint32_t emit_text_inline = 0u);

void launch_elf_emit_funcs(
    uint32_t num_jobs,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const ElfOutputDesc* d_out,
    uint8_t* d_elf_buf,
    const uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu);

} // namespace arch_d
