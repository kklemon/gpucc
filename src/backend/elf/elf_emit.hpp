#pragma once
#include "core/c_types.hpp"
#include "core/elf_format.hpp"
#include "core/types.hpp"
#include "core/x86_defs.hpp"
#include "driver/vram_obj_view.hpp"
#include <cstdint>

namespace arch_d {

struct GpuViewTuLayout {
    uint32_t num_secs;
    uint32_t num_syms;
    uint32_t sym_local_cnt;
    uint32_t num_relas;
    uint32_t shstr_size;
    uint32_t strtab_size;
    uint32_t payload_size;
    uint32_t sec_base;
    uint32_t sym_base;
    uint32_t rela_base;
    uint32_t shstr_base;
    uint32_t str_base;
    uint32_t payload_base;
    uint32_t text_payload_off;
    uint32_t active;
    uint32_t pad;
};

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
    uint32_t emit_text_inline = 0u,
    const uint8_t* d_skip_tu = nullptr);

void launch_elf_emit_funcs(
    uint32_t num_jobs,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const ElfOutputDesc* d_out,
    uint8_t* d_elf_buf,
    const uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    const uint8_t* d_skip_tu = nullptr);

void launch_view_layout_tus(
    uint32_t num_tus,
    const TuEnv* d_envs,
    const ElfOutputDesc* d_out,
    const uint8_t* d_tu_is_view,
    GpuViewTuLayout* d_vlayouts);

void launch_view_emit_tus(
    uint32_t num_tus,
    const TuDesc* d_tus,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const char* d_src,
    const ElfOutputDesc* d_out,
    const GpuViewTuLayout* d_vlayouts,
    uint8_t* d_payload_buf,
    VramViewSecDesc* d_secs,
    VramViewSymDesc* d_syms,
    VramViewRelaDesc* d_relas,
    char* d_shstrtab,
    char* d_strtab,
    uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    uint32_t allow_compact_kept = 1u);

void launch_view_emit_funcs(
    uint32_t num_jobs,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const GpuViewTuLayout* d_vlayouts,
    uint8_t* d_payload_buf,
    VramViewRelaDesc* d_relas,
    const uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu);

} // namespace arch_d
