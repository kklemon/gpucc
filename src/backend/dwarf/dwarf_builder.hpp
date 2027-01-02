#pragma once
#include "core/dbg_ir.hpp"
#include "core/types.hpp"
#include "frontend/preprocess/preprocess.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gpucc::dwarf {

// Build DWARF v4 sections (.debug_abbrev, .debug_str, .debug_line, .debug_info,
// .debug_aranges, .debug_frame and corresponding .rela.debug_* sections) from
// TuDebugSnapshot + WaveDebugSnapshot (+ optional PpSourceMapSnapshot & host GpuVfs)
// and inject them into a relocatable ELF64 ET_REL object.
bool inject_dwarf_into_elf64_obj(
    const TuDebugSnapshot& tu,
    const WaveDebugSnapshot& wave,
    const PpSourceMapSnapshot* pp_smap, // optional (from pp_fetch_source_map_snapshot)
    const GpuVfs* vfs,                  // optional (host VFS paths/files)
    int8_t tu_pch_id,                   // -1 if no PCH, >=0 for Multi-PCH source map resolution
    const uint8_t* in_elf,
    size_t in_elf_sz,
    std::vector<uint8_t>& out_elf,
    std::string* err_out = nullptr);

// Parallel batch helper for all TUs in a wave (shares pre-indexed VFS newline caches across threads).
bool inject_dwarf_wave_parallel(
    const WaveDebugSnapshot& wave,
    const PpSourceMapSnapshot* pp_smap,
    const GpuVfs* vfs,
    const int8_t* tu_pch_ids, // optional array[num_tus]
    const std::vector<const uint8_t*>& in_elf_ptrs,
    const std::vector<uint32_t>& in_elf_sizes,
    std::vector<std::vector<uint8_t>>& out_elfs,
    std::string* err_out = nullptr);

} // namespace gpucc::dwarf
