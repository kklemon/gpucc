#pragma once
#include "core/c_types.hpp"
#include "core/types.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Tagged pp_off encoding (matches GpuDiagRec::byte_off convention):
// - bits 0..29 (0x3FFFFFFFu): byte offset in wave `ts.d_src` (bit 30 == 0) or `pch_ts.d_src` (bit 30 == 1)
// - bit 30     (0x40000000u): 1 = offset is inside `pch_ts.d_src`
// - bit 31     (0x80000000u): 1 = prologue_end marker (first body statement after function prologue)
// - value 0u                : unknown / unset location
static constexpr uint32_t DBG_LOC_OFF_MASK     = 0x3FFFFFFFu;
static constexpr uint32_t DBG_LOC_PCH_BIT      = 0x40000000u;
static constexpr uint32_t DBG_LOC_PROLOGUE_END = 0x80000000u;

struct GpuLineSample {
    uint32_t code_off;      // byte offset relative to function start in .text (0 .. code_len - 1)
    uint32_t tagged_pp_off; // DBG_LOC_* encoded source offset
};

enum DbgVarKind : uint8_t {
    DBG_VAR_STACK_LOCAL = 0, // [rbp + rbp_off] via DW_OP_fbreg (or reg_dwarf if != 0xFF)
    DBG_VAR_PARAM       = 1, // formal parameter at [rbp + rbp_off] (or reg_dwarf if != 0xFF)
    DBG_VAR_STATIC_SYM  = 2, // function-local static variable (rbp_off holds TuEnv sym_id!)
    DBG_VAR_CONST_VAL   = 3, // compile-time integer constant (const_val via DW_OP_consts)
};

struct DbgLocalVar {
    uint32_t name_off;      // TuEnv string offset (bit 30 = pch_src, bit 31 = synth_names)
    uint32_t name_len;
    uint32_t type_id;       // index into TuEnv::types[]
    int32_t  rbp_off;       // signed RBP offset (when kind==0/1), or sym_id (when kind==2)
    uint32_t decl_loc;      // tagged_pp_off of declaration
    uint8_t  kind;          // DbgVarKind
    uint8_t  reg_dwarf;     // 0xFF = on stack [rbp + rbp_off]; < 64 = x86-64 DWARF register number!
    uint8_t  const_mask;    // bits 0..5: const qualifier at ptr depth 0..5 (matches SymRec::const_mask)
    uint8_t  scope_depth;   // lexical scope depth (1 = function top-level)
    int64_t  const_val;     // valid if kind == DBG_VAR_CONST_VAL or constant-rematerialized
};

// Per-FuncJob GPU-side debug metadata collected during ParseIR and Line Compaction
struct DbgFuncMetaGPU {
    uint32_t decl_loc;      // tagged_pp_off of function definition/opening brace
    uint32_t var_start;     // start index in wave d_dbg_vars[]
    uint32_t var_count;     // number of DbgLocalVar entries for this job
    uint32_t line_start;    // start index in wave d_line_samples[]
    uint32_t line_count;    // number of GpuLineSample entries for this job
    uint8_t  has_frame_ptr; // 1 = standard push %rbp; mov %rsp, %rbp prologue; 0 = frameless leaf
    uint8_t  pad[3];
};

struct DbgFuncRec {
    uint32_t sym_id;        // index into TuDebugSnapshot::syms[]
    uint32_t code_off;      // byte offset in TU's .text section
    uint32_t code_len;      // byte length in TU's .text section
    uint32_t decl_loc;      // tagged_pp_off of function declaration/definition
    uint32_t line_start;    // start index in TuDebugSnapshot::line_samples[]
    uint32_t line_count;    // number of GpuLineSample entries
    uint32_t var_start;     // start index in TuDebugSnapshot::local_vars[]
    uint32_t var_count;     // number of DbgLocalVar entries
    uint8_t  has_frame_ptr; // 1 = standard push %rbp; mov %rsp, %rbp prologue; 0 = frameless leaf
    uint8_t  pad[3];
};

struct TuDebugSnapshot {
    uint32_t                   tu_id         = 0;
    int32_t                    vfs_file_id   = -1;
    uint32_t                   compile_flags = 0;
    uint32_t                   pp_off        = 0;
    uint32_t                   pp_len        = 0;
    uint32_t                   text_size     = 0;
    std::string                primary_file; // e.g. "src/foo.c"
    std::string                comp_dir;     // e.g. "/root/gpucc"
    std::vector<TypeRec>       types;
    std::vector<FieldRec>      fields;
    std::vector<FuncParamRec>  params;
    std::vector<SymRec>        syms;
    std::vector<char>          synth_names;
    std::vector<DbgFuncRec>    funcs;
    std::vector<GpuLineSample> line_samples;
    std::vector<DbgLocalVar>   local_vars;
};

struct WaveDebugSnapshot {
    std::vector<char>            wave_src; // host mirror of ts.d_src (copied ONLY when CF_DEBUG_INFO is set)
    std::vector<char>            pch_src;  // host mirror of pch_ts.d_src (if Multi-PCH active)
    std::vector<TuDebugSnapshot> tus;
};

#ifndef __CUDACC__
#define GPUCC_DBG_HD inline
#else
#define GPUCC_DBG_HD __host__ __device__ inline
#endif

GPUCC_DBG_HD uint8_t x86_reg_to_dwarf_reg(uint8_t r, bool is_xmm = false) {
    if (is_xmm) return (r < 16u) ? (uint8_t)(17u + r) : 0xFFu;
    constexpr uint8_t kGpMap[16] = {
        0,  // RAX (0) -> 0
        2,  // RCX (1) -> 2
        1,  // RDX (2) -> 1
        3,  // RBX (3) -> 3
        7,  // RSP (4) -> 7
        6,  // RBP (5) -> 6
        4,  // RSI (6) -> 4
        5,  // RDI (7) -> 5
        8, 9, 10, 11, 12, 13, 14, 15
    };
    return (r < 16u) ? kGpMap[r] : 0xFFu;
}
