#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

// ============================================================
// DWARF v4 Binary Constants & LEB128 Encoding Helpers
// Pure C++17 (no CUDA dependencies)
// ============================================================

namespace dwarf4 {

// Compile flag bits for debug info generation (mirrors CompileFlags bits 22/23)
static constexpr uint32_t kCfDebugInfo     = 1u << 22;
static constexpr uint32_t kCfDebugLineOnly = 1u << 23;

// ELF section flags used by .debug_str
static constexpr uint64_t kShfMerge   = 0x10ULL;
static constexpr uint64_t kShfStrings = 0x20ULL;

// ---- Children flag ----
static constexpr uint8_t DW_CHILDREN_no  = 0x00;
static constexpr uint8_t DW_CHILDREN_yes = 0x01;

// ---- Tags (DWARF v4 Figure 18) ----
static constexpr uint16_t DW_TAG_array_type             = 0x01;
static constexpr uint16_t DW_TAG_enumeration_type       = 0x04;
static constexpr uint16_t DW_TAG_formal_parameter       = 0x05;
static constexpr uint16_t DW_TAG_lexical_block          = 0x0b;
static constexpr uint16_t DW_TAG_member                 = 0x0d;
static constexpr uint16_t DW_TAG_pointer_type           = 0x0f;
static constexpr uint16_t DW_TAG_compile_unit           = 0x11;
static constexpr uint16_t DW_TAG_structure_type         = 0x13;
static constexpr uint16_t DW_TAG_subroutine_type        = 0x15;
static constexpr uint16_t DW_TAG_typedef                = 0x16;
static constexpr uint16_t DW_TAG_union_type             = 0x17;
static constexpr uint16_t DW_TAG_unspecified_parameters = 0x18;
static constexpr uint16_t DW_TAG_subrange_type          = 0x21;
static constexpr uint16_t DW_TAG_base_type              = 0x24;
static constexpr uint16_t DW_TAG_const_type             = 0x26;
static constexpr uint16_t DW_TAG_enumerator             = 0x28;
static constexpr uint16_t DW_TAG_subprogram             = 0x2e;
static constexpr uint16_t DW_TAG_variable               = 0x34;
static constexpr uint16_t DW_TAG_volatile_type          = 0x35;
static constexpr uint16_t DW_TAG_restrict_type          = 0x37;

// ---- Attributes (DWARF v4 Figure 20) ----
static constexpr uint16_t DW_AT_location             = 0x02;
static constexpr uint16_t DW_AT_name                 = 0x03;
static constexpr uint16_t DW_AT_byte_size            = 0x0b;
static constexpr uint16_t DW_AT_bit_offset           = 0x0c;
static constexpr uint16_t DW_AT_bit_size             = 0x0d;
static constexpr uint16_t DW_AT_stmt_list            = 0x10;
static constexpr uint16_t DW_AT_low_pc               = 0x11;
static constexpr uint16_t DW_AT_high_pc              = 0x12;
static constexpr uint16_t DW_AT_language             = 0x13;
static constexpr uint16_t DW_AT_comp_dir             = 0x1b;
static constexpr uint16_t DW_AT_const_value          = 0x1c;
static constexpr uint16_t DW_AT_producer             = 0x25;
static constexpr uint16_t DW_AT_prototyped           = 0x27;
static constexpr uint16_t DW_AT_count                = 0x37;
static constexpr uint16_t DW_AT_data_member_location = 0x38;
static constexpr uint16_t DW_AT_decl_column          = 0x39;
static constexpr uint16_t DW_AT_decl_file            = 0x3a;
static constexpr uint16_t DW_AT_decl_line            = 0x3b;
static constexpr uint16_t DW_AT_declaration          = 0x3c;
static constexpr uint16_t DW_AT_encoding             = 0x3e;
static constexpr uint16_t DW_AT_external             = 0x3f;
static constexpr uint16_t DW_AT_frame_base           = 0x40;
static constexpr uint16_t DW_AT_type                 = 0x49;
static constexpr uint16_t DW_AT_data_bit_offset      = 0x6b;

// ---- Attribute Forms (DWARF v4 Figure 21) ----
static constexpr uint16_t DW_FORM_addr         = 0x01;
static constexpr uint16_t DW_FORM_data2        = 0x05;
static constexpr uint16_t DW_FORM_data4        = 0x06;
static constexpr uint16_t DW_FORM_data8        = 0x07;
static constexpr uint16_t DW_FORM_string       = 0x08;
static constexpr uint16_t DW_FORM_data1        = 0x0b;
static constexpr uint16_t DW_FORM_flag         = 0x0c;
static constexpr uint16_t DW_FORM_sdata        = 0x0d;
static constexpr uint16_t DW_FORM_strp         = 0x0e;
static constexpr uint16_t DW_FORM_udata        = 0x0f;
static constexpr uint16_t DW_FORM_ref4         = 0x13;
static constexpr uint16_t DW_FORM_sec_offset   = 0x17;
static constexpr uint16_t DW_FORM_exprloc      = 0x18;
static constexpr uint16_t DW_FORM_flag_present = 0x19;

// ---- Expressions / Location Operations (DWARF v4 Figure 24) ----
static constexpr uint8_t DW_OP_addr           = 0x03;
static constexpr uint8_t DW_OP_deref          = 0x06;
static constexpr uint8_t DW_OP_const1u        = 0x08;
static constexpr uint8_t DW_OP_const1s        = 0x09;
static constexpr uint8_t DW_OP_const2u        = 0x0a;
static constexpr uint8_t DW_OP_const2s        = 0x0b;
static constexpr uint8_t DW_OP_const4u        = 0x0c;
static constexpr uint8_t DW_OP_const4s        = 0x0d;
static constexpr uint8_t DW_OP_const8u        = 0x0e;
static constexpr uint8_t DW_OP_const8s        = 0x0f;
static constexpr uint8_t DW_OP_constu         = 0x10;
static constexpr uint8_t DW_OP_consts         = 0x11;
static constexpr uint8_t DW_OP_plus_uconst    = 0x23;
static constexpr uint8_t DW_OP_lit0           = 0x30;
static constexpr uint8_t DW_OP_reg0           = 0x50;
static constexpr uint8_t DW_OP_reg6           = 0x56; // x86-64 RBP
static constexpr uint8_t DW_OP_reg7           = 0x57; // x86-64 RSP
static constexpr uint8_t DW_OP_breg0          = 0x70;
static constexpr uint8_t DW_OP_breg6          = 0x76; // x86-64 RBP + sleb128
static constexpr uint8_t DW_OP_breg7          = 0x77; // x86-64 RSP + sleb128
static constexpr uint8_t DW_OP_regx           = 0x90;
static constexpr uint8_t DW_OP_fbreg          = 0x91;
static constexpr uint8_t DW_OP_bregx          = 0x92;
static constexpr uint8_t DW_OP_call_frame_cfa = 0x9c;
static constexpr uint8_t DW_OP_stack_value    = 0x9f;

// ---- Base Type Encodings (DWARF v4 Figure 25) ----
static constexpr uint8_t DW_ATE_address       = 0x01;
static constexpr uint8_t DW_ATE_boolean       = 0x02;
static constexpr uint8_t DW_ATE_complex_float = 0x03;
static constexpr uint8_t DW_ATE_float         = 0x04;
static constexpr uint8_t DW_ATE_signed        = 0x05;
static constexpr uint8_t DW_ATE_signed_char   = 0x06;
static constexpr uint8_t DW_ATE_unsigned      = 0x07;
static constexpr uint8_t DW_ATE_unsigned_char = 0x08;

// ---- Source Languages (DWARF v4 Figure 31) ----
static constexpr uint16_t DW_LANG_C89 = 0x0001;
static constexpr uint16_t DW_LANG_C   = 0x0002;
static constexpr uint16_t DW_LANG_C99 = 0x000c;
static constexpr uint16_t DW_LANG_C11 = 0x001d;

// ---- Line Number Standard Opcodes (DWARF v4 Figure 37) ----
static constexpr uint8_t DW_LNS_copy               = 0x01;
static constexpr uint8_t DW_LNS_advance_pc         = 0x02;
static constexpr uint8_t DW_LNS_advance_line       = 0x03;
static constexpr uint8_t DW_LNS_set_file           = 0x04;
static constexpr uint8_t DW_LNS_set_column         = 0x05;
static constexpr uint8_t DW_LNS_negate_stmt        = 0x06;
static constexpr uint8_t DW_LNS_set_basic_block    = 0x07;
static constexpr uint8_t DW_LNS_const_add_pc       = 0x08;
static constexpr uint8_t DW_LNS_fixed_advance_pc   = 0x09;
static constexpr uint8_t DW_LNS_set_prologue_end   = 0x0a;
static constexpr uint8_t DW_LNS_set_epilogue_begin = 0x0b;
static constexpr uint8_t DW_LNS_set_isa            = 0x0c;

// ---- Line Number Extended Opcodes (DWARF v4 Figure 38) ----
static constexpr uint8_t DW_LNE_end_sequence      = 0x01;
static constexpr uint8_t DW_LNE_set_address       = 0x02;
static constexpr uint8_t DW_LNE_define_file       = 0x03;
static constexpr uint8_t DW_LNE_set_discriminator = 0x04;

// ---- Call Frame Instructions (DWARF v4 Figure 40) ----
static constexpr uint8_t DW_CFA_advance_loc        = 0x40; // high 2 bits = 0x1, low 6 bits = delta
static constexpr uint8_t DW_CFA_offset             = 0x80; // high 2 bits = 0x2, low 6 bits = reg
static constexpr uint8_t DW_CFA_restore            = 0xc0; // high 2 bits = 0x3, low 6 bits = reg
static constexpr uint8_t DW_CFA_nop                = 0x00;
static constexpr uint8_t DW_CFA_set_loc            = 0x01;
static constexpr uint8_t DW_CFA_advance_loc1       = 0x02;
static constexpr uint8_t DW_CFA_advance_loc2       = 0x03;
static constexpr uint8_t DW_CFA_advance_loc4       = 0x04;
static constexpr uint8_t DW_CFA_offset_extended    = 0x05;
static constexpr uint8_t DW_CFA_restore_extended   = 0x06;
static constexpr uint8_t DW_CFA_undefined          = 0x07;
static constexpr uint8_t DW_CFA_same_value         = 0x08;
static constexpr uint8_t DW_CFA_register           = 0x09;
static constexpr uint8_t DW_CFA_remember_state     = 0x0a;
static constexpr uint8_t DW_CFA_restore_state      = 0x0b;
static constexpr uint8_t DW_CFA_def_cfa            = 0x0c;
static constexpr uint8_t DW_CFA_def_cfa_register   = 0x0d;
static constexpr uint8_t DW_CFA_def_cfa_offset     = 0x0e;
static constexpr uint8_t DW_CFA_def_cfa_expression = 0x0f;
static constexpr uint8_t DW_CFA_expression         = 0x10;
static constexpr uint8_t DW_CFA_offset_extended_sf = 0x11;
static constexpr uint8_t DW_CFA_def_cfa_sf         = 0x12;
static constexpr uint8_t DW_CFA_def_cfa_offset_sf  = 0x13;
static constexpr uint8_t DW_CFA_val_offset         = 0x14;
static constexpr uint8_t DW_CFA_val_offset_sf      = 0x15;
static constexpr uint8_t DW_CFA_val_expression     = 0x16;

// ---- Binary & LEB128 Encoding Helpers ----
inline void append_u8(std::vector<uint8_t>& out, uint8_t v) {
    out.push_back(v);
}

inline void append_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
}

inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
    out.push_back((uint8_t)((v >> 16) & 0xFFu));
    out.push_back((uint8_t)((v >> 24) & 0xFFu));
}

inline void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        out.push_back((uint8_t)((v >> (i * 8)) & 0xFFu));
    }
}

inline void patch_u32(std::vector<uint8_t>& out, size_t pos, uint32_t v) {
    out[pos + 0] = (uint8_t)(v & 0xFFu);
    out[pos + 1] = (uint8_t)((v >> 8) & 0xFFu);
    out[pos + 2] = (uint8_t)((v >> 16) & 0xFFu);
    out[pos + 3] = (uint8_t)((v >> 24) & 0xFFu);
}

inline void append_uleb128(std::vector<uint8_t>& out, uint64_t v) {
    do {
        uint8_t b = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0u) b |= 0x80u;
        out.push_back(b);
    } while (v != 0u);
}

inline void append_sleb128(std::vector<uint8_t>& out, int64_t v) {
    bool more = true;
    while (more) {
        uint8_t b = (uint8_t)(v & 0x7F);
        v >>= 7;
        bool sign_bit = (b & 0x40u) != 0u;
        if ((v == 0 && !sign_bit) || (v == -1 && sign_bit)) {
            more = false;
        } else {
            b |= 0x80u;
        }
        out.push_back(b);
    }
}

inline void append_cstr(std::vector<uint8_t>& out, const char* s, size_t len) {
    if (len > 0) {
        size_t pos = out.size();
        out.resize(pos + len);
        std::memcpy(out.data() + pos, s, len);
    }
    out.push_back(0);
}

} // namespace dwarf4
