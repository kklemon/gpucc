#pragma once
#include "macros.hpp"
#include <stdint.h>

// ============================================================
// Shared x86-64 / SSE2 Registers, Relocations & Instruction Encoder Base
// Used by BOTH GPU lowering (X64Asm) and Host Mini-GAS (HostX64Enc)
// ============================================================

enum X64Reg : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum X64Xmm : uint8_t {
    XMM0 = 0, XMM1 = 1, XMM2 = 2, XMM3 = 3,
    XMM4 = 4, XMM5 = 5, XMM6 = 6, XMM7 = 7,
    XMM8 = 8, XMM9 = 9, XMM10 = 10, XMM11 = 11,
    XMM12 = 12, XMM13 = 13, XMM14 = 14, XMM15 = 15
};

enum X64CC : uint8_t {
    CC_O  = 0x0, CC_NO = 0x1,
    CC_B  = 0x2, CC_AE = 0x3, // unsigned <, >=
    CC_E  = 0x4, CC_NE = 0x5, // ==, !=
    CC_BE = 0x6, CC_A  = 0x7, // unsigned <=, >
    CC_S  = 0x8, CC_NS = 0x9,
    CC_P  = 0xA, CC_NP = 0xB,
    CC_L  = 0xC, CC_GE = 0xD, // signed <, >=
    CC_LE = 0xE, CC_G  = 0xF  // signed <=, >
};

enum ElfRelocType : uint8_t {
    R_X86_64_NONE          = 0,
    R_X86_64_64            = 1,
    R_X86_64_PC32          = 2,
    R_X86_64_PLT32         = 4,
    R_X86_64_GOTPCREL      = 9,
    R_X86_64_32            = 10,
    R_X86_64_32S           = 11,
    R_X86_64_DTPOFF64      = 17,
    R_X86_64_DTPOFF32      = 21,
    R_X86_64_GOTTPOFF      = 22,
    R_X86_64_TPOFF32       = 23,
    R_X86_64_REX_GOTPCRELX = 42
};

enum RelocTargetKind : uint8_t {
    REL_SYM    = 0, // target_id is TU symbol index
    REL_RODATA = 1, // target_id is byte offset inside TU's .rodata
    REL_DATA   = 2, // target_id is byte offset inside TU's .data
    REL_BSS    = 3  // target_id is byte offset inside TU's .bss
};

struct RelocRec {
    uint32_t offset;      // byte offset within function code (or .data / custom section)
    uint32_t target_id;   // sym_id or section offset
    int32_t  addend;
    uint8_t  type;        // ElfRelocType
    uint8_t  target_kind; // RelocTargetKind
    uint8_t  src_sec;     // 0/.data=default, >=5 = custom section index (section - 5)
    uint8_t  pad;
};

// CRTP base providing zero-overhead shared x86-64 + SSE2 instruction encoding
// Derived must provide: emit8(uint8_t), patch32(uint32_t at, uint32_t v).
template <typename Derived>
struct X64EncoderBase {
    GPUCC_HD Derived& self() { return *static_cast<Derived*>(this); }

    GPUCC_HD void set_next_seg(uint8_t seg) {
        if (seg == 1) self().emit8(0x65);
        else if (seg == 2) self().emit8(0x64);
    }
    GPUCC_HD void emit16(uint16_t v) {
        self().emit8((uint8_t)(v & 0xFF));
        self().emit8((uint8_t)((v >> 8) & 0xFF));
    }
    GPUCC_HD void emit32(uint32_t v) {
        self().emit8((uint8_t)(v & 0xFF));
        self().emit8((uint8_t)((v >> 8) & 0xFF));
        self().emit8((uint8_t)((v >> 16) & 0xFF));
        self().emit8((uint8_t)((v >> 24) & 0xFF));
    }
    GPUCC_HD void emit64(uint64_t v) {
        emit32((uint32_t)(v & 0xFFFFFFFFULL));
        emit32((uint32_t)(v >> 32));
    }

    GPUCC_HD void rex(bool w, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        if (v != 0x40) self().emit8(v);
    }
    GPUCC_HD void rex_force(bool w, uint8_t r, uint8_t x, uint8_t b) {
        self().emit8((uint8_t)(0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3)));
    }
    GPUCC_HD void modrm(uint8_t mod, uint8_t reg, uint8_t rm) {
        self().emit8((uint8_t)((mod << 6) | ((reg & 7) << 3) | (rm & 7)));
    }
    GPUCC_HD void sib(uint8_t scale, uint8_t idx, uint8_t base) {
        self().emit8((uint8_t)((scale << 6) | ((idx & 7) << 3) | (base & 7)));
    }
    GPUCC_HD void emit_mem_disp(uint8_t reg_field, uint8_t base, int32_t disp) {
        uint8_t b3 = base & 7;
        if (disp == 0 && b3 != 5) { // RBP/R13 require disp8=0
            modrm(0, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
        } else if (disp >= -128 && disp <= 127) {
            modrm(1, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
            self().emit8((uint8_t)(int8_t)disp);
        } else {
            modrm(2, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
            emit32((uint32_t)disp);
        }
    }

    // ---- Basic control / stack ----
    GPUCC_HD void nop() { self().emit8(0x90); }
    GPUCC_HD void ud2() { self().emit8(0x0F); self().emit8(0x0B); }
    GPUCC_HD void ret() { self().emit8(0xC3); }
    GPUCC_HD void leave() { self().emit8(0xC9); }
    GPUCC_HD void push(uint8_t r) { if (r >= 8) self().emit8(0x41); self().emit8((uint8_t)(0x50 + (r & 7))); }
    GPUCC_HD void pop(uint8_t r)  { if (r >= 8) self().emit8(0x41); self().emit8((uint8_t)(0x58 + (r & 7))); }

    // ---- Data movement ----
    GPUCC_HD void mov_rr64(uint8_t dst, uint8_t src) { rex(true, src, 0, dst); self().emit8(0x89); modrm(3, src, dst); }
    GPUCC_HD void mov_rr32(uint8_t dst, uint8_t src) { rex(false, src, 0, dst); self().emit8(0x89); modrm(3, src, dst); }
    GPUCC_HD void mov_ri64(uint8_t dst, uint64_t imm) {
        if (imm == 0) {
            rex(false, dst, 0, dst); self().emit8(0x31); modrm(3, dst, dst);
        } else if (imm <= 0x7FFFFFFFULL) {
            rex(false, 0, 0, dst); self().emit8((uint8_t)(0xB8 + (dst & 7))); emit32((uint32_t)imm);
        } else if ((int64_t)imm >= -2147483648LL && (int64_t)imm <= 2147483647LL) {
            rex(true, 0, 0, dst); self().emit8(0xC7); modrm(3, 0, dst); emit32((uint32_t)(int32_t)imm);
        } else {
            rex(true, 0, 0, dst); self().emit8((uint8_t)(0xB8 + (dst & 7))); emit64(imm);
        }
    }
    GPUCC_HD void mov_ri32(uint8_t dst, uint32_t imm) {
        if (imm == 0) { rex(false, dst, 0, dst); self().emit8(0x31); modrm(3, dst, dst); }
        else { rex(false, 0, 0, dst); self().emit8((uint8_t)(0xB8 + (dst & 7))); emit32(imm); }
    }

    // Loads from [base + disp]
    GPUCC_HD void mov_rm64(uint8_t dst, uint8_t base, int32_t disp)   { rex(true, dst, 0, base); self().emit8(0x8B); emit_mem_disp(dst, base, disp); }
    GPUCC_HD void mov_rm32(uint8_t dst, uint8_t base, int32_t disp)   { rex(false, dst, 0, base); self().emit8(0x8B); emit_mem_disp(dst, base, disp); }
    GPUCC_HD void movsxd_rm(uint8_t dst, uint8_t base, int32_t disp)  { rex(true, dst, 0, base); self().emit8(0x63); emit_mem_disp(dst, base, disp); }
    GPUCC_HD void movsx_rm8(uint8_t dst, uint8_t base, int32_t disp)  { rex(true, dst, 0, base); self().emit8(0x0F); self().emit8(0xBE); emit_mem_disp(dst, base, disp); }
    GPUCC_HD void movzx_rm8(uint8_t dst, uint8_t base, int32_t disp)  { rex(false, dst, 0, base); self().emit8(0x0F); self().emit8(0xB6); emit_mem_disp(dst, base, disp); }
    GPUCC_HD void movsx_rm16(uint8_t dst, uint8_t base, int32_t disp) { rex(true, dst, 0, base); self().emit8(0x0F); self().emit8(0xBF); emit_mem_disp(dst, base, disp); }
    GPUCC_HD void movzx_rm16(uint8_t dst, uint8_t base, int32_t disp) { rex(false, dst, 0, base); self().emit8(0x0F); self().emit8(0xB7); emit_mem_disp(dst, base, disp); }

    // Stores to [base + disp]
    GPUCC_HD void mov_mr64(uint8_t base, int32_t disp, uint8_t src) { rex(true, src, 0, base); self().emit8(0x89); emit_mem_disp(src, base, disp); }
    GPUCC_HD void mov_mr32(uint8_t base, int32_t disp, uint8_t src) { rex(false, src, 0, base); self().emit8(0x89); emit_mem_disp(src, base, disp); }
    GPUCC_HD void mov_mr16(uint8_t base, int32_t disp, uint8_t src) { self().emit8(0x66); rex(false, src, 0, base); self().emit8(0x89); emit_mem_disp(src, base, disp); }
    GPUCC_HD void mov_mr8(uint8_t base, int32_t disp, uint8_t src) {
        if (src >= 4 || base >= 8) rex_force(false, src, 0, base);
        self().emit8(0x88); emit_mem_disp(src, base, disp);
    }

    // Register sign/zero extensions
    GPUCC_HD void movsx_rr8(uint8_t dst, uint8_t src)  { rex(true, dst, 0, src); self().emit8(0x0F); self().emit8(0xBE); modrm(3, dst, src); }
    GPUCC_HD void movzx_rr8(uint8_t dst, uint8_t src)  {
        if (src >= 4 || dst >= 8) rex_force(false, dst, 0, src);
        self().emit8(0x0F); self().emit8(0xB6); modrm(3, dst, src);
    }
    GPUCC_HD void movsx_rr16(uint8_t dst, uint8_t src) { rex(true, dst, 0, src); self().emit8(0x0F); self().emit8(0xBF); modrm(3, dst, src); }
    GPUCC_HD void movzx_rr16(uint8_t dst, uint8_t src) { rex(false, dst, 0, src); self().emit8(0x0F); self().emit8(0xB7); modrm(3, dst, src); }
    GPUCC_HD void movsxd_rr(uint8_t dst, uint8_t src)  { rex(true, dst, 0, src); self().emit8(0x63); modrm(3, dst, src); }

    // LEA
    GPUCC_HD void lea(uint8_t dst, uint8_t base, int32_t disp, uint32_t = 0) {
        rex(true, dst, 0, base); self().emit8(0x8D); emit_mem_disp(dst, base, disp);
    }
    GPUCC_HD void lea_sib(uint8_t dst, uint8_t base, uint8_t idx, uint8_t scale_shift, int32_t disp) {
        if (base == 255u) {
            rex(true, dst, idx, 0);
            self().emit8(0x8D);
            modrm(0, dst, 4);
            sib(scale_shift, idx, 5);
            emit32((uint32_t)disp);
        } else {
            rex(true, dst, idx, base);
            self().emit8(0x8D);
            if (disp == 0 && (base & 7) != 5) {
                modrm(0, dst, 4);
                sib(scale_shift, idx, base);
            } else if (disp >= -128 && disp <= 127) {
                modrm(1, dst, 4);
                sib(scale_shift, idx, base);
                self().emit8((uint8_t)(int8_t)disp);
            } else {
                modrm(2, dst, 4);
                sib(scale_shift, idx, base);
                emit32((uint32_t)disp);
            }
        }
    }

    // ---- Integer ALU (64-bit & 32-bit) ----
    GPUCC_HD void alu_rr64(uint8_t op, uint8_t dst, uint8_t src) { rex(true, src, 0, dst); self().emit8(op); modrm(3, src, dst); }
    GPUCC_HD void alu_rr32(uint8_t op, uint8_t dst, uint8_t src) { rex(false, src, 0, dst); self().emit8(op); modrm(3, src, dst); }
    GPUCC_HD void alu_ri64(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { self().emit8(0x83); modrm(3, ext, dst); self().emit8((uint8_t)(int8_t)imm); }
        else { self().emit8(0x81); modrm(3, ext, dst); emit32((uint32_t)imm); }
    }
    GPUCC_HD void alu_ri32(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(false, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { self().emit8(0x83); modrm(3, ext, dst); self().emit8((uint8_t)(int8_t)imm); }
        else { self().emit8(0x81); modrm(3, ext, dst); emit32((uint32_t)imm); }
    }

    GPUCC_HD void add_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x01, d, s); }
    GPUCC_HD void sub_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x29, d, s); }
    GPUCC_HD void and_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x21, d, s); }
    GPUCC_HD void or_rr64(uint8_t d, uint8_t s)   { alu_rr64(0x09, d, s); }
    GPUCC_HD void xor_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x31, d, s); }
    GPUCC_HD void cmp_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x39, d, s); }
    GPUCC_HD void test_rr64(uint8_t d, uint8_t s) { alu_rr64(0x85, d, s); }

    GPUCC_HD void add_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x01, d, s); }
    GPUCC_HD void sub_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x29, d, s); }
    GPUCC_HD void and_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x21, d, s); }
    GPUCC_HD void or_rr32(uint8_t d, uint8_t s)   { alu_rr32(0x09, d, s); }
    GPUCC_HD void xor_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x31, d, s); }
    GPUCC_HD void cmp_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x39, d, s); }
    GPUCC_HD void test_rr32(uint8_t d, uint8_t s) { alu_rr32(0x85, d, s); }

    GPUCC_HD void add_ri64(uint8_t d, int32_t imm) { alu_ri64(0, d, imm); }
    GPUCC_HD void or_ri64(uint8_t d, int32_t imm)  { alu_ri64(1, d, imm); }
    GPUCC_HD void and_ri64(uint8_t d, int32_t imm) { alu_ri64(4, d, imm); }
    GPUCC_HD void sub_ri64(uint8_t d, int32_t imm) { alu_ri64(5, d, imm); }
    GPUCC_HD void xor_ri64(uint8_t d, int32_t imm) { alu_ri64(6, d, imm); }
    GPUCC_HD void cmp_ri64(uint8_t d, int32_t imm) { alu_ri64(7, d, imm); }
    GPUCC_HD void add_ri32(uint8_t d, int32_t imm) { alu_ri32(0, d, imm); }
    GPUCC_HD void or_ri32(uint8_t d, int32_t imm)  { alu_ri32(1, d, imm); }
    GPUCC_HD void and_ri32(uint8_t d, int32_t imm) { alu_ri32(4, d, imm); }
    GPUCC_HD void sub_ri32(uint8_t d, int32_t imm) { alu_ri32(5, d, imm); }
    GPUCC_HD void xor_ri32(uint8_t d, int32_t imm) { alu_ri32(6, d, imm); }
    GPUCC_HD void cmp_ri32(uint8_t d, int32_t imm) { alu_ri32(7, d, imm); }

    GPUCC_HD void imul_rr64(uint8_t dst, uint8_t src) { rex(true, dst, 0, src); self().emit8(0x0F); self().emit8(0xAF); modrm(3, dst, src); }
    GPUCC_HD void imul_rr32(uint8_t dst, uint8_t src) { rex(false, dst, 0, src); self().emit8(0x0F); self().emit8(0xAF); modrm(3, dst, src); }
    GPUCC_HD void imul_rri64(uint8_t dst, uint8_t src, int32_t imm) {
        rex(true, dst, 0, src);
        if (imm >= -128 && imm <= 127) { self().emit8(0x6B); modrm(3, dst, src); self().emit8((uint8_t)(int8_t)imm); }
        else { self().emit8(0x69); modrm(3, dst, src); emit32((uint32_t)imm); }
    }
    GPUCC_HD void imul_rri32(uint8_t dst, uint8_t src, int32_t imm) {
        rex(false, dst, 0, src);
        if (imm >= -128 && imm <= 127) { self().emit8(0x6B); modrm(3, dst, src); self().emit8((uint8_t)(int8_t)imm); }
        else { self().emit8(0x69); modrm(3, dst, src); emit32((uint32_t)imm); }
    }

    GPUCC_HD void cqo() { self().emit8(0x48); self().emit8(0x99); }
    GPUCC_HD void cdq() { self().emit8(0x99); }
    GPUCC_HD void u1_64(uint8_t ext, uint8_t r) { rex(true, 0, 0, r); self().emit8(0xF7); modrm(3, ext, r); }
    GPUCC_HD void u1_32(uint8_t ext, uint8_t r) { rex(false, 0, 0, r); self().emit8(0xF7); modrm(3, ext, r); }
    GPUCC_HD void idiv64(uint8_t r) { u1_64(7, r); }
    GPUCC_HD void div64(uint8_t r)  { u1_64(6, r); }
    GPUCC_HD void imul64(uint8_t r) { u1_64(5, r); }
    GPUCC_HD void mul64(uint8_t r)  { u1_64(4, r); }
    GPUCC_HD void idiv32(uint8_t r) { u1_32(7, r); }
    GPUCC_HD void div32(uint8_t r)  { u1_32(6, r); }
    GPUCC_HD void neg64(uint8_t r)  { u1_64(3, r); }
    GPUCC_HD void not64(uint8_t r)  { u1_64(2, r); }
    GPUCC_HD void neg32(uint8_t r)  { u1_32(3, r); }
    GPUCC_HD void not32(uint8_t r)  { u1_32(2, r); }

    // Shifts & rotates
    GPUCC_HD void shift_cl64(uint8_t ext, uint8_t d) { rex(true, 0, 0, d); self().emit8(0xD3); modrm(3, ext, d); }
    GPUCC_HD void shift_cl32(uint8_t ext, uint8_t d) { rex(false, 0, 0, d); self().emit8(0xD3); modrm(3, ext, d); }
    GPUCC_HD void shift_i64(uint8_t ext, uint8_t d, uint8_t imm) { rex(true, 0, 0, d); self().emit8(0xC1); modrm(3, ext, d); self().emit8(imm); }
    GPUCC_HD void shift_i32(uint8_t ext, uint8_t d, uint8_t imm) { rex(false, 0, 0, d); self().emit8(0xC1); modrm(3, ext, d); self().emit8(imm); }
    GPUCC_HD void shl_cl64(uint8_t d) { shift_cl64(4, d); }
    GPUCC_HD void shr_cl64(uint8_t d) { shift_cl64(5, d); }
    GPUCC_HD void sar_cl64(uint8_t d) { shift_cl64(7, d); }
    GPUCC_HD void shl_cl32(uint8_t d) { shift_cl32(4, d); }
    GPUCC_HD void shr_cl32(uint8_t d) { shift_cl32(5, d); }
    GPUCC_HD void sar_cl32(uint8_t d) { shift_cl32(7, d); }
    GPUCC_HD void shl_i64(uint8_t d, uint8_t i) { shift_i64(4, d, i); }
    GPUCC_HD void shr_i64(uint8_t d, uint8_t i) { shift_i64(5, d, i); }
    GPUCC_HD void sar_i64(uint8_t d, uint8_t i) { shift_i64(7, d, i); }
    GPUCC_HD void shl_i32(uint8_t d, uint8_t i) { shift_i32(4, d, i); }
    GPUCC_HD void shr_i32(uint8_t d, uint8_t i) { shift_i32(5, d, i); }
    GPUCC_HD void sar_i32(uint8_t d, uint8_t i) { shift_i32(7, d, i); }
    GPUCC_HD void rol_i64(uint8_t d, uint8_t i) { shift_i64(0, d, i); }
    GPUCC_HD void ror_i64(uint8_t d, uint8_t i) { shift_i64(1, d, i); }
    GPUCC_HD void rol_i32(uint8_t d, uint8_t i) { shift_i32(0, d, i); }
    GPUCC_HD void ror_i32(uint8_t d, uint8_t i) { shift_i32(1, d, i); }
    GPUCC_HD void rol_cl64(uint8_t d) { shift_cl64(0, d); }
    GPUCC_HD void ror_cl64(uint8_t d) { shift_cl64(1, d); }
    GPUCC_HD void rol_cl32(uint8_t d) { shift_cl32(0, d); }
    GPUCC_HD void ror_cl32(uint8_t d) { shift_cl32(1, d); }

    GPUCC_HD void setcc(uint8_t cc, uint8_t dst) {
        if (dst >= 4) rex_force(false, 0, 0, dst);
        self().emit8(0x0F); self().emit8((uint8_t)(0x90 + cc)); modrm(3, 0, dst);
        movzx_rr8(dst, dst);
    }
    GPUCC_HD void cmovcc64(uint8_t cc, uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src);
        self().emit8(0x0F); self().emit8((uint8_t)(0x40 + (cc & 0x0Fu))); modrm(3, dst, src);
    }
    GPUCC_HD void cmovcc32(uint8_t cc, uint8_t dst, uint8_t src) {
        rex(false, dst, 0, src);
        self().emit8(0x0F); self().emit8((uint8_t)(0x40 + (cc & 0x0Fu))); modrm(3, dst, src);
    }

    GPUCC_HD void patch_branch(uint32_t disp_at, uint32_t target_pos) {
        int32_t rel = (int32_t)target_pos - (int32_t)(disp_at + 4);
        self().patch32(disp_at, (uint32_t)rel);
    }
    GPUCC_HD void call_r64(uint8_t r) { rex(false, 0, 0, r); self().emit8(0xFF); modrm(3, 2, r); }

    // Block memory copy / fill
    GPUCC_HD void rep_movsb() { self().emit8(0xF3); self().emit8(0xA4); }
    GPUCC_HD void rep_stosb() { self().emit8(0xF3); self().emit8(0xAA); }

    // Bit builtins
    GPUCC_HD void bswap32(uint8_t r) { rex(false, 0, 0, r); self().emit8(0x0F); self().emit8((uint8_t)(0xC8 + (r & 7))); }
    GPUCC_HD void bswap64(uint8_t r) { rex(true,  0, 0, r); self().emit8(0x0F); self().emit8((uint8_t)(0xC8 + (r & 7))); }
    GPUCC_HD void bsr32(uint8_t d, uint8_t s) { rex(false, d, 0, s); self().emit8(0x0F); self().emit8(0xBD); modrm(3, d, s); }
    GPUCC_HD void bsr64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); self().emit8(0x0F); self().emit8(0xBD); modrm(3, d, s); }
    GPUCC_HD void bsf32(uint8_t d, uint8_t s) { rex(false, d, 0, s); self().emit8(0x0F); self().emit8(0xBC); modrm(3, d, s); }
    GPUCC_HD void bsf64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); self().emit8(0x0F); self().emit8(0xBC); modrm(3, d, s); }
    GPUCC_HD void popcnt32(uint8_t d, uint8_t s) { self().emit8(0xF3); rex(false, d, 0, s); self().emit8(0x0F); self().emit8(0xB8); modrm(3, d, s); }
    GPUCC_HD void popcnt64(uint8_t d, uint8_t s) { self().emit8(0xF3); rex(true,  d, 0, s); self().emit8(0x0F); self().emit8(0xB8); modrm(3, d, s); }

    // ---- SSE2 Scalar Floating Point ----
    GPUCC_HD void sse_rr(uint8_t pfx, uint8_t op, uint8_t dst, uint8_t src) {
        if (pfx) self().emit8(pfx);
        rex(false, dst, 0, src); self().emit8(0x0F); self().emit8(op); modrm(3, dst, src);
    }
    GPUCC_HD void sse_xm(uint8_t pfx, uint8_t d, uint8_t b, int32_t disp) {
        self().emit8(pfx); rex(false, d, 0, b); self().emit8(0x0F); self().emit8(0x10); emit_mem_disp(d, b, disp);
    }
    GPUCC_HD void sse_mx(uint8_t pfx, uint8_t b, int32_t disp, uint8_t s) {
        self().emit8(pfx); rex(false, s, 0, b); self().emit8(0x0F); self().emit8(0x11); emit_mem_disp(s, b, disp);
    }
    GPUCC_HD void movsd_rr(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x10, d, s); }
    GPUCC_HD void movss_rr(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x10, d, s); }
    GPUCC_HD void movsd_xm(uint8_t d, uint8_t b, int32_t disp) { sse_xm(0xF2, d, b, disp); }
    GPUCC_HD void movsd_mx(uint8_t b, int32_t disp, uint8_t s) { sse_mx(0xF2, b, disp, s); }
    GPUCC_HD void movss_xm(uint8_t d, uint8_t b, int32_t disp) { sse_xm(0xF3, d, b, disp); }
    GPUCC_HD void movss_mx(uint8_t b, int32_t disp, uint8_t s) { sse_mx(0xF3, b, disp, s); }
    GPUCC_HD void movq_xr(uint8_t xd, uint8_t rs) { self().emit8(0x66); rex(true, xd, 0, rs); self().emit8(0x0F); self().emit8(0x6E); modrm(3, xd, rs); }
    GPUCC_HD void movq_rx(uint8_t rd, uint8_t xs) { self().emit8(0x66); rex(true, xs, 0, rd); self().emit8(0x0F); self().emit8(0x7E); modrm(3, xs, rd); }
    GPUCC_HD void movd_xr(uint8_t xd, uint8_t rs) { self().emit8(0x66); rex(false, xd, 0, rs); self().emit8(0x0F); self().emit8(0x6E); modrm(3, xd, rs); }
    GPUCC_HD void movd_rx(uint8_t rd, uint8_t xs) { self().emit8(0x66); rex(false, xs, 0, rd); self().emit8(0x0F); self().emit8(0x7E); modrm(3, xs, rd); }
    GPUCC_HD void addsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x58, d, s); }
    GPUCC_HD void subsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5C, d, s); }
    GPUCC_HD void mulsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x59, d, s); }
    GPUCC_HD void divsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5E, d, s); }
    GPUCC_HD void addss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x58, d, s); }
    GPUCC_HD void subss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5C, d, s); }
    GPUCC_HD void mulss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x59, d, s); }
    GPUCC_HD void divss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5E, d, s); }
    GPUCC_HD void ucomisd(uint8_t d, uint8_t s) { sse_rr(0x66, 0x2E, d, s); }
    GPUCC_HD void ucomiss(uint8_t d, uint8_t s) { sse_rr(0x00, 0x2E, d, s); }
    GPUCC_HD void pxor_xx(uint8_t d, uint8_t s) { sse_rr(0x66, 0xEF, d, s); }
    GPUCC_HD void cvtss2sd(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5A, d, s); }
    GPUCC_HD void cvtsd2ss(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5A, d, s); }
    GPUCC_HD void cvtsi2sd64(uint8_t xd, uint8_t rs) { self().emit8(0xF2); rex(true, xd, 0, rs); self().emit8(0x0F); self().emit8(0x2A); modrm(3, xd, rs); }
    GPUCC_HD void cvtsi2ss64(uint8_t xd, uint8_t rs) { self().emit8(0xF3); rex(true, xd, 0, rs); self().emit8(0x0F); self().emit8(0x2A); modrm(3, xd, rs); }
    GPUCC_HD void cvttsd2si64(uint8_t rd, uint8_t xs) { self().emit8(0xF2); rex(true, rd, 0, xs); self().emit8(0x0F); self().emit8(0x2C); modrm(3, rd, xs); }
    GPUCC_HD void cvttss2si64(uint8_t rd, uint8_t xs) { self().emit8(0xF3); rex(true, rd, 0, xs); self().emit8(0x0F); self().emit8(0x2C); modrm(3, rd, xs); }

    // ---- Hardware Atomics (x86-64 LOCK / MFENCE / XCHG) ----
    GPUCC_HD void mfence() { self().emit8(0x0F); self().emit8(0xAE); self().emit8(0xF0); }
    GPUCC_HD void xchg_mr(uint8_t width, uint8_t base, int32_t disp, uint8_t reg) {
        if (width == 2) self().emit8(0x66);
        if (width == 8) rex(true, reg, 0, base);
        else if (width == 1 && (reg >= 4 || base >= 8)) rex_force(false, reg, 0, base);
        else rex(false, reg, 0, base);
        self().emit8(width == 1 ? 0x86 : 0x87);
        emit_mem_disp(reg, base, disp);
    }
    GPUCC_HD void lock_xadd_mr(uint8_t width, uint8_t base, int32_t disp, uint8_t reg) {
        if (width == 2) self().emit8(0x66);
        self().emit8(0xF0); // LOCK prefix
        if (width == 8) rex(true, reg, 0, base);
        else if (width == 1 && (reg >= 4 || base >= 8)) rex_force(false, reg, 0, base);
        else rex(false, reg, 0, base);
        self().emit8(0x0F);
        self().emit8(width == 1 ? 0xC0 : 0xC1);
        emit_mem_disp(reg, base, disp);
    }
    GPUCC_HD void lock_cmpxchg_mr(uint8_t width, uint8_t base, int32_t disp, uint8_t reg) {
        if (width == 2) self().emit8(0x66);
        self().emit8(0xF0); // LOCK prefix
        if (width == 8) rex(true, reg, 0, base);
        else if (width == 1 && (reg >= 4 || base >= 8)) rex_force(false, reg, 0, base);
        else rex(false, reg, 0, base);
        self().emit8(0x0F);
        self().emit8(width == 1 ? 0xB0 : 0xB1);
        emit_mem_disp(reg, base, disp);
    }

    GPUCC_HD void raw_bytes(const uint8_t* b, uint8_t n) {
        for (uint8_t i = 0; i < n; i++) self().emit8(b[i]);
    }

    // ---- Shared SIB memory addressing helper ----
    GPUCC_HD void emit_mem_sib(uint8_t reg_field, uint8_t base, uint8_t idx, uint8_t scale_shift, int32_t disp) {
        if (base == 255u) {
            modrm(0, reg_field, 4);
            sib(scale_shift, idx, 5);
            emit32((uint32_t)disp);
        } else if (disp == 0 && (base & 7) != 5) {
            modrm(0, reg_field, 4);
            sib(scale_shift, idx, base);
        } else if (disp >= -128 && disp <= 127) {
            modrm(1, reg_field, 4);
            sib(scale_shift, idx, base);
            self().emit8((uint8_t)(int8_t)disp);
        } else {
            modrm(2, reg_field, 4);
            sib(scale_shift, idx, base);
            emit32((uint32_t)disp);
        }
    }

    // ---- 256-bit AVX2 + FMA3 VEX Encoder (canonical 2-byte 0xC5 / 3-byte 0xC4) ----
    // mmmmm: 1=0F, 2=0F38, 3=0F3A; pp: 0=none, 1=66, 2=F3, 3=F2
    GPUCC_HD void vex(uint8_t mmmmm, uint8_t pp, bool L, bool W, uint8_t vvvv, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t rb = (r >> 3) & 1u;
        uint8_t xb = (x >> 3) & 1u;
        uint8_t bb = (b >> 3) & 1u;
        if (mmmmm == 1u && !W && xb == 0u && bb == 0u) {
            self().emit8(0xC5u);
            self().emit8((uint8_t)(((rb ^ 1u) << 7) | (((~vvvv) & 0xFu) << 3) | ((L ? 1u : 0u) << 2) | (pp & 3u)));
        } else {
            self().emit8(0xC4u);
            self().emit8((uint8_t)(((rb ^ 1u) << 7) | ((xb ^ 1u) << 6) | ((bb ^ 1u) << 5) | (mmmmm & 0x1Fu)));
            self().emit8((uint8_t)(((W ? 1u : 0u) << 7) | (((~vvvv) & 0xFu) << 3) | ((L ? 1u : 0u) << 2) | (pp & 3u)));
        }
    }

    GPUCC_HD void emit_vex_rr(uint8_t mmmmm, uint8_t pp, bool L, bool W, uint8_t op, uint8_t dst, uint8_t src1, uint8_t src2) {
        vex(mmmmm, pp, L, W, src1, dst, 0u, src2);
        self().emit8(op);
        modrm(3, dst, src2);
    }

    GPUCC_HD void emit_vex_mem(uint8_t mmmmm, uint8_t pp, bool L, bool W, uint8_t op, uint8_t vreg,
                               uint8_t base, uint32_t mem_aux, int32_t disp) {
        bool has_sib = (mem_aux & 0x8000u) != 0u;
        uint8_t idx = has_sib ? (uint8_t)(mem_aux & 0xFFu) : 0u;
        uint8_t sc  = has_sib ? (uint8_t)((mem_aux >> 8) & 3u) : 0u;
        uint8_t b_r = (base == 255u) ? 0u : base;
        vex(mmmmm, pp, L, W, 0u, vreg, idx, b_r);
        self().emit8(op);
        if (has_sib) emit_mem_sib(vreg, base, idx, sc, disp);
        else emit_mem_disp(vreg, base, disp);
    }

    GPUCC_HD void vzeroupper() { self().emit8(0xC5u); self().emit8(0xF8u); self().emit8(0x77u); }

    GPUCC_HD void vmovupd_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(1u, 1u, (aux & 0x10000u) == 0u, false, 0x10u, d, b, aux, disp);
    }
    GPUCC_HD void vmovupd_my(uint8_t b, int32_t disp, uint8_t s, uint32_t aux = 0u) {
        emit_vex_mem(1u, 1u, (aux & 0x10000u) == 0u, false, 0x11u, s, b, aux, disp);
    }
    GPUCC_HD void vmovups_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(1u, 0u, (aux & 0x10000u) == 0u, false, 0x10u, d, b, aux, disp);
    }
    GPUCC_HD void vmovups_my(uint8_t b, int32_t disp, uint8_t s, uint32_t aux = 0u) {
        emit_vex_mem(1u, 0u, (aux & 0x10000u) == 0u, false, 0x11u, s, b, aux, disp);
    }
    GPUCC_HD void vmovdqu_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(1u, 2u, (aux & 0x10000u) == 0u, false, 0x6Fu, d, b, aux, disp);
    }
    GPUCC_HD void vmovdqu_my(uint8_t b, int32_t disp, uint8_t s, uint32_t aux = 0u) {
        emit_vex_mem(1u, 2u, (aux & 0x10000u) == 0u, false, 0x7Fu, s, b, aux, disp);
    }
    GPUCC_HD void vmovsd_xm(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(1u, 3u, false, false, 0x10u, d, b, aux, disp);
    }
    GPUCC_HD void vmovsd_mx(uint8_t b, int32_t disp, uint8_t s, uint32_t aux = 0u) {
        emit_vex_mem(1u, 3u, false, false, 0x11u, s, b, aux, disp);
    }
    GPUCC_HD void vmovapd_rr(uint8_t d, uint8_t s, bool L = true) {
        if (s >= 8u && d < 8u) emit_vex_rr(1u, 1u, L, false, 0x29u, s, 0u, d);
        else emit_vex_rr(1u, 1u, L, false, 0x28u, d, 0u, s);
    }

    GPUCC_HD void vbroadcastsd_yr(uint8_t d, uint8_t s) { emit_vex_rr(2u, 1u, true, false, 0x19u, d, 0u, s); }
    GPUCC_HD void vbroadcastsd_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, true, false, 0x19u, d, b, aux, disp);
    }
    GPUCC_HD void vbroadcastss_yr(uint8_t d, uint8_t s, bool L = true) { emit_vex_rr(2u, 1u, L, false, 0x18u, d, 0u, s); }
    GPUCC_HD void vbroadcastss_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x18u, d, b, aux, disp);
    }
    GPUCC_HD void vpbroadcastd_yr(uint8_t d, uint8_t s, bool L = true) { emit_vex_rr(2u, 1u, L, false, 0x58u, d, 0u, s); }
    GPUCC_HD void vpbroadcastd_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x58u, d, b, aux, disp);
    }
    GPUCC_HD void vpbroadcastq_yr(uint8_t d, uint8_t s, bool L = true) { emit_vex_rr(2u, 1u, L, false, 0x59u, d, 0u, s); }
    GPUCC_HD void vpbroadcastq_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x59u, d, b, aux, disp);
    }

    GPUCC_HD void vaddpd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 1u, L, false, 0x58u, d, s1, s2); }
    GPUCC_HD void vsubpd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 1u, L, false, 0x5Cu, d, s1, s2); }
    GPUCC_HD void vmulpd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 1u, L, false, 0x59u, d, s1, s2); }
    GPUCC_HD void vdivpd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 1u, L, false, 0x5Eu, d, s1, s2); }
    GPUCC_HD void vaddps(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 0u, L, false, 0x58u, d, s1, s2); }
    GPUCC_HD void vsubps(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 0u, L, false, 0x5Cu, d, s1, s2); }
    GPUCC_HD void vmulps(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 0u, L, false, 0x59u, d, s1, s2); }
    GPUCC_HD void vdivps(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 0u, L, false, 0x5Eu, d, s1, s2); }
    GPUCC_HD void vsqrtpd(uint8_t d, uint8_t s, bool L = true)             { emit_vex_rr(1u, 1u, L, false, 0x51u, d, 0u, s); }
    GPUCC_HD void vsqrtps(uint8_t d, uint8_t s, bool L = true)             { emit_vex_rr(1u, 0u, L, false, 0x51u, d, 0u, s); }

    GPUCC_HD void vfmadd231pd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(2u, 1u, L, true,  0xB8u, d, s1, s2); }
    GPUCC_HD void vfmadd213pd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(2u, 1u, L, true,  0xA8u, d, s1, s2); }
    GPUCC_HD void vfmsub231pd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(2u, 1u, L, true,  0xBAu, d, s1, s2); }
    GPUCC_HD void vfnmadd231pd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true){ emit_vex_rr(2u, 1u, L, true,  0xBCu, d, s1, s2); }
    GPUCC_HD void vfmadd231ps(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(2u, 1u, L, false, 0xB8u, d, s1, s2); }
    GPUCC_HD void vfmadd213ps(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(2u, 1u, L, false, 0xA8u, d, s1, s2); }
    GPUCC_HD void vfmadd231sd(uint8_t d, uint8_t s1, uint8_t s2)                { emit_vex_rr(2u, 1u, false, true,  0xB9u, d, s1, s2); }
    GPUCC_HD void vfmadd231ss(uint8_t d, uint8_t s1, uint8_t s2)                { emit_vex_rr(2u, 1u, false, false, 0xB9u, d, s1, s2); }

    GPUCC_HD void vpaddd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)   { emit_vex_rr(1u, 1u, L, false, 0xFEu, d, s1, s2); }
    GPUCC_HD void vpsubd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)   { emit_vex_rr(1u, 1u, L, false, 0xFAu, d, s1, s2); }
    GPUCC_HD void vpmulld(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)  { emit_vex_rr(2u, 1u, L, false, 0x40u, d, s1, s2); }
    GPUCC_HD void vpaddq(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)   { emit_vex_rr(1u, 1u, L, false, 0xD4u, d, s1, s2); }
    GPUCC_HD void vpsubq(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)   { emit_vex_rr(1u, 1u, L, false, 0xFBu, d, s1, s2); }
    GPUCC_HD void vpmuludq(uint8_t d, uint8_t s1, uint8_t s2, bool L = true) { emit_vex_rr(1u, 1u, L, false, 0xF4u, d, s1, s2); }
    GPUCC_HD void vpaddb(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)   { emit_vex_rr(1u, 1u, L, false, 0xFCu, d, s1, s2); }
    GPUCC_HD void vpaddw(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)   { emit_vex_rr(1u, 1u, L, false, 0xFDu, d, s1, s2); }
    GPUCC_HD void vpand(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(1u, 1u, L, false, 0xDBu, d, s1, s2); }
    GPUCC_HD void vpor(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)     { emit_vex_rr(1u, 1u, L, false, 0xEBu, d, s1, s2); }
    GPUCC_HD void vpxor(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(1u, 1u, L, false, 0xEFu, d, s1, s2); }

    GPUCC_HD void emit_vex_shift_i(uint8_t op, uint8_t ext, uint8_t d, uint8_t s, uint8_t imm8, bool L = true) {
        vex(1u, 1u, L, false, d, 0u, 0u, s);
        self().emit8(op);
        modrm(3, ext, s);
        self().emit8(imm8);
    }
    GPUCC_HD void vpslld_i(uint8_t d, uint8_t s, uint8_t imm8, bool L = true)  { emit_vex_shift_i(0x72u, 6u, d, s, imm8, L); }
    GPUCC_HD void vpsrld_i(uint8_t d, uint8_t s, uint8_t imm8, bool L = true)  { emit_vex_shift_i(0x72u, 2u, d, s, imm8, L); }
    GPUCC_HD void vpsrad_i(uint8_t d, uint8_t s, uint8_t imm8, bool L = true)  { emit_vex_shift_i(0x72u, 4u, d, s, imm8, L); }
    GPUCC_HD void vpsllq_i(uint8_t d, uint8_t s, uint8_t imm8, bool L = true)  { emit_vex_shift_i(0x73u, 6u, d, s, imm8, L); }
    GPUCC_HD void vpsrlq_i(uint8_t d, uint8_t s, uint8_t imm8, bool L = true)  { emit_vex_shift_i(0x73u, 2u, d, s, imm8, L); }
    GPUCC_HD void vpsrldq_i(uint8_t d, uint8_t s, uint8_t imm8, bool L = true) { emit_vex_shift_i(0x73u, 3u, d, s, imm8, L); }

    GPUCC_HD void vextractf128(uint8_t d_xmm, uint8_t s_ymm, uint8_t imm8) {
        vex(3u, 1u, true, false, 0u, s_ymm, 0u, d_xmm);
        self().emit8(0x19u);
        modrm(3, s_ymm, d_xmm);
        self().emit8(imm8);
    }
    GPUCC_HD void vextracti128(uint8_t d_xmm, uint8_t s_ymm, uint8_t imm8) {
        vex(3u, 1u, true, false, 0u, s_ymm, 0u, d_xmm);
        self().emit8(0x39u);
        modrm(3, s_ymm, d_xmm);
        self().emit8(imm8);
    }
    GPUCC_HD void vhaddpd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(1u, 1u, L, false, 0x7Cu, d, s1, s2); }
    GPUCC_HD void vphaddd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(2u, 1u, L, false, 0x02u, d, s1, s2); }
    GPUCC_HD void vpermpd_i(uint8_t d, uint8_t s, uint8_t imm8) {
        vex(3u, 1u, true, true, 0u, d, 0u, s);
        self().emit8(0x01u);
        modrm(3, d, s);
        self().emit8(imm8);
    }
    GPUCC_HD void vpunpcklqdq(uint8_t d, uint8_t s1, uint8_t s2, bool L = true){ emit_vex_rr(1u, 1u, L, false, 0x6Cu, d, s1, s2); }
    GPUCC_HD void vpunpckhqdq(uint8_t d, uint8_t s1, uint8_t s2, bool L = true){ emit_vex_rr(1u, 1u, L, false, 0x6Du, d, s1, s2); }
    GPUCC_HD void vcvtdq2pd(uint8_t d, uint8_t s, bool L = true)               { emit_vex_rr(1u, 2u, L, false, 0xE6u, d, 0u, s); }
    GPUCC_HD void vcvttpd2dq(uint8_t d, uint8_t s, bool L = true)              { emit_vex_rr(1u, 1u, L, false, 0xE6u, d, 0u, s); }

    // ---- Post-RA AVX2 Widening / Clamping / Packing / Byte-Word / Pure-VEX Scalar ----
    GPUCC_HD void vmovd_xr(uint8_t xd, uint8_t rs) { emit_vex_rr(1u, 1u, false, false, 0x6Eu, xd, 0u, rs); }
    GPUCC_HD void vmovq_xr(uint8_t xd, uint8_t rs) { emit_vex_rr(1u, 1u, false, true,  0x6Eu, xd, 0u, rs); }
    GPUCC_HD void vmovd_rx(uint8_t rd, uint8_t xs) { emit_vex_rr(1u, 1u, false, false, 0x7Eu, xs, 0u, rd); }
    GPUCC_HD void vmovq_rx(uint8_t rd, uint8_t xs) { emit_vex_rr(1u, 1u, false, true,  0x7Eu, xs, 0u, rd); }
    GPUCC_HD void vmovq_mx(uint8_t b, int32_t disp, uint8_t s, uint32_t aux = 0u) {
        emit_vex_mem(1u, 1u, false, false, 0xD6u, s, b, aux, disp);
    }
    GPUCC_HD void vmovd_mx(uint8_t b, int32_t disp, uint8_t s, uint32_t aux = 0u) {
        emit_vex_mem(1u, 1u, false, false, 0x7Eu, s, b, aux, disp);
    }
    GPUCC_HD void vpmovzxbd_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x31u, d, b, aux, disp);
    }
    GPUCC_HD void vpmovsxbd_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x21u, d, b, aux, disp);
    }
    GPUCC_HD void vpmovzxwd_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x33u, d, b, aux, disp);
    }
    GPUCC_HD void vpmovsxwd_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x23u, d, b, aux, disp);
    }
    GPUCC_HD void vpmovzxbw_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x30u, d, b, aux, disp);
    }
    GPUCC_HD void vpmovsxbw_ym(uint8_t d, uint8_t b, int32_t disp, uint32_t aux = 0u) {
        emit_vex_mem(2u, 1u, (aux & 0x10000u) == 0u, false, 0x20u, d, b, aux, disp);
    }
    GPUCC_HD void vpackusdw(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)  { emit_vex_rr(2u, 1u, L, false, 0x2Bu, d, s1, s2); }
    GPUCC_HD void vpackssdw(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)  { emit_vex_rr(1u, 1u, L, false, 0x6Bu, d, s1, s2); }
    GPUCC_HD void vpackuswb(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)  { emit_vex_rr(1u, 1u, L, false, 0x67u, d, s1, s2); }
    GPUCC_HD void vpmaxsd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(2u, 1u, L, false, 0x3Du, d, s1, s2); }
    GPUCC_HD void vpminsd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(2u, 1u, L, false, 0x39u, d, s1, s2); }
    GPUCC_HD void vpmaxud(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(2u, 1u, L, false, 0x3Fu, d, s1, s2); }
    GPUCC_HD void vpminud(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(2u, 1u, L, false, 0x3Bu, d, s1, s2); }
    GPUCC_HD void vpabsd(uint8_t d, uint8_t s, bool L = true)                  { emit_vex_rr(2u, 1u, L, false, 0x1Eu, d, 0u, s); }
    GPUCC_HD void vpsubb(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)     { emit_vex_rr(1u, 1u, L, false, 0xF8u, d, s1, s2); }
    GPUCC_HD void vpsubw(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)     { emit_vex_rr(1u, 1u, L, false, 0xF9u, d, s1, s2); }
    GPUCC_HD void vpsubusw(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)   { emit_vex_rr(1u, 1u, L, false, 0xD9u, d, s1, s2); }
    GPUCC_HD void vpandn(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)     { emit_vex_rr(1u, 1u, L, false, 0xDFu, d, s1, s2); }
    GPUCC_HD void vpmaddwd(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)   { emit_vex_rr(1u, 1u, L, false, 0xF5u, d, s1, s2); }
    GPUCC_HD void vpbroadcastb_yr(uint8_t d, uint8_t s, bool L = true)         { emit_vex_rr(2u, 1u, L, false, 0x78u, d, 0u, s); }
    GPUCC_HD void vpbroadcastw_yr(uint8_t d, uint8_t s, bool L = true)         { emit_vex_rr(2u, 1u, L, false, 0x79u, d, 0u, s); }
    GPUCC_HD void vpshufb(uint8_t d, uint8_t s1, uint8_t s2, bool L = true)    { emit_vex_rr(2u, 1u, L, false, 0x00u, d, s1, s2); }
    GPUCC_HD void vpshufd_i(uint8_t d, uint8_t s, uint8_t imm8, bool L = true) {
        vex(1u, 1u, L, false, 0u, d, 0u, s);
        self().emit8(0x70u);
        modrm(3, d, s);
        self().emit8(imm8);
    }
    GPUCC_HD void vpermq_i(uint8_t d, uint8_t s, uint8_t imm8) {
        vex(3u, 1u, true, true, 0u, d, 0u, s);
        self().emit8(0x00u);
        modrm(3, d, s);
        self().emit8(imm8);
    }
    GPUCC_HD void vaddsd(uint8_t d, uint8_t s1, uint8_t s2) { emit_vex_rr(1u, 3u, false, false, 0x58u, d, s1, s2); }
    GPUCC_HD void vmulsd(uint8_t d, uint8_t s1, uint8_t s2) { emit_vex_rr(1u, 3u, false, false, 0x59u, d, s1, s2); }

    // ---- In-.text PIC-safe Jump-Table Dispatch (zero relocations) ----
    // Emits: lea base, [rip + disp32(0)]; movsxd idx, [base + idx*4]; add base, idx; jmp *base
    GPUCC_HD void jtable_jmp(uint8_t base, uint8_t idx) {
        rex(true, base, 0u, 0u); self().emit8(0x8Du); modrm(0, base, 5); emit32(0u);
        rex(true, idx, idx, base); self().emit8(0x63u); emit_mem_sib(idx, base, idx, 2u, 0);
        add_rr64(base, idx);
        if (base >= 8u) self().emit8(0x41u);
        self().emit8(0xFFu); modrm(3, 4, base);
    }
};
