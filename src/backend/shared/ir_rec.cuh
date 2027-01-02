#pragma once
#include "core/dbg_ir.hpp"
#include "core/dev_utils.cuh"
#include "core/ir_op.hpp"
#include "core/x86_defs.hpp"

// ============================================================
// X64IrRec: Drop-in Device IR Recorder for Arch D ParseIR
// ============================================================
struct X64IrRec {
    IrOp*     ops                  = nullptr;
    uint32_t  pos                  = 0u;        // current IR instruction count
    uint32_t  cap                  = 0u;
    uint32_t  num_relocs           = 0u;        // unused in IR stage (relocs emitted in Kernel D3)
    bool      overflow             = false;
    uint8_t   next_seg             = 0u;        // 0=none, 1=%gs:, 2=%fs: (applied to next emitted IrOp)
    uint32_t* loc_ops              = nullptr;   // optional sidecar [cap] tagged pp_off (NULL when -g off)
    uint32_t  cur_loc              = 0u;        // current statement tagged pp_off
    uint8_t   pending_prologue_end = 0u;        // 1 = stamp DBG_LOC_PROLOGUE_END on next non-NOP IrOp

    __device__ __forceinline__ void set_next_seg(uint8_t seg) { next_seg = seg; }
    __device__ __forceinline__ void set_loc(uint32_t tagged_off) {
        if (loc_ops && tagged_off != 0u) cur_loc = tagged_off & ~DBG_LOC_PROLOGUE_END;
    }
    __device__ __forceinline__ void mark_prologue_end() {
        if (loc_ops) pending_prologue_end = 1u;
    }

    __device__ __forceinline__ uint32_t emit_ir(uint8_t op, uint8_t r1 = 0, uint8_t r2 = 0, uint64_t imm = 0, uint32_t aux = 0) {
        uint32_t idx = pos;
        uint8_t fl = (uint8_t)((next_seg & 3u) << 4);
        next_seg = 0;
        if (pos < cap) {
            uint64_t lo = (uint64_t)op | ((uint64_t)r1 << 8) | ((uint64_t)r2 << 16) |
                          ((uint64_t)fl << 24) | ((uint64_t)aux << 32);
            reinterpret_cast<ulonglong2*>(ops)[pos] = make_ulonglong2(lo, imm);
            if (loc_ops) {
                uint32_t lv = cur_loc;
                if (pending_prologue_end && lv != 0u && op != IR_NOP) {
                    lv |= DBG_LOC_PROLOGUE_END;
                    pending_prologue_end = 0u;
                }
                loc_ops[pos] = lv;
            }
        } else {
            overflow = true;
        }
        pos++;
        return idx;
    }

    // Special raw-byte hooks used only by prologue `sub rsp, imm32` in compile_function():
    __device__ __forceinline__ void emit8(uint8_t) {}
    __device__ __forceinline__ void rex(bool, uint8_t, uint8_t, uint8_t) {}
    __device__ __forceinline__ void modrm(uint8_t, uint8_t, uint8_t) {}
    __device__ __forceinline__ void emit32(uint32_t imm) { emit_ir(IR_PROLOGUE_SUB_RSP, RSP, 0, imm); }
    __device__ __forceinline__ void patch32(uint32_t at, uint32_t v) {
        if (at < cap) ops[at].imm = v;
    }
    __device__ __forceinline__ bool try_get_single_imm(uint32_t start_pos, int64_t& out_val) const {
        if (!overflow && pos == start_pos + 1u && start_pos < cap) {
            const IrOp& o = ops[start_pos];
            if ((o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) && o.r1 == RAX) {
                out_val = (int64_t)o.imm;
                return true;
            }
        }
        return false;
    }
    __device__ __forceinline__ bool try_pop_rax_load(uint32_t start_pos) {
        if (!overflow && pos > start_pos && pos <= cap) {
            const IrOp& o = ops[pos - 1u];
            if (((o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM ||
                  o.op == IR_MOVSX_RM8 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM16 || o.op == IR_MOVZX_RM16) &&
                 o.r1 == RAX && o.r2 == RAX && o.imm == 0) ||
                ((o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) &&
                 o.r1 == XMM0 && o.r2 == RAX && o.imm == 0)) {
                pos--;
                return true;
            }
        }
        return false;
    }

    __device__ __forceinline__ void nop()   { emit_ir(IR_NOP); }
    __device__ __forceinline__ void ud2()   { emit_ir(IR_UD2); }
    __device__ __forceinline__ void asm_barrier() { emit_ir(IR_ASM_BARRIER); }
    __device__ __forceinline__ void inline_asm(uint32_t off, uint32_t len) {
        emit_ir(IR_INLINE_ASM, 0, 0, ((uint64_t)len << 32) | (uint64_t)off);
    }
    __device__ __forceinline__ void clabel(uint32_t off, uint32_t len, uint32_t inline_id = 0) {
        emit_ir(IR_CLABEL, 0, 0, ((uint64_t)len << 32) | (uint64_t)off, inline_id);
    }
    __device__ __forceinline__ void ret()   { emit_ir(IR_RET); }
    __device__ __forceinline__ void leave() { emit_ir(IR_LEAVE); }
    __device__ __forceinline__ void push(uint8_t r) { emit_ir(IR_PUSH, r); }
    __device__ __forceinline__ void pop(uint8_t r)  { emit_ir(IR_POP, r); }

    __device__ __forceinline__ void mov_rr64(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR64, d, s); }
    __device__ __forceinline__ void mov_rr32(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR32, d, s); }
    __device__ __forceinline__ void mov_ri64(uint8_t d, uint64_t imm) { emit_ir(IR_MOV_RI64, d, 0, imm); }
    __device__ __forceinline__ void mov_ri32(uint8_t d, uint32_t imm) { emit_ir(IR_MOV_RI32, d, 0, imm); }

    __device__ __forceinline__ void mov_rm64(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM64, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_rm32(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM32, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsxd_rm(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSXD_RM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSX_RM8, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movzx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVZX_RM8, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSX_RM16, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movzx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVZX_RM16, d, b, (uint64_t)(int64_t)disp); }

    __device__ __forceinline__ void mov_mr64(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR64, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr32(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR32, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr16(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR16, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr8(uint8_t b, int32_t disp, uint8_t s)  { emit_ir(IR_MOV_MR8,  b, s, (uint64_t)(int64_t)disp); }

    __device__ __forceinline__ void movsx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSX_RR8, d, s); }
    __device__ __forceinline__ void movzx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVZX_RR8, d, s); }
    __device__ __forceinline__ void movsx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVSX_RR16, d, s); }
    __device__ __forceinline__ void movzx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVZX_RR16, d, s); }
    __device__ __forceinline__ void movsxd_rr(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSXD_RR, d, s); }

    __device__ __forceinline__ void lea(uint8_t d, uint8_t b, int32_t disp, uint32_t obj_sz = 0) {
        emit_ir(IR_LEA, d, b, (b == 255u) ? (uint64_t)(uint32_t)disp : (uint64_t)(int64_t)disp, obj_sz);
    }
    __device__ __forceinline__ void lea_sib(uint8_t d, uint8_t base, uint8_t idx, uint8_t scale_shift, int32_t disp) {
        emit_ir(IR_LEA_SIB, d, base, (uint64_t)(int64_t)disp, ((uint32_t)scale_shift << 8) | (uint32_t)idx);
    }
    __device__ __forceinline__ void lea_rip_reloc(uint8_t d, uint32_t tid, int32_t addend, uint8_t tkind) {
        emit_ir(IR_LEA_RIP_RELOC, d, tkind, tid, (uint32_t)addend);
    }
    __device__ __forceinline__ void mov_rip_got(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_RIP_GOT, d, 0, sym_id); }
    __device__ __forceinline__ void mov_sym_32s(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_SYM_32S, d, 0, sym_id); }

    __device__ __forceinline__ void add_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR64, d, s); }
    __device__ __forceinline__ void sub_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR64, d, s); }
    __device__ __forceinline__ void and_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR64, d, s); }
    __device__ __forceinline__ void or_rr64(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR64, d, s); }
    __device__ __forceinline__ void xor_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR64, d, s); }
    __device__ __forceinline__ void cmp_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR64, d, s); }
    __device__ __forceinline__ void test_rr64(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR64, d, s); }

    __device__ __forceinline__ void add_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR32, d, s); }
    __device__ __forceinline__ void sub_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR32, d, s); }
    __device__ __forceinline__ void and_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR32, d, s); }
    __device__ __forceinline__ void or_rr32(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR32, d, s); }
    __device__ __forceinline__ void xor_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR32, d, s); }
    __device__ __forceinline__ void cmp_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR32, d, s); }
    __device__ __forceinline__ void test_rr32(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR32, d, s); }

    __device__ __forceinline__ void add_ri64(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void or_ri64(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI64,  d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void and_ri64(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void sub_ri64(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void xor_ri64(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void cmp_ri64(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void add_ri32(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void or_ri32(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI32,  d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void and_ri32(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void sub_ri32(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void xor_ri32(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void cmp_ri32(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI32, d, 0, (uint64_t)(int64_t)imm); }

    __device__ __forceinline__ void imul_rr64(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR64, d, s); }
    __device__ __forceinline__ void imul_rr32(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR32, d, s); }
    __device__ __forceinline__ void imul_rri64(uint8_t d, uint8_t s, int32_t imm) { emit_ir(IR_IMUL_RRI64, d, s, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void imul_rri32(uint8_t d, uint8_t s, int32_t imm) { emit_ir(IR_IMUL_RRI32, d, s, (uint64_t)(int64_t)imm); }

    __device__ __forceinline__ void cqo() { emit_ir(IR_CQO); }
    __device__ __forceinline__ void cdq() { emit_ir(IR_CDQ); }
    __device__ __forceinline__ void idiv64(uint8_t r) { emit_ir(IR_IDIV64, r); }
    __device__ __forceinline__ void div64(uint8_t r)  { emit_ir(IR_DIV64, r); }
    __device__ __forceinline__ void imul64(uint8_t r) { emit_ir(IR_IMUL64, r); }
    __device__ __forceinline__ void mul64(uint8_t r)  { emit_ir(IR_MUL64, r); }
    __device__ __forceinline__ void idiv32(uint8_t r) { emit_ir(IR_IDIV32, r); }
    __device__ __forceinline__ void div32(uint8_t r)  { emit_ir(IR_DIV32, r); }
    __device__ __forceinline__ void neg64(uint8_t r)  { emit_ir(IR_NEG64, r); }
    __device__ __forceinline__ void not64(uint8_t r)  { emit_ir(IR_NOT64, r); }
    __device__ __forceinline__ void neg32(uint8_t r)  { emit_ir(IR_NEG32, r); }
    __device__ __forceinline__ void not32(uint8_t r)  { emit_ir(IR_NOT32, r); }

    __device__ __forceinline__ void shl_cl64(uint8_t d) { emit_ir(IR_SHL_CL64, d); }
    __device__ __forceinline__ void shr_cl64(uint8_t d) { emit_ir(IR_SHR_CL64, d); }
    __device__ __forceinline__ void sar_cl64(uint8_t d) { emit_ir(IR_SAR_CL64, d); }
    __device__ __forceinline__ void shl_cl32(uint8_t d) { emit_ir(IR_SHL_CL32, d); }
    __device__ __forceinline__ void shr_cl32(uint8_t d) { emit_ir(IR_SHR_CL32, d); }
    __device__ __forceinline__ void sar_cl32(uint8_t d) { emit_ir(IR_SAR_CL32, d); }
    __device__ __forceinline__ void shl_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHL_I64, d, i); }
    __device__ __forceinline__ void shr_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHR_I64, d, i); }
    __device__ __forceinline__ void sar_i64(uint8_t d, uint8_t i) { emit_ir(IR_SAR_I64, d, i); }
    __device__ __forceinline__ void shl_i32(uint8_t d, uint8_t i) { emit_ir(IR_SHL_I32, d, i); }
    __device__ __forceinline__ void shr_i32(uint8_t d, uint8_t i) { emit_ir(IR_SHR_I32, d, i); }
    __device__ __forceinline__ void sar_i32(uint8_t d, uint8_t i) { emit_ir(IR_SAR_I32, d, i); }
    __device__ __forceinline__ void rol_i64(uint8_t d, uint8_t i) { emit_ir(IR_ROL_I64, d, i); }
    __device__ __forceinline__ void ror_i64(uint8_t d, uint8_t i) { emit_ir(IR_ROR_I64, d, i); }
    __device__ __forceinline__ void rol_i32(uint8_t d, uint8_t i) { emit_ir(IR_ROL_I32, d, i); }
    __device__ __forceinline__ void ror_i32(uint8_t d, uint8_t i) { emit_ir(IR_ROR_I32, d, i); }
    __device__ __forceinline__ void rol_cl64(uint8_t d) { emit_ir(IR_ROL_CL64, d); }
    __device__ __forceinline__ void ror_cl64(uint8_t d) { emit_ir(IR_ROR_CL64, d); }
    __device__ __forceinline__ void rol_cl32(uint8_t d) { emit_ir(IR_ROL_CL32, d); }
    __device__ __forceinline__ void ror_cl32(uint8_t d) { emit_ir(IR_ROR_CL32, d); }

    __device__ __forceinline__ void setcc(uint8_t cc, uint8_t d) { emit_ir(IR_SETCC, cc, d); }
    __device__ __forceinline__ void cmovcc64(uint8_t cc, uint8_t d, uint8_t s) { emit_ir(IR_CMOVCC64, d, s, 0, cc); }
    __device__ __forceinline__ void cmovcc32(uint8_t cc, uint8_t d, uint8_t s) { emit_ir(IR_CMOVCC32, d, s, 0, cc); }
    __device__ __forceinline__ uint32_t jmp_rel32(int32_t = 0) { return emit_ir(IR_JMP, 0, 0, UINT32_MAX); }
    __device__ __forceinline__ uint32_t jcc_rel32(uint8_t cc, int32_t = 0) { return emit_ir(IR_JCC, cc, 0, UINT32_MAX); }
    __device__ __forceinline__ void patch_branch(uint32_t br_idx, uint32_t target_ir_idx) {
        if (br_idx < cap) ops[br_idx].imm = target_ir_idx;
    }
    __device__ __forceinline__ void call_sym(uint32_t sym_id) { emit_ir(IR_CALL_SYM, 0, 0, sym_id); }
    __device__ __forceinline__ void call_r64(uint8_t r) { emit_ir(IR_CALL_R64, r); }
    __device__ __forceinline__ void rep_movsb() { emit_ir(IR_REP_MOVSB); }
    __device__ __forceinline__ void rep_stosb() { emit_ir(IR_REP_STOSB); }

    __device__ __forceinline__ void bswap32(uint8_t r) { emit_ir(IR_BSWAP32, r); }
    __device__ __forceinline__ void bswap64(uint8_t r) { emit_ir(IR_BSWAP64, r); }
    __device__ __forceinline__ void bsr32(uint8_t d, uint8_t s) { emit_ir(IR_BSR32, d, s); }
    __device__ __forceinline__ void bsr64(uint8_t d, uint8_t s) { emit_ir(IR_BSR64, d, s); }
    __device__ __forceinline__ void bsf32(uint8_t d, uint8_t s) { emit_ir(IR_BSF32, d, s); }
    __device__ __forceinline__ void bsf64(uint8_t d, uint8_t s) { emit_ir(IR_BSF64, d, s); }
    __device__ __forceinline__ void popcnt32(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT32, d, s); }
    __device__ __forceinline__ void popcnt64(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT64, d, s); }

    __device__ __forceinline__ void movsd_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVSD_RR, d, s); }
    __device__ __forceinline__ void movss_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVSS_RR, d, s); }
    __device__ __forceinline__ void movsd_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSD_XM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsd_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSD_MX, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movss_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSS_XM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movss_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSS_MX, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movq_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_XR, d, s); }
    __device__ __forceinline__ void movq_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_RX, d, s); }
    __device__ __forceinline__ void movd_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_XR, d, s); }
    __device__ __forceinline__ void movd_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_RX, d, s); }
    __device__ __forceinline__ void addsd(uint8_t d, uint8_t s) { emit_ir(IR_ADDSD, d, s); }
    __device__ __forceinline__ void subsd(uint8_t d, uint8_t s) { emit_ir(IR_SUBSD, d, s); }
    __device__ __forceinline__ void mulsd(uint8_t d, uint8_t s) { emit_ir(IR_MULSD, d, s); }
    __device__ __forceinline__ void divsd(uint8_t d, uint8_t s) { emit_ir(IR_DIVSD, d, s); }
    __device__ __forceinline__ void addss(uint8_t d, uint8_t s) { emit_ir(IR_ADDSS, d, s); }
    __device__ __forceinline__ void subss(uint8_t d, uint8_t s) { emit_ir(IR_SUBSS, d, s); }
    __device__ __forceinline__ void mulss(uint8_t d, uint8_t s) { emit_ir(IR_MULSS, d, s); }
    __device__ __forceinline__ void divss(uint8_t d, uint8_t s) { emit_ir(IR_DIVSS, d, s); }
    __device__ __forceinline__ void ucomisd(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISD, d, s); }
    __device__ __forceinline__ void ucomiss(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISS, d, s); }
    __device__ __forceinline__ void pxor_xx(uint8_t d, uint8_t s) { emit_ir(IR_PXOR_XX, d, s); }
    __device__ __forceinline__ void cvtss2sd(uint8_t d, uint8_t s) { emit_ir(IR_CVTSS2SD, d, s); }
    __device__ __forceinline__ void cvtsd2ss(uint8_t d, uint8_t s) { emit_ir(IR_CVTSD2SS, d, s); }
    __device__ __forceinline__ void cvtsi2sd64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SD64, d, s); }
    __device__ __forceinline__ void cvtsi2ss64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SS64, d, s); }
    __device__ __forceinline__ void cvttsd2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSD2SI64, d, s); }
    __device__ __forceinline__ void cvttss2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSS2SI64, d, s); }
    __device__ __forceinline__ void raw_bytes(const uint8_t* b, uint8_t n) {
        uint8_t p = 0;
        while (p < n) {
            uint8_t chunk = (n - p > 8) ? 8 : (n - p);
            uint64_t v = 0;
            for (uint8_t k = 0; k < chunk; k++) v |= ((uint64_t)b[p + k]) << (k * 8);
            emit_ir(IR_RAW_BYTES, chunk, 0, v);
            p += chunk;
        }
    }
};
