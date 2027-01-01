#include "host/asm/inproc_asm.hpp"
#include "core/elf_format.hpp"
#include "host/asm/att_encoder.hpp"
#include "host/asm/mini_elf_builder.hpp"
#include <string>
#include <string_view>

namespace host_asm {

bool can_assemble_mini_func_inproc(const MiniGasWavePack& pack, const MiniFuncDesc& fd) {
    const char* ap = pack.asms_data();
    const size_t asz = pack.asms_size();
    const IrOp* ops = pack.ops_data() + fd.op_off;
    for (uint32_t i = 0; i < fd.op_len; i++) {
        uint8_t op = ops[i].op;
        if (op == IR_LEA_TLS || op == IR_JTABLE_JMP || op == IR_JTABLE_TARGET ||
            op >= IR_VZEROUPPER) {
            return false;
        }
        if (op == IR_INLINE_ASM) {
            uint32_t aoff = (uint32_t)(ops[i].imm & 0xFFFFFFFFULL);
            uint32_t alen = (uint32_t)(ops[i].imm >> 32);
            if ((size_t)aoff + alen > asz) return false;
            if (!host_mini_asm::match_or_emit_inline_asm(
                    std::string_view(ap + aoff, alen), false, 0, nullptr, nullptr)) {
                return false;
            }
        }
    }
    return true;
}

bool assemble_mini_funcs_inproc(
    const MiniGasWavePack& pack,
    const MiniTuSlice& sl,
    const std::vector<uint32_t>& func_idxs,
    const std::vector<uint32_t>& alias_idxs,
    std::vector<uint8_t>& out_obj)
{
    using namespace host_mini_asm;
    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    const char* sp = pack.strs_data();
    const size_t ssz = pack.strs_size();
    const char* ap = pack.asms_data();
    const size_t asz = pack.asms_size();
    const MiniFuncDesc* funcs_p = pack.funcs_data();
    const MiniAliasDesc* aliases_p = pack.aliases_data();
    const IrOp* ops_p = pack.ops_data();

    MiniElfBuilder elf;
    auto sv_from_packed = [&](uint64_t packed) -> std::string_view {
        uint32_t off = (uint32_t)(packed & 0xFFFFFFFFULL);
        uint32_t len = (uint32_t)(packed >> 32);
        if ((size_t)off + len <= ssz) return std::string_view(sp + off, len);
        return "__gpucc_unk";
    };

    std::vector<uint32_t> ir_pos;
    for (uint32_t fi : func_idxs) {
        const MiniFuncDesc& fd = funcs_p[sl.func_off + fi];
        std::string_view sec_nm = (fd.sec_len > 0 && (size_t)fd.sec_off + fd.sec_len <= ssz)
                                      ? std::string_view(sp + fd.sec_off, fd.sec_len)
                                      : std::string_view(".text");
        uint32_t sec_idx = elf.get_or_add_sec(
            sec_nm, elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16);
        MiniElfSec& sec = elf.secs[sec_idx];
        MiniElfBuilder::pad_vec(sec.data, 16, 0x90);
        uint32_t fn_start = (uint32_t)sec.data.size();

        HostX64Enc enc{sec.data, sec.relocs};
        const IrOp* ops = ops_p + fd.op_off;
        uint32_t n = fd.op_len;
        ir_pos.resize(n);
        MiniFuncAsmCtx fctx;

        for (uint32_t i = 0; i < n; i++) {
            ir_pos[i] = enc.pos();
            const IrOp& o = ops[i];
            int32_t d32 = (int32_t)(int64_t)o.imm;
            switch (o.op) {
                case IR_NOP: case IR_ASM_BARRIER: break;
                case IR_CLABEL: {
                    std::string lbl;
                    lbl.reserve(40);
                    lbl.append(".Lclbl_", 7);
                    app_u64(lbl, fd.sym_id);
                    if (o.aux > 0) { lbl.append("_i", 2); app_u64(lbl, o.aux); }
                    lbl.push_back('_');
                    std::string_view cname = sv_from_packed(o.imm);
                    lbl.append(cname.data(), cname.size());
                    fctx.define_clabel(lbl, sec_idx, enc.pos());
                    break;
                }
                case IR_RAW_BYTES:
                    for (uint8_t k = 0; k < o.r1; k++) enc.emit8((uint8_t)(o.imm >> (k * 8)));
                    break;
                case IR_UD2: enc.ud2(); break;
                case IR_RET: enc.ret(); break;
                case IR_LEAVE:
                    if (fd.used_callee_mask) {
                        int slot = 0;
                        for (int r = 0; r < 5; r++) {
                            if (fd.used_callee_mask & (1u << r)) {
                                enc.mov_rm64(CALLEE_REGS[r], RBP, fd.callee_save_base - slot * 8);
                                slot++;
                            }
                        }
                    }
                    if (o.aux > 16u) {
                        enc.mov_rm64(RSP, RBP, 0);
                        enc.pop(RBP);
                    } else {
                        enc.leave();
                    }
                    break;
                case IR_PROLOGUE_SUB_RSP:
                    if (o.aux > 16u) {
                        enc.mov_rr64(R11, RBP);
                        enc.sub_ri64(RSP, 8);
                        enc.and_ri64(RSP, -(int32_t)o.aux);
                        enc.mov_mr64(RSP, 0, R11);
                        enc.mov_rr64(RBP, RSP);
                    } else if (o.r2 != 0u) {
                        enc.mov_rr64(R11, RBP);
                    }
                    if (o.imm != 0) {
                        enc.rex(true, 0, 0, RSP); enc.emit8(0x81); enc.modrm(3, 5, RSP); enc.emit32((uint32_t)o.imm);
                    }
                    if (fd.used_callee_mask) {
                        int slot = 0;
                        for (int r = 0; r < 5; r++) {
                            if (fd.used_callee_mask & (1u << r)) {
                                enc.mov_mr64(RBP, fd.callee_save_base - slot * 8, CALLEE_REGS[r]);
                                slot++;
                            }
                        }
                    }
                    break;
                case IR_PUSH: enc.push(o.r1); break;
                case IR_POP:  enc.pop(o.r1); break;
                case IR_MOV_RR64: enc.mov_rr64(o.r1, o.r2); break;
                case IR_MOV_RR32: enc.mov_rr32(o.r1, o.r2); break;
                case IR_MOV_RI64: enc.mov_ri64(o.r1, o.imm); break;
                case IR_MOV_RI32: enc.mov_ri32(o.r1, (uint32_t)o.imm); break;
                case IR_MOV_RM64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_rm64(o.r1, o.r2, d32); break; }
                case IR_MOV_RM32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_rm32(o.r1, o.r2, d32); break; }
                case IR_MOVSXD_RM:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsxd_rm(o.r1, o.r2, d32); break; }
                case IR_MOVSX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsx_rm8(o.r1, o.r2, d32); break; }
                case IR_MOVZX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movzx_rm8(o.r1, o.r2, d32); break; }
                case IR_MOVSX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsx_rm16(o.r1, o.r2, d32); break; }
                case IR_MOVZX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movzx_rm16(o.r1, o.r2, d32); break; }
                case IR_MOV_MR64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr64(o.r1, d32, o.r2); break; }
                case IR_MOV_MR32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr32(o.r1, d32, o.r2); break; }
                case IR_MOV_MR16:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr16(o.r1, d32, o.r2); break; }
                case IR_MOV_MR8:    { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr8(o.r1, d32, o.r2); break; }
                case IR_MOVSX_RR8:  enc.movsx_rr8(o.r1, o.r2); break;
                case IR_MOVZX_RR8:  enc.movzx_rr8(o.r1, o.r2); break;
                case IR_MOVSX_RR16: enc.movsx_rr16(o.r1, o.r2); break;
                case IR_MOVZX_RR16: enc.movzx_rr16(o.r1, o.r2); break;
                case IR_MOVSXD_RR:  enc.movsxd_rr(o.r1, o.r2); break;
                case IR_LEA:        enc.lea(o.r1, o.r2, d32); break;
                case IR_LEA_RIP_RELOC: {
                    int64_t add = (int32_t)o.aux;
                    int32_t sid = -1;
                    if (o.r2 == REL_SYM)         sid = elf.intern_sym(sv_from_packed(o.imm));
                    else if (o.r2 == REL_RODATA) { sid = elf.intern_sym("__gpucc_rodata"); add += (int64_t)(uint32_t)o.imm; }
                    else if (o.r2 == REL_DATA)   { sid = elf.intern_sym("__gpucc_data");   add += (int64_t)(uint32_t)o.imm; }
                    else if (o.r2 == REL_BSS)    { sid = elf.intern_sym("__gpucc_bss");    add += (int64_t)(uint32_t)o.imm; }
                    if (sid >= 0) enc.lea_rip_reloc(o.r1, sid, add);
                    else { enc.rex(true, o.r1, 0, 0); enc.emit8(0x8D); enc.modrm(0, o.r1, 5); enc.emit32(0); }
                    break;
                }
                case IR_MOV_RIP_GOT: {
                    int32_t sid = elf.intern_sym(sv_from_packed(o.imm));
                    if (sl.compile_flags & CF_KERNEL_MODEL) enc.mov_sym_32s(o.r1, sid);
                    else enc.mov_rip_got(o.r1, sid);
                    break;
                }
                case IR_MOV_SYM_32S: {
                    int32_t sid = elf.intern_sym(sv_from_packed(o.imm));
                    enc.mov_sym_32s(o.r1, sid);
                    break;
                }
                case IR_ADD_RR64:  enc.alu_rr64(0x01, o.r1, o.r2); break;
                case IR_SUB_RR64:  enc.alu_rr64(0x29, o.r1, o.r2); break;
                case IR_AND_RR64:  enc.alu_rr64(0x21, o.r1, o.r2); break;
                case IR_OR_RR64:   enc.alu_rr64(0x09, o.r1, o.r2); break;
                case IR_XOR_RR64:  enc.alu_rr64(0x31, o.r1, o.r2); break;
                case IR_CMP_RR64:  enc.alu_rr64(0x39, o.r1, o.r2); break;
                case IR_TEST_RR64: enc.alu_rr64(0x85, o.r1, o.r2); break;
                case IR_ADD_RR32:  enc.alu_rr32(0x01, o.r1, o.r2); break;
                case IR_SUB_RR32:  enc.alu_rr32(0x29, o.r1, o.r2); break;
                case IR_AND_RR32:  enc.alu_rr32(0x21, o.r1, o.r2); break;
                case IR_OR_RR32:   enc.alu_rr32(0x09, o.r1, o.r2); break;
                case IR_XOR_RR32:  enc.alu_rr32(0x31, o.r1, o.r2); break;
                case IR_CMP_RR32:  enc.alu_rr32(0x39, o.r1, o.r2); break;
                case IR_TEST_RR32: enc.alu_rr32(0x85, o.r1, o.r2); break;
                case IR_ADD_RI64:  enc.alu_ri64(0, o.r1, d32); break;
                case IR_OR_RI64:   enc.alu_ri64(1, o.r1, d32); break;
                case IR_AND_RI64:  enc.alu_ri64(4, o.r1, d32); break;
                case IR_SUB_RI64:  enc.alu_ri64(5, o.r1, d32); break;
                case IR_XOR_RI64:  enc.alu_ri64(6, o.r1, d32); break;
                case IR_CMP_RI64:  enc.alu_ri64(7, o.r1, d32); break;
                case IR_ADD_RI32:  enc.alu_ri32(0, o.r1, d32); break;
                case IR_OR_RI32:   enc.alu_ri32(1, o.r1, d32); break;
                case IR_AND_RI32:  enc.alu_ri32(4, o.r1, d32); break;
                case IR_SUB_RI32:  enc.alu_ri32(5, o.r1, d32); break;
                case IR_XOR_RI32:  enc.alu_ri32(6, o.r1, d32); break;
                case IR_CMP_RI32:  enc.alu_ri32(7, o.r1, d32); break;
                case IR_IMUL_RR64: enc.imul_rr64(o.r1, o.r2); break;
                case IR_IMUL_RR32: enc.imul_rr32(o.r1, o.r2); break;
                case IR_IMUL_RRI64:enc.imul_rri64(o.r1, o.r2, d32); break;
                case IR_CQO: enc.cqo(); break;
                case IR_CDQ: enc.cdq(); break;
                case IR_IDIV64: enc.u1_64(7, o.r1); break;
                case IR_DIV64:  enc.u1_64(6, o.r1); break;
                case IR_MUL64:  enc.u1_64(4, o.r1); break;
                case IR_IDIV32: enc.u1_32(7, o.r1); break;
                case IR_DIV32:  enc.u1_32(6, o.r1); break;
                case IR_NEG64:  enc.u1_64(3, o.r1); break;
                case IR_NOT64:  enc.u1_64(2, o.r1); break;
                case IR_NEG32:  enc.u1_32(3, o.r1); break;
                case IR_NOT32:  enc.u1_32(2, o.r1); break;
                case IR_SHL_CL64: enc.shift_cl64(4, o.r1); break;
                case IR_SHR_CL64: enc.shift_cl64(5, o.r1); break;
                case IR_SAR_CL64: enc.shift_cl64(7, o.r1); break;
                case IR_SHL_CL32: enc.shift_cl32(4, o.r1); break;
                case IR_SHR_CL32: enc.shift_cl32(5, o.r1); break;
                case IR_SAR_CL32: enc.shift_cl32(7, o.r1); break;
                case IR_SHL_I64:  enc.shift_i64(4, o.r1, o.r2); break;
                case IR_SHR_I64:  enc.shift_i64(5, o.r1, o.r2); break;
                case IR_SAR_I64:  enc.shift_i64(7, o.r1, o.r2); break;
                case IR_SETCC:    enc.setcc(o.r1, o.r2); break;
                case IR_JMP:      enc.jmp_rel32(); break;
                case IR_JCC:      enc.jcc_rel32(o.r1); break;
                case IR_CALL_SYM: enc.call_sym(elf.intern_sym(sv_from_packed(o.imm))); break;
                case IR_CALL_R64:
                    if (o.r2 == 1u) {
                        if (o.r1 >= 8) enc.emit8(0x41);
                        enc.emit8(0xFF);
                        enc.modrm(3, 4, o.r1);
                    } else {
                        enc.call_r64(o.r1);
                    }
                    break;
                case IR_REP_MOVSB: enc.rep_movsb(); break;
                case IR_REP_STOSB: enc.rep_stosb(); break;
                case IR_BSWAP32:  enc.bswap32(o.r1); break;
                case IR_BSWAP64:  enc.bswap64(o.r1); break;
                case IR_BSR32:    enc.bsr32(o.r1, o.r2); break;
                case IR_BSR64:    enc.bsr64(o.r1, o.r2); break;
                case IR_BSF32:    enc.bsf32(o.r1, o.r2); break;
                case IR_BSF64:    enc.bsf64(o.r1, o.r2); break;
                case IR_POPCNT32: enc.popcnt32(o.r1, o.r2); break;
                case IR_POPCNT64: enc.popcnt64(o.r1, o.r2); break;
                case IR_MOVSD_RR: enc.sse_rr(0xF2, 0x10, o.r1, o.r2); break;
                case IR_MOVSS_RR: enc.sse_rr(0xF3, 0x10, o.r1, o.r2); break;
                case IR_MOVSD_XM: enc.sse_xm(0xF2, o.r1, o.r2, d32); break;
                case IR_MOVSD_MX: enc.sse_mx(0xF2, o.r1, d32, o.r2); break;
                case IR_MOVSS_XM: enc.sse_xm(0xF3, o.r1, o.r2, d32); break;
                case IR_MOVSS_MX: enc.sse_mx(0xF3, o.r1, d32, o.r2); break;
                case IR_MOVQ_XR:  enc.movq_xr(o.r1, o.r2); break;
                case IR_MOVQ_RX:  enc.movq_rx(o.r1, o.r2); break;
                case IR_MOVD_XR:  enc.movd_xr(o.r1, o.r2); break;
                case IR_MOVD_RX:  enc.movd_rx(o.r1, o.r2); break;
                case IR_ADDSD:    enc.sse_rr(0xF2, 0x58, o.r1, o.r2); break;
                case IR_SUBSD:    enc.sse_rr(0xF2, 0x5C, o.r1, o.r2); break;
                case IR_MULSD:    enc.sse_rr(0xF2, 0x59, o.r1, o.r2); break;
                case IR_DIVSD:    enc.sse_rr(0xF2, 0x5E, o.r1, o.r2); break;
                case IR_ADDSS:    enc.sse_rr(0xF3, 0x58, o.r1, o.r2); break;
                case IR_SUBSS:    enc.sse_rr(0xF3, 0x5C, o.r1, o.r2); break;
                case IR_MULSS:    enc.sse_rr(0xF3, 0x59, o.r1, o.r2); break;
                case IR_DIVSS:    enc.sse_rr(0xF3, 0x5E, o.r1, o.r2); break;
                case IR_UCOMISD:  enc.sse_rr(0x66, 0x2E, o.r1, o.r2); break;
                case IR_UCOMISS:  enc.sse_rr(0x00, 0x2E, o.r1, o.r2); break;
                case IR_PXOR_XX:  enc.sse_rr(0x66, 0xEF, o.r1, o.r2); break;
                case IR_CVTSS2SD: enc.sse_rr(0xF3, 0x5A, o.r1, o.r2); break;
                case IR_CVTSD2SS: enc.sse_rr(0xF2, 0x5A, o.r1, o.r2); break;
                case IR_CVTSI2SD64:  enc.cvtsi2sd64(o.r1, o.r2); break;
                case IR_CVTSI2SS64:  enc.cvtsi2ss64(o.r1, o.r2); break;
                case IR_CVTTSD2SI64: enc.cvttsd2si64(o.r1, o.r2); break;
                case IR_CVTTSS2SI64: enc.cvttss2si64(o.r1, o.r2); break;
                case IR_MFENCE:      enc.mfence(); break;
                case IR_XCHG_MR:     enc.xchg_mr((uint8_t)o.aux, o.r2, d32, o.r1); break;
                case IR_LOCK_XADD_MR:    enc.lock_xadd_mr((uint8_t)o.aux, o.r2, d32, o.r1); break;
                case IR_LOCK_CMPXCHG_MR: enc.lock_cmpxchg_mr((uint8_t)o.aux, o.r2, d32, o.r1); break;
                case IR_IMUL64:      enc.imul64(o.r1); break;
                case IR_IMUL_RRI32:  enc.imul_rri32(o.r1, o.r2, d32); break;
                case IR_SHL_I32:     enc.shl_i32(o.r1, o.r2); break;
                case IR_SHR_I32:     enc.shr_i32(o.r1, o.r2); break;
                case IR_SAR_I32:     enc.sar_i32(o.r1, o.r2); break;
                case IR_ROL_I64:     enc.rol_i64(o.r1, o.r2); break;
                case IR_ROR_I64:     enc.ror_i64(o.r1, o.r2); break;
                case IR_ROL_I32:     enc.rol_i32(o.r1, o.r2); break;
                case IR_ROR_I32:     enc.ror_i32(o.r1, o.r2); break;
                case IR_ROL_CL64:    enc.rol_cl64(o.r1); break;
                case IR_ROR_CL64:    enc.ror_cl64(o.r1); break;
                case IR_ROL_CL32:    enc.rol_cl32(o.r1); break;
                case IR_ROR_CL32:    enc.ror_cl32(o.r1); break;
                case IR_CMOVCC64:    enc.cmovcc64((uint8_t)o.aux, o.r1, o.r2); break;
                case IR_CMOVCC32:    enc.cmovcc32((uint8_t)o.aux, o.r1, o.r2); break;
                case IR_LEA_SIB:
                    enc.lea_sib(o.r1, o.r2, (uint8_t)(o.aux & 0xFFu), (uint8_t)((o.aux >> 8) & 0xFFu), d32);
                    break;
                case IR_INLINE_ASM: {
                    uint32_t aoff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                    uint32_t alen = (uint32_t)(o.imm >> 32);
                    if ((size_t)aoff + alen > asz) return false;
                    if (!match_or_emit_inline_asm(std::string_view(ap + aoff, alen), true, sec_idx, &enc, &elf, &fctx)) {
                        return false;
                    }
                    break;
                }
                default: return false;
            }
        }
        uint32_t fn_end = enc.pos();
        for (uint32_t i = 0; i < n; i++) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t tgt_ir = (uint32_t)ops[i].imm;
                uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : fn_end;
                uint32_t disp_at = ir_pos[i] + ((op == IR_JMP) ? 1u : 2u);
                enc.patch_branch(disp_at, tgt_byte);
            }
        }
        if (!fctx.resolve_all(elf)) return false;
        std::string_view fnm = ((size_t)fd.name_off + fd.name_len <= ssz)
                                   ? std::string_view(sp + fd.name_off, fd.name_len)
                                   : std::string_view("__gpucc_fn");
        elf.define_func_sym(fnm, fd.linkage, fd.is_weak, sec_idx, fn_start, fn_end - fn_start);
    }

    for (uint32_t ai : alias_idxs) {
        const MiniAliasDesc& ad = aliases_p[sl.alias_off + ai];
        if ((size_t)ad.name_off + ad.name_len > ssz || (size_t)ad.tgt_off + ad.tgt_len > ssz) continue;
        elf.define_alias(std::string_view(sp + ad.name_off, ad.name_len),
                         std::string_view(sp + ad.tgt_off, ad.tgt_len),
                         ad.linkage, ad.is_weak);
    }

    elf.emit_elf(out_obj);
    return true;
}

} // namespace host_asm
