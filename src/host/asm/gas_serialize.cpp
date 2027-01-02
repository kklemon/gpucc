#include "host/asm/gas_serialize.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace host_asm {
namespace {

inline const char* reg64(uint8_t r) {
    static const char* T[16] = {"%rax","%rcx","%rdx","%rbx","%rsp","%rbp","%rsi","%rdi","%r8","%r9","%r10","%r11","%r12","%r13","%r14","%r15"};
    return T[r & 15];
}
inline const char* reg32(uint8_t r) {
    static const char* T[16] = {"%eax","%ecx","%edx","%ebx","%esp","%ebp","%esi","%edi","%r8d","%r9d","%r10d","%r11d","%r12d","%r13d","%r14d","%r15d"};
    return T[r & 15];
}
inline const char* reg16(uint8_t r) {
    static const char* T[16] = {"%ax","%cx","%dx","%bx","%sp","%bp","%si","%di","%r8w","%r9w","%r10w","%r11w","%r12w","%r13w","%r14w","%r15w"};
    return T[r & 15];
}
inline const char* reg8(uint8_t r) {
    static const char* T[16] = {"%al","%cl","%dl","%bl","%spl","%bpl","%sil","%dil","%r8b","%r9b","%r10b","%r11b","%r12b","%r13b","%r14b","%r15b"};
    return T[r & 15];
}
inline const char* cc_name(uint8_t cc) {
    static const char* T[16] = {"o","no","b","ae","e","ne","be","a","s","ns","p","np","l","ge","le","g"};
    return T[cc & 15];
}
inline void app_i64(std::string& out, int64_t v) {
    if (v < 0) { out.push_back('-'); app_u64(out, (uint64_t)(-(v + 1)) + 1ULL); }
    else { app_u64(out, (uint64_t)v); }
}
inline void app_hex2(std::string& out, uint8_t b) {
    static const char H[16] = {'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'};
    out.append("0x", 2); out.push_back(H[b >> 4]); out.push_back(H[b & 15]);
}

template <typename SymResolverFn, typename RelocExprFn, typename ClabelFn, typename AsmTextFn>
void emit_ir_func_body(
    std::string& out,
    uint32_t sym_id,
    uint32_t compile_flags,
    uint8_t used_callee_mask,
    int32_t callee_save_base,
    const IrOp* ops,
    uint32_t n,
    SymResolverFn&& append_sym,
    RelocExprFn&& append_reloc_expr,
    ClabelFn&& append_clabel,
    AsmTextFn&& append_asm_text)
{
    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    auto app_rr = [&](const char* op, const char* s, const char* d) {
        out.push_back('\t'); out.append(op); out.push_back(' '); out.append(s); out.append(", ", 2); out.append(d); out.push_back('\n');
    };
    auto app_ri = [&](const char* op, int32_t imm, const char* d) {
        out.push_back('\t'); out.append(op); out.append(" $", 2); app_i64(out, imm); out.append(", ", 2); out.append(d); out.push_back('\n');
    };
    auto app_rm = [&](const char* op, int32_t disp, const char* base, const char* d, uint8_t seg = 0) {
        out.push_back('\t'); out.append(op); out.push_back(' ');
        if (seg == 1) out.append("%gs:", 4);
        else if (seg == 2) out.append("%fs:", 4);
        if (disp != 0) app_i64(out, disp);
        out.push_back('('); out.append(base); out.append("), ", 3); out.append(d); out.push_back('\n');
    };
    auto app_mr = [&](const char* op, const char* s, int32_t disp, const char* base, uint8_t seg = 0) {
        out.push_back('\t'); out.append(op); out.push_back(' '); out.append(s); out.append(", ", 2);
        if (seg == 1) out.append("%gs:", 4);
        else if (seg == 2) out.append("%fs:", 4);
        if (disp != 0) app_i64(out, disp);
        out.push_back('('); out.append(base); out.append(")\n", 2);
    };
    auto app_u1 = [&](const char* op, const char* r) {
        out.push_back('\t'); out.append(op); out.push_back(' '); out.append(r); out.push_back('\n');
    };
    auto app_xmm = [&](uint8_t r) { out.append("%xmm", 4); app_u64(out, r); };
    auto app_vreg = [&](uint8_t r, bool is_256) {
        out.append(is_256 ? "%ymm" : "%xmm", 4); app_u64(out, r);
    };
    auto app_vmem = [&](uint8_t base, int32_t disp, uint32_t aux) {
        if (aux & 0x8000u) {
            uint8_t idx = (uint8_t)(aux & 0xFFu);
            uint8_t sc  = (uint8_t)(1u << ((aux >> 8) & 3u));
            if (base == 255u) {
                app_i64(out, disp);
                out.append("(, ", 3); out.append(reg64(idx)); out.append(", ", 2);
                out.push_back((char)('0' + sc)); out.push_back(')');
            } else {
                if (disp != 0) app_i64(out, disp);
                out.push_back('('); out.append(reg64(base)); out.append(", ", 2);
                out.append(reg64(idx)); out.append(", ", 2);
                out.push_back((char)('0' + sc)); out.push_back(')');
            }
        } else {
            if (disp != 0) app_i64(out, disp);
            out.push_back('('); out.append(reg64(base)); out.push_back(')');
        }
    };
    auto app_v3 = [&](const char* op, uint8_t d, uint8_t s1, uint32_t aux) {
        bool is_256 = (aux & 0x100u) == 0u;
        out.push_back('\t'); out.append(op); out.push_back(' ');
        app_vreg((uint8_t)(aux & 0xFu), is_256); out.append(", ", 2);
        app_vreg(s1, is_256); out.append(", ", 2);
        app_vreg(d, is_256); out.push_back('\n');
    };
    auto app_vsh = [&](const char* op, uint8_t d, uint8_t s, uint8_t imm8, uint32_t aux) {
        bool is_256 = (aux & 0x100u) == 0u;
        out.push_back('\t'); out.append(op); out.append(" $", 2);
        app_u64(out, imm8); out.append(", ", 2);
        app_vreg(s, is_256); out.append(", ", 2);
        app_vreg(d, is_256); out.push_back('\n');
    };

    for (uint32_t i = 0; i < n; i++) {
        const IrOp& o = ops[i];
        if (o.flags & 1) {
            out.append(".Lir_", 5); app_u64(out, sym_id); out.push_back('_'); app_u64(out, i); out.append(":\n", 2);
        }
        int32_t d32 = (int32_t)(int64_t)o.imm;
        switch (o.op) {
            case IR_NOP: case IR_ASM_BARRIER: break;
            case IR_UD2: out.append("\tud2\n", 5); break;
            case IR_RET: out.append("\tret\n", 5); break;
            case IR_RAW_BYTES:
                if (o.r1 > 0) {
                    out.append("\t.byte ", 7);
                    for (uint8_t k = 0; k < o.r1; k++) {
                        if (k > 0) out.push_back(',');
                        app_hex2(out, (uint8_t)(o.imm >> (k * 8)));
                    }
                    out.push_back('\n');
                }
                break;
            case IR_LEAVE:
                if (used_callee_mask) {
                    int sl = 0;
                    for (int r = 0; r < 5; r++) {
                        if (used_callee_mask & (1u << r)) {
                            app_rm("movq", callee_save_base - sl * 8, "%rbp", reg64(CALLEE_REGS[r]));
                            sl++;
                        }
                    }
                }
                if (o.aux > 16u) {
                    out.append("\tmovq (%rbp), %rsp\n\tpopq %rbp\n", 30);
                } else {
                    out.append("\tleave\n", 7);
                }
                break;
            case IR_PROLOGUE_SUB_RSP:
                if (o.aux > 16u) {
                    out.append("\tmovq %rbp, %r11\n\tsubq $8, %rsp\n\tandq $-", 40);
                    app_u64(out, o.aux);
                    out.append(", %rsp\n\tmovq %r11, (%rsp)\n\tmovq %rsp, %rbp\n", 43);
                } else if (o.r2 != 0u) {
                    out.append("\tmovq %rbp, %r11\n", 17);
                }
                if (o.imm != 0) {
                    out.append("\tsubq $", 7); app_u64(out, (uint32_t)o.imm); out.append(", %rsp\n", 7);
                }
                if (used_callee_mask) {
                    int sl = 0;
                    for (int r = 0; r < 5; r++) {
                        if (used_callee_mask & (1u << r)) {
                            app_mr("movq", reg64(CALLEE_REGS[r]), callee_save_base - sl * 8, "%rbp");
                            sl++;
                        }
                    }
                }
                break;
            case IR_PUSH: app_u1("pushq", reg64(o.r1)); break;
            case IR_POP:  app_u1("popq",  reg64(o.r1)); break;
            case IR_MOV_RR64: app_rr("movq", reg64(o.r2), reg64(o.r1)); break;
            case IR_MOV_RR32: app_rr("movl", reg32(o.r2), reg32(o.r1)); break;
            case IR_MOV_RI64:
                if (o.imm == 0) app_rr("xorl", reg32(o.r1), reg32(o.r1));
                else if ((int64_t)o.imm >= -2147483648LL && (int64_t)o.imm <= 2147483647LL) {
                    out.append("\tmovq $", 7); app_i64(out, (int64_t)o.imm); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                } else {
                    out.append("\tmovabsq $", 10); app_u64(out, o.imm); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                }
                break;
            case IR_MOV_RI32:
                if ((uint32_t)o.imm == 0) app_rr("xorl", reg32(o.r1), reg32(o.r1));
                else { out.append("\tmovl $", 7); app_u64(out, (uint32_t)o.imm); out.append(", ", 2); out.append(reg32(o.r1)); out.push_back('\n'); }
                break;
            case IR_MOV_RM64:   app_rm("movq",   d32, reg64(o.r2), reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_RM32:   app_rm("movl",   d32, reg64(o.r2), reg32(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVSXD_RM:  app_rm("movslq", d32, reg64(o.r2), reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVSX_RM8:  app_rm("movsbq", d32, reg64(o.r2), reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVZX_RM8:  app_rm("movzbl", d32, reg64(o.r2), reg32(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVSX_RM16: app_rm("movswq", d32, reg64(o.r2), reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVZX_RM16: app_rm("movzwl", d32, reg64(o.r2), reg32(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_MR64:   app_mr("movq", reg64(o.r2), d32, reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_MR32:   app_mr("movl", reg32(o.r2), d32, reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_MR16:   app_mr("movw", reg16(o.r2), d32, reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOV_MR8:    app_mr("movb", reg8(o.r2),  d32, reg64(o.r1), (o.flags >> 4) & 3u); break;
            case IR_MOVSX_RR8:  app_rr("movsbq", reg8(o.r2),  reg64(o.r1)); break;
            case IR_MOVZX_RR8:  app_rr("movzbl", reg8(o.r2),  reg32(o.r1)); break;
            case IR_MOVSX_RR16: app_rr("movswq", reg16(o.r2), reg64(o.r1)); break;
            case IR_MOVZX_RR16: app_rr("movzwl", reg16(o.r2), reg32(o.r1)); break;
            case IR_MOVSXD_RR:  app_rr("movslq", reg32(o.r2), reg64(o.r1)); break;
            case IR_LEA:        app_rm("leaq",   d32, reg64(o.r2), reg64(o.r1)); break;
            case IR_LEA_RIP_RELOC:
                out.append("\tleaq ", 6);
                append_reloc_expr(out, o);
                out.append("(%rip), ", 8); out.append(reg64(o.r1)); out.push_back('\n');
                break;
            case IR_MOV_RIP_GOT:
                if (compile_flags & CF_KERNEL_MODEL) {
                    out.append("\tmovq $", 7); append_sym(out, o.imm); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                } else {
                    out.append("\tmovq ", 6); append_sym(out, o.imm); out.append("@GOTPCREL(%rip), ", 17); out.append(reg64(o.r1)); out.push_back('\n');
                }
                break;
            case IR_MOV_SYM_32S:
                out.append("\tmovq $", 7); append_sym(out, o.imm); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                break;
            case IR_ADD_RR64:  app_rr("addq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_SUB_RR64:  app_rr("subq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_AND_RR64:  app_rr("andq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_OR_RR64:   app_rr("orq",   reg64(o.r2), reg64(o.r1)); break;
            case IR_XOR_RR64:  app_rr("xorq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_CMP_RR64:  app_rr("cmpq",  reg64(o.r2), reg64(o.r1)); break;
            case IR_TEST_RR64: app_rr("testq", reg64(o.r2), reg64(o.r1)); break;
            case IR_ADD_RR32:  app_rr("addl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_SUB_RR32:  app_rr("subl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_AND_RR32:  app_rr("andl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_OR_RR32:   app_rr("orl",   reg32(o.r2), reg32(o.r1)); break;
            case IR_XOR_RR32:  app_rr("xorl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_CMP_RR32:  app_rr("cmpl",  reg32(o.r2), reg32(o.r1)); break;
            case IR_TEST_RR32: app_rr("testl", reg32(o.r2), reg32(o.r1)); break;
            case IR_ADD_RI64:  app_ri("addq",  d32, reg64(o.r1)); break;
            case IR_OR_RI64:   app_ri("orq",   d32, reg64(o.r1)); break;
            case IR_AND_RI64:  app_ri("andq",  d32, reg64(o.r1)); break;
            case IR_SUB_RI64:  app_ri("subq",  d32, reg64(o.r1)); break;
            case IR_XOR_RI64:  app_ri("xorq",  d32, reg64(o.r1)); break;
            case IR_CMP_RI64:  app_ri("cmpq",  d32, reg64(o.r1)); break;
            case IR_ADD_RI32:  app_ri("addl",  d32, reg32(o.r1)); break;
            case IR_OR_RI32:   app_ri("orl",   d32, reg32(o.r1)); break;
            case IR_AND_RI32:  app_ri("andl",  d32, reg32(o.r1)); break;
            case IR_SUB_RI32:  app_ri("subl",  d32, reg32(o.r1)); break;
            case IR_XOR_RI32:  app_ri("xorl",  d32, reg32(o.r1)); break;
            case IR_CMP_RI32:  app_ri("cmpl",  d32, reg32(o.r1)); break;
            case IR_IMUL_RR64: app_rr("imulq", reg64(o.r2), reg64(o.r1)); break;
            case IR_IMUL_RR32: app_rr("imull", reg32(o.r2), reg32(o.r1)); break;
            case IR_IMUL_RRI64:
                out.append("\timulq $", 8); app_i64(out, d32); out.append(", ", 2); out.append(reg64(o.r2));
                out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                break;
            case IR_CQO: out.append("\tcqto\n", 6); break;
            case IR_CDQ: out.append("\tcltd\n", 6); break;
            case IR_IDIV64: app_u1("idivq", reg64(o.r1)); break;
            case IR_DIV64:  app_u1("divq",  reg64(o.r1)); break;
            case IR_MUL64:  app_u1("mulq",  reg64(o.r1)); break;
            case IR_IDIV32: app_u1("idivl", reg32(o.r1)); break;
            case IR_DIV32:  app_u1("divl",  reg32(o.r1)); break;
            case IR_NEG64:  app_u1("negq",  reg64(o.r1)); break;
            case IR_NOT64:  app_u1("notq",  reg64(o.r1)); break;
            case IR_NEG32:  app_u1("negl",  reg32(o.r1)); break;
            case IR_NOT32:  app_u1("notl",  reg32(o.r1)); break;
            case IR_SHL_CL64: app_rr("shlq", "%cl", reg64(o.r1)); break;
            case IR_SHR_CL64: app_rr("shrq", "%cl", reg64(o.r1)); break;
            case IR_SAR_CL64: app_rr("sarq", "%cl", reg64(o.r1)); break;
            case IR_SHL_CL32: app_rr("shll", "%cl", reg32(o.r1)); break;
            case IR_SHR_CL32: app_rr("shrl", "%cl", reg32(o.r1)); break;
            case IR_SAR_CL32: app_rr("sarl", "%cl", reg32(o.r1)); break;
            case IR_SHL_I64:  app_ri("shlq", (int32_t)o.r2, reg64(o.r1)); break;
            case IR_SHR_I64:  app_ri("shrq", (int32_t)o.r2, reg64(o.r1)); break;
            case IR_SAR_I64:  app_ri("sarq", (int32_t)o.r2, reg64(o.r1)); break;
            case IR_SETCC:
                out.append("\tset", 4); out.append(cc_name(o.r1)); out.push_back(' '); out.append(reg8(o.r2));
                out.append("\n\tmovzbl ", 9); out.append(reg8(o.r2)); out.append(", ", 2); out.append(reg32(o.r2)); out.push_back('\n');
                break;
            case IR_JMP: {
                uint32_t tgt = (uint32_t)o.imm;
                out.append("\tjmp .Lir_", 10); app_u64(out, sym_id); out.push_back('_');
                if (tgt < n) app_u64(out, tgt); else out.append("end", 3);
                out.push_back('\n');
                break;
            }
            case IR_JCC: {
                uint32_t tgt = (uint32_t)o.imm;
                out.append("\tj", 2); out.append(cc_name(o.r1)); out.append(" .Lir_", 6); app_u64(out, sym_id); out.push_back('_');
                if (tgt < n) app_u64(out, tgt); else out.append("end", 3);
                out.push_back('\n');
                break;
            }
            case IR_CALL_SYM: out.append("\tcall ", 6); append_sym(out, o.imm); out.push_back('\n'); break;
            case IR_CALL_R64: out.append("\tcall *", 7); out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_REP_MOVSB: out.append("\trep movsb\n", 11); break;
            case IR_REP_STOSB: out.append("\trep stosb\n", 11); break;
            case IR_BSWAP32: app_u1("bswapl", reg32(o.r1)); break;
            case IR_BSWAP64: app_u1("bswapq", reg64(o.r1)); break;
            case IR_BSR32:   app_rr("bsrl", reg32(o.r2), reg32(o.r1)); break;
            case IR_BSR64:   app_rr("bsrq", reg64(o.r2), reg64(o.r1)); break;
            case IR_BSF32:   app_rr("bsfl", reg32(o.r2), reg32(o.r1)); break;
            case IR_BSF64:   app_rr("bsfq", reg64(o.r2), reg64(o.r1)); break;
            case IR_POPCNT32:app_rr("popcntl", reg32(o.r2), reg32(o.r1)); break;
            case IR_POPCNT64:app_rr("popcntq", reg64(o.r2), reg64(o.r1)); break;
            case IR_MOVSD_RR: out.append("\tmovsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVSS_RR: out.append("\tmovss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVSD_XM: out.append("\tmovsd ", 7); app_i64(out, d32); out.push_back('('); out.append(reg64(o.r2)); out.append("), ", 3); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVSD_MX: out.append("\tmovsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_i64(out, d32); out.push_back('('); out.append(reg64(o.r1)); out.append(")\n", 2); break;
            case IR_MOVSS_XM: out.append("\tmovss ", 7); app_i64(out, d32); out.push_back('('); out.append(reg64(o.r2)); out.append("), ", 3); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVSS_MX: out.append("\tmovss ", 7); app_xmm(o.r2); out.append(", ", 2); app_i64(out, d32); out.push_back('('); out.append(reg64(o.r1)); out.append(")\n", 2); break;
            case IR_MOVQ_XR:  out.append("\tmovq ", 6); out.append(reg64(o.r2)); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVQ_RX:  out.append("\tmovq ", 6); app_xmm(o.r2); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_MOVD_XR:  out.append("\tmovd ", 6); out.append(reg32(o.r2)); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MOVD_RX:  out.append("\tmovd ", 6); app_xmm(o.r2); out.append(", ", 2); out.append(reg32(o.r1)); out.push_back('\n'); break;
            case IR_ADDSD:    out.append("\taddsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_SUBSD:    out.append("\tsubsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MULSD:    out.append("\tmulsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_DIVSD:    out.append("\tdivsd ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_ADDSS:    out.append("\taddss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_SUBSS:    out.append("\tsubss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_MULSS:    out.append("\tmulss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_DIVSS:    out.append("\tdivss ", 7); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_UCOMISD:  out.append("\tucomisd ", 9); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_UCOMISS:  out.append("\tucomiss ", 9); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_PXOR_XX:  out.append("\tpxor ", 6); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTSS2SD: out.append("\tcvtss2sd ", 10); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTSD2SS: out.append("\tcvtsd2ss ", 10); app_xmm(o.r2); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTSI2SD64: out.append("\tcvtsi2sdq ", 11); out.append(reg64(o.r2)); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTSI2SS64: out.append("\tcvtsi2ssq ", 11); out.append(reg64(o.r2)); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_CVTTSD2SI64:out.append("\tcvttsd2siq ", 12); app_xmm(o.r2); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_CVTTSS2SI64:out.append("\tcvttss2siq ", 12); app_xmm(o.r2); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_CLABEL:
                out.append(".Lclbl_", 7); app_u64(out, sym_id);
                if (o.aux > 0) { out.append("_i", 2); app_u64(out, o.aux); }
                out.push_back('_');
                append_clabel(out, o.imm);
                out.append(":\n", 2);
                break;
            case IR_INLINE_ASM:
                out.append("#APP\n", 5);
                append_asm_text(out, o.imm);
                out.append("#NO_APP\n", 8);
                break;
            case IR_IMUL64: app_u1("imulq", reg64(o.r1)); break;
            case IR_IMUL_RRI32:
                out.append("\timull $", 8); app_i64(out, d32); out.append(", ", 2); out.append(reg32(o.r2));
                out.append(", ", 2); out.append(reg32(o.r1)); out.push_back('\n');
                break;
            case IR_SHL_I32:  app_ri("shll", (int32_t)o.r2, reg32(o.r1)); break;
            case IR_SHR_I32:  app_ri("shrl", (int32_t)o.r2, reg32(o.r1)); break;
            case IR_SAR_I32:  app_ri("sarl", (int32_t)o.r2, reg32(o.r1)); break;
            case IR_ROL_I64:  app_ri("rolq", (int32_t)o.r2, reg64(o.r1)); break;
            case IR_ROR_I64:  app_ri("rorq", (int32_t)o.r2, reg64(o.r1)); break;
            case IR_ROL_I32:  app_ri("roll", (int32_t)o.r2, reg32(o.r1)); break;
            case IR_ROR_I32:  app_ri("rorl", (int32_t)o.r2, reg32(o.r1)); break;
            case IR_ROL_CL64: app_rr("rolq", "%cl", reg64(o.r1)); break;
            case IR_ROR_CL64: app_rr("rorq", "%cl", reg64(o.r1)); break;
            case IR_ROL_CL32: app_rr("roll", "%cl", reg32(o.r1)); break;
            case IR_ROR_CL32: app_rr("rorl", "%cl", reg32(o.r1)); break;
            case IR_CMOVCC64:
                out.append("\tcmov", 5); out.append(cc_name((uint8_t)o.aux)); out.append("q ", 2);
                out.append(reg64(o.r2)); out.append(", ", 2); out.append(reg64(o.r1)); out.push_back('\n');
                break;
            case IR_CMOVCC32:
                out.append("\tcmov", 5); out.append(cc_name((uint8_t)o.aux)); out.append("l ", 2);
                out.append(reg32(o.r2)); out.append(", ", 2); out.append(reg32(o.r1)); out.push_back('\n');
                break;
            case IR_LEA_SIB: {
                uint8_t idx = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc  = (uint8_t)(1u << ((o.aux >> 8) & 3u));
                out.append("\tleaq ", 6);
                if (o.r2 == 255u) {
                    app_i64(out, d32);
                    out.append("(, ", 3); out.append(reg64(idx)); out.append(", ", 2);
                    out.push_back((char)('0' + sc)); out.append("), ", 3); out.append(reg64(o.r1)); out.push_back('\n');
                } else {
                    if (d32 != 0) app_i64(out, d32);
                    out.push_back('('); out.append(reg64(o.r2)); out.append(", ", 2); out.append(reg64(idx)); out.append(", ", 2);
                    out.push_back((char)('0' + sc)); out.append("), ", 3); out.append(reg64(o.r1)); out.push_back('\n');
                }
                break;
            }
            // 256-bit AVX2 + FMA3 + VEX Scalar ISA
            case IR_VZEROUPPER: out.append("\tvzeroupper\n", 12); break;
            case IR_VMOVUPD_YM:
                out.append("\tvmovupd ", 9); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VMOVUPD_MY:
                out.append("\tvmovupd ", 9); app_vreg(o.r2, (o.aux & 0x10000u) == 0u); out.append(", ", 2);
                app_vmem(o.r1, d32, o.aux); out.push_back('\n'); break;
            case IR_VMOVUPS_YM:
                out.append("\tvmovups ", 9); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VMOVUPS_MY:
                out.append("\tvmovups ", 9); app_vreg(o.r2, (o.aux & 0x10000u) == 0u); out.append(", ", 2);
                app_vmem(o.r1, d32, o.aux); out.push_back('\n'); break;
            case IR_VMOVDQU_YM:
                out.append("\tvmovdqu ", 9); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VMOVDQU_MY:
                out.append("\tvmovdqu ", 9); app_vreg(o.r2, (o.aux & 0x10000u) == 0u); out.append(", ", 2);
                app_vmem(o.r1, d32, o.aux); out.push_back('\n'); break;
            case IR_VMOVSD_XM:
                out.append("\tvmovsd ", 8); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_xmm(o.r1); out.push_back('\n'); break;
            case IR_VMOVSD_MX:
                out.append("\tvmovsd ", 8); app_xmm(o.r2); out.append(", ", 2);
                app_vmem(o.r1, d32, o.aux); out.push_back('\n'); break;
            case IR_VMOVAPD_RR:
                out.append("\tvmovapd ", 9); app_vreg(o.r2, (o.aux & 0x100u) == 0u); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VBROADCASTSD_YR:
                out.append("\tvbroadcastsd ", 14); app_xmm(o.r2); out.append(", ", 2);
                app_vreg(o.r1, true); out.push_back('\n'); break;
            case IR_VBROADCASTSD_YM:
                out.append("\tvbroadcastsd ", 14); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, true); out.push_back('\n'); break;
            case IR_VBROADCASTSS_YR:
                out.append("\tvbroadcastss ", 14); app_xmm(o.r2); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VBROADCASTSS_YM:
                out.append("\tvbroadcastss ", 14); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VPBROADCASTD_YR:
                out.append("\tvpbroadcastd ", 14); app_xmm(o.r2); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VPBROADCASTD_YM:
                out.append("\tvpbroadcastd ", 14); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VPBROADCASTQ_YR:
                out.append("\tvpbroadcastq ", 14); app_xmm(o.r2); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VPBROADCASTQ_YM:
                out.append("\tvpbroadcastq ", 14); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VADDPD:       app_v3("vaddpd",       o.r1, o.r2, o.aux); break;
            case IR_VSUBPD:       app_v3("vsubpd",       o.r1, o.r2, o.aux); break;
            case IR_VMULPD:       app_v3("vmulpd",       o.r1, o.r2, o.aux); break;
            case IR_VDIVPD:       app_v3("vdivpd",       o.r1, o.r2, o.aux); break;
            case IR_VADDPS:       app_v3("vaddps",       o.r1, o.r2, o.aux); break;
            case IR_VSUBPS:       app_v3("vsubps",       o.r1, o.r2, o.aux); break;
            case IR_VMULPS:       app_v3("vmulps",       o.r1, o.r2, o.aux); break;
            case IR_VDIVPS:       app_v3("vdivps",       o.r1, o.r2, o.aux); break;
            case IR_VSQRTPD:
                out.append("\tvsqrtpd ", 9); app_vreg(o.r2, (o.aux & 0x100u) == 0u); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VSQRTPS:
                out.append("\tvsqrtps ", 9); app_vreg(o.r2, (o.aux & 0x100u) == 0u); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VFMADD231PD:  app_v3("vfmadd231pd",  o.r1, o.r2, o.aux); break;
            case IR_VFMADD213PD:  app_v3("vfmadd213pd",  o.r1, o.r2, o.aux); break;
            case IR_VFMSUB231PD:  app_v3("vfmsub231pd",  o.r1, o.r2, o.aux); break;
            case IR_VFNMADD231PD: app_v3("vfnmadd231pd", o.r1, o.r2, o.aux); break;
            case IR_VFMADD231PS:  app_v3("vfmadd231ps",  o.r1, o.r2, o.aux); break;
            case IR_VFMADD213PS:  app_v3("vfmadd213ps",  o.r1, o.r2, o.aux); break;
            case IR_VFMADD231SD:  app_v3("vfmadd231sd",  o.r1, o.r2, (o.aux & 0xFu) | 0x100u); break;
            case IR_VFMADD231SS:  app_v3("vfmadd231ss",  o.r1, o.r2, (o.aux & 0xFu) | 0x100u); break;
            case IR_VPADDD:       app_v3("vpaddd",       o.r1, o.r2, o.aux); break;
            case IR_VPSUBD:       app_v3("vpsubd",       o.r1, o.r2, o.aux); break;
            case IR_VPMULLD:      app_v3("vpmulld",      o.r1, o.r2, o.aux); break;
            case IR_VPADDQ:       app_v3("vpaddq",       o.r1, o.r2, o.aux); break;
            case IR_VPSUBQ:       app_v3("vpsubq",       o.r1, o.r2, o.aux); break;
            case IR_VPMULUDQ:     app_v3("vpmuludq",     o.r1, o.r2, o.aux); break;
            case IR_VPADDB:       app_v3("vpaddb",       o.r1, o.r2, o.aux); break;
            case IR_VPADDW:       app_v3("vpaddw",       o.r1, o.r2, o.aux); break;
            case IR_VPAND:        app_v3("vpand",        o.r1, o.r2, o.aux); break;
            case IR_VPOR:         app_v3("vpor",         o.r1, o.r2, o.aux); break;
            case IR_VPXOR:        app_v3("vpxor",        o.r1, o.r2, o.aux); break;
            case IR_VPSLLD_I:     app_vsh("vpslld",      o.r1, o.r2, (uint8_t)o.imm, o.aux); break;
            case IR_VPSRLD_I:     app_vsh("vpsrld",      o.r1, o.r2, (uint8_t)o.imm, o.aux); break;
            case IR_VPSRAD_I:     app_vsh("vpsrad",      o.r1, o.r2, (uint8_t)o.imm, o.aux); break;
            case IR_VPSLLQ_I:     app_vsh("vpsllq",      o.r1, o.r2, (uint8_t)o.imm, o.aux); break;
            case IR_VPSRLQ_I:     app_vsh("vpsrlq",      o.r1, o.r2, (uint8_t)o.imm, o.aux); break;
            case IR_VPSRLDQ_I:    app_vsh("vpsrldq",     o.r1, o.r2, (uint8_t)o.imm, o.aux); break;
            case IR_VEXTRACTF128:
                out.append("\tvextractf128 $", 15); app_u64(out, (uint8_t)o.imm); out.append(", ", 2);
                app_vreg(o.r2, true); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_VEXTRACTI128:
                out.append("\tvextracti128 $", 15); app_u64(out, (uint8_t)o.imm); out.append(", ", 2);
                app_vreg(o.r2, true); out.append(", ", 2); app_xmm(o.r1); out.push_back('\n'); break;
            case IR_VHADDPD:      app_v3("vhaddpd",      o.r1, o.r2, o.aux); break;
            case IR_VPHADDD:      app_v3("vphaddd",      o.r1, o.r2, o.aux); break;
            case IR_VPERMPD_I:
                out.append("\tvpermpd $", 10); app_u64(out, (uint8_t)o.imm); out.append(", ", 2);
                app_vreg(o.r2, true); out.append(", ", 2); app_vreg(o.r1, true); out.push_back('\n'); break;
            case IR_VPUNPCKLQDQ:  app_v3("vpunpcklqdq",  o.r1, o.r2, o.aux); break;
            case IR_VPUNPCKHQDQ:  app_v3("vpunpckhqdq",  o.r1, o.r2, o.aux); break;
            case IR_VCVTDQ2PD:
                out.append("\tvcvtdq2pd ", 11); app_xmm(o.r2); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VCVTTPD2DQ:
                out.append("\tvcvttpd2dq ", 12); app_vreg(o.r2, (o.aux & 0x100u) == 0u); out.append(", ", 2);
                app_xmm(o.r1); out.push_back('\n'); break;
            // Post-RA AVX2 Widening / Clamping / Packing / Byte-Word / Pure-VEX Scalar
            case IR_VMOVD_XR:
                out.append("\tvmovd ", 7); out.append(reg32(o.r2)); out.append(", ", 2);
                app_xmm(o.r1); out.push_back('\n'); break;
            case IR_VMOVQ_XR:
                out.append("\tvmovq ", 7); out.append(reg64(o.r2)); out.append(", ", 2);
                app_xmm(o.r1); out.push_back('\n'); break;
            case IR_VMOVD_RX:
                out.append("\tvmovd ", 7); app_xmm(o.r2); out.append(", ", 2);
                out.append(reg32(o.r1)); out.push_back('\n'); break;
            case IR_VMOVQ_RX:
                out.append("\tvmovq ", 7); app_xmm(o.r2); out.append(", ", 2);
                out.append(reg64(o.r1)); out.push_back('\n'); break;
            case IR_VMOVQ_MX:
                out.append("\tvmovq ", 7); app_xmm(o.r2); out.append(", ", 2);
                app_vmem(o.r1, d32, o.aux); out.push_back('\n'); break;
            case IR_VMOVD_MX:
                out.append("\tvmovd ", 7); app_xmm(o.r2); out.append(", ", 2);
                app_vmem(o.r1, d32, o.aux); out.push_back('\n'); break;
            case IR_VPMOVZXBD_YM:
                out.append("\tvpmovzxbd ", 11); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VPMOVSXBD_YM:
                out.append("\tvpmovsxbd ", 11); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VPMOVZXWD_YM:
                out.append("\tvpmovzxwd ", 11); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VPMOVSXWD_YM:
                out.append("\tvpmovsxwd ", 11); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VPMOVZXBW_YM:
                out.append("\tvpmovzxbw ", 11); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VPMOVSXBW_YM:
                out.append("\tvpmovsxbw ", 11); app_vmem(o.r2, d32, o.aux); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x10000u) == 0u); out.push_back('\n'); break;
            case IR_VPACKUSDW:    app_v3("vpackusdw",    o.r1, o.r2, o.aux); break;
            case IR_VPACKSSDW:    app_v3("vpackssdw",    o.r1, o.r2, o.aux); break;
            case IR_VPACKUSWB:    app_v3("vpackuswb",    o.r1, o.r2, o.aux); break;
            case IR_VPMAXSD:      app_v3("vpmaxsd",      o.r1, o.r2, o.aux); break;
            case IR_VPMINSD:      app_v3("vpminsd",      o.r1, o.r2, o.aux); break;
            case IR_VPMAXUD:      app_v3("vpmaxud",      o.r1, o.r2, o.aux); break;
            case IR_VPMINUD:      app_v3("vpminud",      o.r1, o.r2, o.aux); break;
            case IR_VPABSD:
                out.append("\tvpabsd ", 8); app_vreg(o.r2, (o.aux & 0x100u) == 0u); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VPSUBB:       app_v3("vpsubb",       o.r1, o.r2, o.aux); break;
            case IR_VPSUBW:       app_v3("vpsubw",       o.r1, o.r2, o.aux); break;
            case IR_VPSUBUSW:     app_v3("vpsubusw",     o.r1, o.r2, o.aux); break;
            case IR_VPANDN:       app_v3("vpandn",       o.r1, o.r2, o.aux); break;
            case IR_VPMADDWD:     app_v3("vpmaddwd",     o.r1, o.r2, o.aux); break;
            case IR_VPBROADCASTB_YR:
                out.append("\tvpbroadcastb ", 14); app_xmm(o.r2); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VPBROADCASTW_YR:
                out.append("\tvpbroadcastw ", 14); app_xmm(o.r2); out.append(", ", 2);
                app_vreg(o.r1, (o.aux & 0x100u) == 0u); out.push_back('\n'); break;
            case IR_VPSHUFB:      app_v3("vpshufb",      o.r1, o.r2, o.aux); break;
            case IR_VPSHUFD_I:    app_vsh("vpshufd",     o.r1, o.r2, (uint8_t)o.imm, o.aux); break;
            case IR_VPERMQ_I:
                out.append("\tvpermq $", 9); app_u64(out, (uint8_t)o.imm); out.append(", ", 2);
                app_vreg(o.r2, true); out.append(", ", 2); app_vreg(o.r1, true); out.push_back('\n'); break;
            case IR_VADDSD:       app_v3("vaddsd",       o.r1, o.r2, (o.aux & 0xFu) | 0x100u); break;
            case IR_VMULSD:       app_v3("vmulsd",       o.r1, o.r2, (o.aux & 0xFu) | 0x100u); break;
            // In-.text PIC-safe Jump-Table ISA
            case IR_JTABLE_JMP: {
                uint32_t tbl = (uint32_t)o.imm;
                out.append("\tleaq .Lir_", 11); app_u64(out, sym_id); out.push_back('_'); app_u64(out, tbl);
                out.append("(%rip), ", 8); out.append(reg64(o.r1)); out.push_back('\n');
                out.append("\tmovslq (", 9); out.append(reg64(o.r1)); out.append(", ", 2);
                out.append(reg64(o.r2)); out.append(", 4), ", 6); out.append(reg64(o.r2)); out.push_back('\n');
                app_rr("addq", reg64(o.r2), reg64(o.r1));
                out.append("\tjmp *", 6); out.append(reg64(o.r1)); out.push_back('\n');
                break;
            }
            case IR_JTABLE_TARGET: {
                uint32_t tgt = (uint32_t)o.imm;
                out.append("\t.long .Lir_", 12); app_u64(out, sym_id); out.push_back('_'); app_u64(out, tgt);
                out.append(" - .Lir_", 8); app_u64(out, sym_id); out.push_back('_'); app_u64(out, o.aux);
                out.push_back('\n');
                break;
            }
            default: break;
        }
    }
}

void append_sym_name_of(std::string& dst, const TuAsmInput& ti, const char* h_src, uint32_t sid) {
    if (sid >= ti.syms.size()) { dst.append("__gpucc_unk"); return; }
    const SymRec& s = ti.syms[sid];
    auto app_off = [&](uint32_t off, uint32_t len) {
        if (off & 0x80000000u) {
            uint32_t o = off & 0x3FFFFFFFu;
            if (o + len <= ti.synth_names.size()) { dst.append(ti.synth_names.data() + o, len); return; }
        }
        if (off & 0x40000000u) {
            uint32_t o = off & 0x3FFFFFFFu;
            if (ti.pch_src && o + len <= ti.pch_src->size()) { dst.append(ti.pch_src->data() + o, len); return; }
        }
        dst.append(h_src + off, len);
    };
    if (s.asm_name_len > 0) { app_off(s.asm_name_off, s.asm_name_len); return; }
    app_off(s.name_off, s.name_len);
}

std::string sym_name_of(const TuAsmInput& ti, const char* h_src, uint32_t sid) {
    std::string r;
    append_sym_name_of(r, ti, h_src, sid);
    return r;
}

void append_reloc_target_expr(std::string& dst, const TuAsmInput& ti, const char* h_src, const RelocRec& rr) {
    int64_t add = rr.addend;
    if (rr.target_kind == REL_SYM)         append_sym_name_of(dst, ti, h_src, rr.target_id);
    else if (rr.target_kind == REL_RODATA) { dst.append(".Lrodata_base"); add += (int64_t)rr.target_id; }
    else if (rr.target_kind == REL_DATA)   { dst.append(".Ldata_base");   add += (int64_t)rr.target_id; }
    else if (rr.target_kind == REL_BSS)    { dst.append(".Lbss_base");    add += (int64_t)rr.target_id; }
    else dst.push_back('0');
    if (add > 0) { dst.push_back('+'); app_i64(dst, add); }
    else if (add < 0) app_i64(dst, add);
}

void emit_bytes_gas(std::string& out, const uint8_t* ptr, uint32_t len) {
    uint32_t i = 0;
    while (i < len) {
        uint32_t z = i;
        while (z < len && ptr[z] == 0) z++;
        if (z - i >= 8) {
            out.append("\t.zero ", 7); app_u64(out, z - i); out.push_back('\n');
            i = z; continue;
        }
        uint32_t chunk = (len - i < 16) ? (len - i) : 16;
        out.append("\t.byte ", 7);
        for (uint32_t k = 0; k < chunk; k++) {
            if (k > 0) out.push_back(',');
            app_u64(out, ptr[i + k]);
        }
        out.push_back('\n');
        i += chunk;
    }
}

void emit_data_section_body(
    std::string& out, const TuAsmInput& ti, const char* h_src,
    const uint8_t* buf, uint32_t buf_len,
    std::vector<std::pair<uint32_t, uint32_t>>& labels,
    std::vector<RelocRec>& rels)
{
    std::sort(labels.begin(), labels.end());
    std::sort(rels.begin(), rels.end(), [](const RelocRec& a, const RelocRec& b) { return a.offset < b.offset; });
    size_t li = 0, ri = 0;
    uint32_t cur = 0;
    auto flush_labels_at = [&](uint32_t off) {
        while (li < labels.size() && labels[li].first <= off) {
            uint32_t sid = labels[li++].second;
            const SymRec& s = ti.syms[sid];
            std::string nm = sym_name_of(ti, h_src, sid);
            if (s.linkage == LINK_GLOBAL) {
                out.append(s.is_weak ? "\t.weak " : "\t.globl ");
                out.append(nm); out.push_back('\n');
            }
            out.append("\t.type ", 7); out.append(nm); out.append(", @object\n", 10);
            out.append(nm); out.append(":\n", 2);
        }
    };
    while (cur < buf_len || li < labels.size() || ri < rels.size()) {
        uint32_t next_l = (li < labels.size()) ? labels[li].first : UINT32_MAX;
        uint32_t next_r = (ri < rels.size()) ? rels[ri].offset : UINT32_MAX;
        uint32_t stop = buf_len;
        if (next_l < stop) stop = next_l;
        if (next_r < stop) stop = next_r;
        if (stop > cur && buf) { emit_bytes_gas(out, buf + cur, stop - cur); cur = stop; }
        else if (stop > cur && !buf) { out.append("\t.zero ", 7); app_u64(out, stop - cur); out.push_back('\n'); cur = stop; }
        if (next_l <= cur && li < labels.size()) { flush_labels_at(cur); continue; }
        if (next_r <= cur && ri < rels.size()) {
            const RelocRec& rr = rels[ri++];
            if (rr.offset < cur) continue;
            uint32_t rsz = (rr.type == R_X86_64_64) ? 8u : 4u;
            out.append((rsz == 8) ? "\t.quad " : "\t.long ", 7);
            append_reloc_target_expr(out, ti, h_src, rr);
            out.push_back('\n');
            cur += rsz; continue;
        }
        if (cur >= buf_len) { flush_labels_at(UINT32_MAX); break; }
    }
}

} // namespace

std::string serialize_mini_subset_to_gas(
    const MiniGasWavePack& pack,
    const MiniTuSlice& sl,
    const std::vector<uint32_t>& func_idxs,
    const std::vector<uint32_t>& alias_idxs,
    bool include_top_asm)
{
    std::string out;
    out.reserve(func_idxs.size() * 1024 + 512);
    const char* sp = pack.strs_data();
    const size_t ssz = pack.strs_size();
    const char* ap = pack.asms_data();
    const size_t asz = pack.asms_size();
    const MiniFuncDesc* funcs_p = pack.funcs_data();
    const MiniAliasDesc* aliases_p = pack.aliases_data();
    const IrOp* ops_p = pack.ops_data();

    auto app_packed_str = [&](std::string& dst, uint64_t packed) {
        uint32_t off = (uint32_t)(packed & 0xFFFFFFFFULL);
        uint32_t len = (uint32_t)(packed >> 32);
        if ((size_t)off + len <= ssz) dst.append(sp + off, len);
        else dst.append("__gpucc_unk");
    };
    auto app_mini_reloc = [&](std::string& dst, const IrOp& o) {
        int64_t add = (int32_t)o.aux;
        if (o.r2 == REL_SYM)         app_packed_str(dst, o.imm);
        else if (o.r2 == REL_RODATA) { dst.append("__gpucc_rodata"); add += (int64_t)(uint32_t)o.imm; }
        else if (o.r2 == REL_DATA)   { dst.append("__gpucc_data");   add += (int64_t)(uint32_t)o.imm; }
        else if (o.r2 == REL_BSS)    { dst.append("__gpucc_bss");    add += (int64_t)(uint32_t)o.imm; }
        else dst.push_back('0');
        if (add > 0) { dst.push_back('+'); app_i64(dst, add); }
        else if (add < 0) app_i64(dst, add);
    };
    auto app_packed_asm = [&](std::string& dst, uint64_t packed) {
        uint32_t off = (uint32_t)(packed & 0xFFFFFFFFULL);
        uint32_t len = (uint32_t)(packed >> 32);
        if ((size_t)off + len <= asz) dst.append(ap + off, len);
    };

    if (include_top_asm && sl.top_asm_len > 0 && (size_t)sl.top_asm_off + sl.top_asm_len <= asz) {
        out.append(ap + sl.top_asm_off, sl.top_asm_len);
        out.push_back('\n');
    }

    for (uint32_t fi : func_idxs) {
        const MiniFuncDesc& fd = funcs_p[sl.func_off + fi];
        if (fd.sec_len > 0 && (size_t)fd.sec_off + fd.sec_len <= ssz) {
            out.append("\t.section ", 10);
            out.append(sp + fd.sec_off, fd.sec_len);
            out.append(",\"ax\",@progbits\n", 16);
        } else {
            out.append("\t.section .text,\"ax\",@progbits\n", 31);
        }
        out.append("\t.p2align 4\n", 12);
        const char* fnm = ((size_t)fd.name_off + fd.name_len <= ssz) ? (sp + fd.name_off) : "__gpucc_fn";
        uint32_t flen = ((size_t)fd.name_off + fd.name_len <= ssz) ? fd.name_len : 10;
        if (fd.linkage == LINK_GLOBAL) {
            out.append(fd.is_weak ? "\t.weak " : "\t.globl ");
            out.append(fnm, flen); out.push_back('\n');
        }
        out.append("\t.type ", 7); out.append(fnm, flen); out.append(", @function\n", 12);
        out.append(fnm, flen); out.append(":\n", 2);

        emit_ir_func_body(
            out, fd.sym_id, sl.compile_flags, fd.used_callee_mask, fd.callee_save_base,
            ops_p + fd.op_off, fd.op_len,
            app_packed_str, app_mini_reloc, app_packed_str, app_packed_asm);

        out.append(".Lir_", 5); app_u64(out, fd.sym_id); out.append("_end:\n\t.size ", 13);
        out.append(fnm, flen); out.append(", .-", 4); out.append(fnm, flen); out.push_back('\n');
    }

    for (uint32_t ai : alias_idxs) {
        const MiniAliasDesc& ad = aliases_p[sl.alias_off + ai];
        if ((size_t)ad.name_off + ad.name_len > ssz || (size_t)ad.tgt_off + ad.tgt_len > ssz) continue;
        if (ad.linkage == LINK_GLOBAL) {
            out.append(ad.is_weak ? "\t.weak " : "\t.globl ");
            out.append(sp + ad.name_off, ad.name_len); out.push_back('\n');
        }
        out.append("\t.set ", 6); out.append(sp + ad.name_off, ad.name_len);
        out.append(", ", 2); out.append(sp + ad.tgt_off, ad.tgt_len); out.push_back('\n');
    }
    out.append("\t.section .note.GNU-stack,\"\",@progbits\n");
    return out;
}

std::string serialize_mini_tu_to_gas(const MiniGasWavePack& pack, const MiniTuSlice& sl) {
    std::vector<uint32_t> fids(sl.func_cnt), aids(sl.alias_cnt);
    for (uint32_t i = 0; i < sl.func_cnt; i++) fids[i] = i;
    for (uint32_t i = 0; i < sl.alias_cnt; i++) aids[i] = i;
    return serialize_mini_subset_to_gas(pack, sl, fids, aids, sl.top_asm_len > 0);
}

std::string serialize_tu_to_gas(const TuAsmInput& ti, const char* h_src) {
    std::string out;
    out.reserve(65536);

    for (auto& ta : ti.top_asms) {
        if (ta.first + ta.second <= ti.asm_text.size()) {
            out.append(ti.asm_text.data() + ta.first, ta.second);
            out.push_back('\n');
        }
    }
    if (!ti.rodata.empty()) {
        out.append("\t.section .rodata,\"a\",@progbits\n\t.p2align 4\n.Lrodata_base:\n");
        emit_bytes_gas(out, ti.rodata.data(), (uint32_t)ti.rodata.size());
    }
    {
        std::vector<std::pair<uint32_t, uint32_t>> dlabels;
        for (uint32_t i = 0; i < ti.syms.size(); i++) {
            const SymRec& s = ti.syms[i];
            if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && s.linkage != LINK_LOCAL && s.section == SEC_DATA)
                dlabels.push_back({(uint32_t)s.val, i});
        }
        std::vector<RelocRec> drels;
        for (const auto& rr : ti.data_relocs) if (rr.src_sec < SEC_FIRST_CUSTOM) drels.push_back(rr);
        if (!ti.data.empty() || !dlabels.empty()) {
            out.append("\t.section .data,\"aw\",@progbits\n\t.p2align 4\n.Ldata_base:\n");
            emit_data_section_body(out, ti, h_src, ti.data.data(), (uint32_t)ti.data.size(), dlabels, drels);
        }
    }
    {
        std::vector<std::pair<uint32_t, uint32_t>> blabels;
        for (uint32_t i = 0; i < ti.syms.size(); i++) {
            const SymRec& s = ti.syms[i];
            if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && s.linkage != LINK_LOCAL && s.section == SEC_BSS)
                blabels.push_back({(uint32_t)s.val, i});
        }
        if (ti.bss_size > 0 || !blabels.empty()) {
            out.append("\t.section .bss,\"aw\",@nobits\n\t.p2align 4\n.Lbss_base:\n");
            std::vector<RelocRec> empty_r;
            emit_data_section_body(out, ti, h_src, nullptr, ti.bss_size, blabels, empty_r);
        }
    }
    auto str_from_off = [&](uint32_t off, uint32_t len) -> std::string {
        if (off & 0x80000000u) {
            uint32_t so = off & 0x3FFFFFFFu;
            if (so + len <= ti.synth_names.size()) return std::string(ti.synth_names.data() + so, len);
            return "";
        }
        if (off & 0x40000000u) {
            uint32_t so = off & 0x3FFFFFFFu;
            if (ti.pch_src && so + len <= ti.pch_src->size()) return std::string(ti.pch_src->data() + so, len);
            return "";
        }
        return std::string(h_src + off, len);
    };
    for (uint32_t i = 0; i < ti.syms.size(); i++) {
        const SymRec& s = ti.syms[i];
        if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && s.linkage != LINK_LOCAL && s.section == SEC_COMMON) {
            std::string nm = (s.asm_name_len > 0)
                                 ? str_from_off(s.asm_name_off, s.asm_name_len)
                                 : str_from_off(s.name_off, s.name_len);
            if (nm.empty()) continue;
            uint32_t sz = s.body_end ? s.body_end : 4u;
            uint32_t al = (s.val > 0) ? (uint32_t)s.val : 1u;
            char cbuf[128];
            snprintf(cbuf, sizeof(cbuf), "\t.comm %s, %u, %u\n", nm.c_str(), sz, al);
            out.append(cbuf);
        }
    }
    for (uint32_t c = 0; c < ti.custom_secs.size(); c++) {
        const CustomSecRec& cs = ti.custom_secs[c];
        if (cs.is_exec) continue;
        std::string sname = str_from_off(cs.name_off, cs.name_len);
        out.append("\t.section "); out.append(sname); out.append(",\"");
        out.append(cs.is_write ? "aw" : "a"); out.append("\",");
        out.append(cs.is_nobits ? "@nobits\n" : "@progbits\n");
        out.append("\t.balign "); app_u64(out, cs.align ? cs.align : 1u); out.push_back('\n');

        std::vector<uint8_t> sec_buf;
        std::vector<std::pair<uint32_t, uint32_t>> clabels;
        std::vector<RelocRec> crels;
        std::vector<CustomDataItem> my_items;
        uint32_t off = 0;
        for (auto it : ti.cdata_items) {
            if (it.sec_idx != c) continue;
            uint32_t ial = it.align ? it.align : 1u;
            off = (off + ial - 1u) & ~(ial - 1u);
            it.sec_off = off;
            my_items.push_back(it);
            clabels.push_back({off, it.sym_id});
            off += it.size;
        }
        if (!cs.is_nobits) {
            sec_buf.assign(off, 0);
            for (const auto& it : my_items) {
                if (it.data_off != UINT32_MAX && it.data_off + it.size <= ti.data.size())
                    memcpy(sec_buf.data() + it.sec_off, ti.data.data() + it.data_off, it.size);
            }
            for (auto rr : ti.data_relocs) {
                if (rr.src_sec == SEC_FIRST_CUSTOM + c) {
                    for (const auto& it : my_items) {
                        if (it.data_off != UINT32_MAX && rr.offset >= it.data_off && rr.offset < it.data_off + it.size) {
                            rr.offset = it.sec_off + (rr.offset - it.data_off); break;
                        }
                    }
                    crels.push_back(rr);
                }
            }
        }
        emit_data_section_body(out, ti, h_src, cs.is_nobits ? nullptr : sec_buf.data(), off, clabels, crels);
    }

    auto app_full_sym = [&](std::string& dst, uint64_t sid) { append_sym_name_of(dst, ti, h_src, (uint32_t)sid); };
    auto app_full_rel = [&](std::string& dst, const IrOp& o) {
        RelocRec rr{0, (uint32_t)o.imm, (int32_t)o.aux, R_X86_64_PC32, o.r2, 0, 0};
        append_reloc_target_expr(dst, ti, h_src, rr);
    };
    auto app_full_clbl = [&](std::string& dst, uint64_t imm) {
        dst.append(str_from_off((uint32_t)(imm & 0xFFFFFFFFULL), (uint32_t)(imm >> 32)));
    };
    auto app_full_asm = [&](std::string& dst, uint64_t imm) {
        uint32_t aoff = (uint32_t)(imm & 0xFFFFFFFFULL), alen = (uint32_t)(imm >> 32);
        if (aoff + alen <= ti.asm_text.size()) dst.append(ti.asm_text.data() + aoff, alen);
    };

    for (size_t j = 0; j < ti.jobs.size(); j++) {
        const FuncJob& fj = ti.jobs[j];
        if (fj.func_flags & 16u) continue;
        const SymRec& fs = ti.syms[fj.sym_id];
        const IrFuncMeta& fm = ti.metas[j];
        if (fs.section >= SEC_FIRST_CUSTOM && (uint32_t)(fs.section - SEC_FIRST_CUSTOM) < ti.custom_secs.size()) {
            const CustomSecRec& cs = ti.custom_secs[fs.section - SEC_FIRST_CUSTOM];
            out.append("\t.section "); out.append(str_from_off(cs.name_off, cs.name_len)); out.append(",\"ax\",@progbits\n");
        } else {
            out.append("\t.section .text,\"ax\",@progbits\n");
        }
        out.append("\t.p2align 4\n");
        std::string fnm = sym_name_of(ti, h_src, fj.sym_id);
        if (fs.linkage == LINK_GLOBAL) {
            out.append(fs.is_weak ? "\t.weak " : "\t.globl ");
            out.append(fnm); out.push_back('\n');
        }
        out.append("\t.type "); out.append(fnm); out.append(", @function\n");
        out.append(fnm); out.append(":\n");
        emit_ir_func_body(
            out, fj.sym_id, ti.compile_flags, fm.used_callee_mask, fm.callee_save_base,
            ti.all_ops.data() + ti.func_op_offs[j], fm.ir_len,
            app_full_sym, app_full_rel, app_full_clbl, app_full_asm);
        out.append(".Lir_"); app_u64(out, fj.sym_id); out.append("_end:\n\t.size ");
        out.append(fnm); out.append(", .-"); out.append(fnm); out.push_back('\n');
    }

    for (uint32_t i = 0; i < ti.syms.size(); i++) {
        const SymRec& s = ti.syms[i];
        if (!s.is_alias || s.alias_len == 0) continue;
        std::string nm = sym_name_of(ti, h_src, i);
        std::string tgt = str_from_off(s.alias_off, s.alias_len);
        if (s.linkage == LINK_GLOBAL) {
            out.append(s.is_weak ? "\t.weak " : "\t.globl ");
            out.append(nm); out.push_back('\n');
        }
        out.append("\t.set "); out.append(nm); out.append(", "); out.append(tgt); out.push_back('\n');
    }
    out.append("\t.section .note.GNU-stack,\"\",@progbits\n");
    return out;
}

bool assemble_gas_to_obj(const std::string& asm_src, uint32_t uid, std::vector<uint8_t>& out_obj) {
    static std::atomic<uint32_t> seq_gen{0};
    uint32_t seq = seq_gen.fetch_add(1);
    pid_t pid = getpid();
    bool keep_s = (getenv("GPUCC_KEEP_ASM") != nullptr);

    char opath[128];
    snprintf(opath, sizeof(opath), "/dev/shm/gpucc_as_%d_%u_%u.o", (int)pid, uid, seq);

    if (keep_s) {
        char spath[128];
        snprintf(spath, sizeof(spath), "/tmp/gpucc_as_%d_%u_%u.s", (int)pid, uid, seq);
        FILE* fp = fopen(spath, "wb");
        if (fp) { fwrite(asm_src.data(), 1, asm_src.size(), fp); fclose(fp); }
    }

    int pfd[2];
    if (pipe2(pfd, O_CLOEXEC) != 0) return false;

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, pfd[0], STDIN_FILENO);
    posix_spawn_file_actions_addclose(&fa, pfd[0]);
    posix_spawn_file_actions_addclose(&fa, pfd[1]);

    char* argv[] = { (char*)"as", (char*)"--64", (char*)"-o", opath, (char*)"--", nullptr };
    pid_t cpid = -1;
    int rc = posix_spawn(&cpid, "/usr/bin/as", &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(pfd[0]);

    if (rc != 0) { close(pfd[1]); return false; }

    const char* ptr = asm_src.data();
    size_t rem = asm_src.size();
    while (rem > 0) {
        ssize_t nw = write(pfd[1], ptr, rem);
        if (nw <= 0) break;
        ptr += nw; rem -= (size_t)nw;
    }
    close(pfd[1]);

    int status = 0;
    waitpid(cpid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "gpucc: /usr/bin/as failed (status=%d) on uid=%u (set GPUCC_KEEP_ASM=1 to inspect)\n",
                WEXITSTATUS(status), uid);
        unlink(opath);
        return false;
    }

    int fd = open(opath, O_RDONLY);
    if (fd < 0) { unlink(opath); return false; }
    off_t sz = lseek(fd, 0, SEEK_END);
    lseek(fd, 0, SEEK_SET);
    out_obj.resize((size_t)(sz > 0 ? sz : 0));
    size_t got = 0;
    while (sz > 0 && got < (size_t)sz) {
        ssize_t nr = read(fd, out_obj.data() + got, (size_t)sz - got);
        if (nr <= 0) break;
        got += (size_t)nr;
    }
    out_obj.resize(got);
    close(fd);
    unlink(opath);
    return true;
}

} // namespace host_asm
