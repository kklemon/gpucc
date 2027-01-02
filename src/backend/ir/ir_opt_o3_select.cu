#include "backend/ir/ir_opt_o3_select.hpp"
#include "backend/ir/ir_loc_util.cuh"
#include "core/x86_defs.hpp"
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

struct PostProfRec {
    unsigned long long sum_clk[10];     // 0:scan 1:dse 2:sext 3:peep1 4:sib 5:cse 6:peep2 7:cfg 8:comp 9:tot
    unsigned long long peep_sub[4];     // 0:cfg_build 1:gen_kill 2:fixpt 3:bb_peep
    unsigned long long max_func_clk;
    unsigned long long max_sub_clk[9];
    unsigned long long max_warp_clk;
    uint32_t max_ir_len;
    uint32_t max_func_ir_len;
    uint32_t max_warp_jobs;
    uint32_t n_run;
    uint32_t n_gt4k;
    uint32_t max_bbs;
    uint32_t max_bblen;
    uint32_t max_fp_iters;
    uint32_t n_peep_fb;
    unsigned long long max_peep_sub[4]; // for largest fn (n >= 9000): cfg, gk, fp, bb
    uint32_t max_peep_steps;
    uint32_t max_peep_m64;
    uint32_t max_peep_rb;
};

struct CmovProfRec {
    unsigned long long sum_clk[6];      // 0:prefilt 1:cfg_live 2:sc 3:rbp 4:rew 5:wb
    unsigned long long max_func_clk;
    unsigned long long max_warp_clk;
    uint32_t max_ir_len;
    uint32_t n_entered;
    uint32_t n_cands;
    uint32_t n_changed;
};

static constexpr uint32_t MAX_CMOV_IR_OPS     = 8192u;
static constexpr uint32_t MAX_POST_RA_COMPACT = 4096u;
static constexpr uint32_t MAX_CFG_BBS         = 256u;
static constexpr uint32_t SLOT_HT_CAP         = 256u;
static constexpr uint32_t MAX_CLEAN_SLOTS     = 192u;
static constexpr uint32_t WARPS_PER_BLOCK     = 4u;
static constexpr uint32_t BLOCK_THREADS       = WARPS_PER_BLOCK * 32u;

static constexpr uint64_t H_SETJMP    = fnv1a_cstr("setjmp");
static constexpr uint64_t H__SETJMP   = fnv1a_cstr("_setjmp");
static constexpr uint64_t H_SIGSETJMP = fnv1a_cstr("__sigsetjmp");
static constexpr uint64_t H_LONGJMP   = fnv1a_cstr("longjmp");
static constexpr uint64_t H__LONGJMP  = fnv1a_cstr("_longjmp");
static constexpr uint64_t H_SIGLONGJMP= fnv1a_cstr("siglongjmp");
static constexpr uint64_t H_VFORK     = fnv1a_cstr("vfork");
static constexpr uint64_t H_ALLOCA    = fnv1a_cstr("alloca");
static constexpr uint64_t H_BALLOCA   = fnv1a_cstr("__builtin_alloca");

__device__ __forceinline__ bool is_hazard_callee_hash(uint64_t nh) {
    return nh == H_SETJMP || nh == H__SETJMP || nh == H_SIGSETJMP ||
           nh == H_LONGJMP || nh == H__LONGJMP || nh == H_SIGLONGJMP ||
           nh == H_VFORK || nh == H_ALLOCA || nh == H_BALLOCA;
}

__device__ __forceinline__ bool job_is_dead_or_dup(const FuncJob& fj) {
    if (fj.func_flags & 512u) return true; // FJ_ICF_DUP
    if (fj.func_flags & 64u)  return true; // Mini-GAS inline-asm path
    if ((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) return true; // pruned dead & not needed by ICF
    return false;
}

__device__ __forceinline__ bool is_callee_saved_gp(uint8_t r) {
    return r == RBX || r == R12 || r == R13 || r == R14 || r == R15;
}

__device__ __forceinline__ bool is_caller_scratch_gp(uint8_t r) {
    return r < 16u && r != RSP && r != RBP && !is_callee_saved_gp(r);
}

// ============================================================
// Exact x86-64 / SSE2 Register & EFLAGS Use-Def Table (all 147 IR opcodes)
// ============================================================
struct SelOpEff {
    uint16_t gu;
    uint16_t gd;
    uint16_t xu;
    uint16_t xd;
    uint8_t  fl; // bit0=writes_flags, bit1=reads_flags
};

__device__ __noinline__ SelOpEff sel_op_effects(const IrOp& o) {
    SelOpEff e{0u, 0u, 0u, 0u, 0u};
    auto gbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };
    auto xbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };

    switch (o.op) {
        case IR_NOP:
        case IR_ASM_BARRIER:
        case IR_CLABEL:
        case IR_MFENCE:
        case IR_UD2:
        case IR_JMP:
            break;
        case IR_RET:
            e.gu = gbit(RAX) | gbit(RDX) | gbit(RSP);
            e.xu = xbit(XMM0) | xbit(XMM1);
            break;
        case IR_LEAVE:
            e.gu = gbit(RBP) | gbit(RAX) | gbit(RDX);
            e.gd = gbit(RSP) | gbit(RBP);
            e.xu = xbit(XMM0) | xbit(XMM1);
            break;
        case IR_PROLOGUE_SUB_RSP:
            e.gu = gbit(RSP) | gbit(RBP);
            e.gd = gbit(RSP) | ((o.r2 != 0u || o.aux > 16u) ? gbit(R11) : 0u);
            if (o.imm != 0ULL || o.aux > 16u) e.fl = 1u;
            break;
        case IR_PUSH:
            e.gu = gbit(o.r1) | gbit(RSP);
            e.gd = gbit(RSP);
            break;
        case IR_POP:
            e.gu = gbit(RSP);
            e.gd = gbit(o.r1) | gbit(RSP);
            break;
        case IR_MOV_RR64:
        case IR_MOV_RR32:
        case IR_MOVSX_RR8:
        case IR_MOVZX_RR8:
        case IR_MOVSX_RR16:
        case IR_MOVZX_RR16:
        case IR_MOVSXD_RR:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            break;
        case IR_MOV_RI64:
        case IR_MOV_RI32:
            e.gd = gbit(o.r1);
            // CRITICAL: mov_ri64/32 with imm == 0 lowers to `xor r32, r32` which CLOBBERS EFLAGS!
            if (o.imm == 0ULL) e.fl = 1u;
            break;
        case IR_MOV_RM64:
        case IR_MOV_RM32:
        case IR_MOVSXD_RM:
        case IR_MOVSX_RM8:
        case IR_MOVZX_RM8:
        case IR_MOVSX_RM16:
        case IR_MOVZX_RM16:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            break;
        case IR_MOV_MR64:
        case IR_MOV_MR32:
        case IR_MOV_MR16:
        case IR_MOV_MR8:
            e.gu = gbit(o.r1) | gbit(o.r2);
            break;
        case IR_LEA:
            if (o.r2 != 255u) e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            break;
        case IR_LEA_RIP_RELOC:
        case IR_MOV_RIP_GOT:
        case IR_MOV_SYM_32S:
            e.gd = gbit(o.r1);
            break;
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_IMUL_RR32:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_XOR_RR64:
        case IR_XOR_RR32:
            e.gu = (o.r1 == o.r2) ? 0u : (uint16_t)(gbit(o.r1) | gbit(o.r2));
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_CMP_RR64: case IR_TEST_RR64:
        case IR_CMP_RR32: case IR_TEST_RR32:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.fl = 1u;
            break;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_CMP_RI64:
        case IR_CMP_RI32:
            e.gu = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_IMUL_RRI64:
        case IR_IMUL_RRI32:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_CQO:
        case IR_CDQ:
            e.gu = gbit(RAX);
            e.gd = gbit(RDX);
            break;
        case IR_IDIV64: case IR_DIV64:
        case IR_IDIV32: case IR_DIV32:
            e.gu = gbit(RAX) | gbit(RDX) | gbit(o.r1);
            e.gd = gbit(RAX) | gbit(RDX);
            e.fl = 1u;
            break;
        case IR_MUL64:
        case IR_IMUL64:
            e.gu = gbit(RAX) | gbit(o.r1);
            e.gd = gbit(RAX) | gbit(RDX);
            e.fl = 1u;
            break;
        case IR_NEG64: case IR_NEG32:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_NOT64: case IR_NOT32:
        case IR_BSWAP32: case IR_BSWAP64:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            break;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_ROL_CL64: case IR_ROR_CL64: case IR_ROL_CL32: case IR_ROR_CL32:
            e.gu = gbit(o.r1) | gbit(RCX);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I64: case IR_ROR_I64: case IR_ROL_I32: case IR_ROR_I32:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_CMOVCC64:
        case IR_CMOVCC32:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 2u;
            break;
        case IR_LEA_SIB:
            e.gu = ((o.r2 < 16u) ? gbit(o.r2) : 0u) | gbit((uint8_t)(o.aux & 0xFFu));
            e.gd = gbit(o.r1);
            break;
        case IR_SETCC:
            e.gd = gbit(o.r2);
            e.fl = 2u;
            break;
        case IR_JCC:
            e.fl = 2u;
            break;
        case IR_CALL_SYM:
            e.gu = gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
            e.gd = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
            e.xu = 0x00FFu;
            e.xd = 0xFFFFu;
            e.fl = 1u;
            break;
        case IR_CALL_R64:
            if (o.r2 == 1u) {
                e.gu = 0xFFFFu; e.xu = 0xFFFFu; e.fl = 2u;
            } else {
                e.gu = gbit(o.r1) | gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
                e.gd = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
                e.xu = 0x00FFu;
                e.xd = 0xFFFFu;
                e.fl = 1u;
            }
            break;
        case IR_REP_MOVSB:
            e.gu = gbit(RDI) | gbit(RSI) | gbit(RCX);
            e.gd = gbit(RDI) | gbit(RSI) | gbit(RCX);
            break;
        case IR_REP_STOSB:
            e.gu = gbit(RAX) | gbit(RDI) | gbit(RCX);
            e.gd = gbit(RDI) | gbit(RCX);
            break;
        case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_POPCNT32: case IR_POPCNT64:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_MOVSD_RR: case IR_MOVSS_RR:
        case IR_CVTSS2SD: case IR_CVTSD2SS:
            e.xu = xbit(o.r2);
            e.xd = xbit(o.r1);
            break;
        case IR_MOVSD_XM: case IR_MOVSS_XM:
            e.gu = gbit(o.r2);
            e.xd = xbit(o.r1);
            break;
        case IR_MOVSD_MX: case IR_MOVSS_MX:
            e.gu = gbit(o.r1);
            e.xu = xbit(o.r2);
            break;
        case IR_MOVQ_XR: case IR_MOVD_XR:
        case IR_CVTSI2SD64: case IR_CVTSI2SS64:
            e.gu = gbit(o.r2);
            e.xd = xbit(o.r1);
            break;
        case IR_MOVQ_RX: case IR_MOVD_RX:
        case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
            e.xu = xbit(o.r2);
            e.gd = gbit(o.r1);
            break;
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
            e.xu = xbit(o.r1) | xbit(o.r2);
            e.xd = xbit(o.r1);
            break;
        case IR_UCOMISD: case IR_UCOMISS:
            e.xu = xbit(o.r1) | xbit(o.r2);
            e.fl = 1u;
            break;
        case IR_PXOR_XX:
            e.xu = (o.r1 == o.r2) ? 0u : (uint16_t)(xbit(o.r1) | xbit(o.r2));
            e.xd = xbit(o.r1);
            break;
        case IR_XCHG_MR:
        case IR_LOCK_XADD_MR:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            if (o.op == IR_LOCK_XADD_MR) e.fl = 1u;
            break;
        case IR_LOCK_CMPXCHG_MR:
            e.gu = gbit(RAX) | gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(RAX);
            e.fl = 1u;
            break;
        case IR_LEA_TLS:
            e.gd = gbit(RAX) | gbit(o.r1);
            e.fl = 1u;
            break;
        default:
            e.gu = 0xFFFFu; e.gd = 0xFFFFu;
            e.xu = 0xFFFFu; e.xd = 0xFFFFu;
            e.fl = 3u;
            break;
    }
    return e;
}

// ============================================================
// Fast O(1) __constant__ LUT for sel_op_effects & Opcode Predicates
// (100% semantically identical to sel_op_effects across all 256 opcodes)
// ============================================================
static constexpr uint16_t SL_GU1  = 1u << 0;
static constexpr uint16_t SL_GU2  = 1u << 1;
static constexpr uint16_t SL_GD1  = 1u << 2;
static constexpr uint16_t SL_GD2  = 1u << 3;
static constexpr uint16_t SL_XU1  = 1u << 4;
static constexpr uint16_t SL_XU2  = 1u << 5;
static constexpr uint16_t SL_XD1  = 1u << 6;
static constexpr uint16_t SL_WF   = 1u << 7;
static constexpr uint16_t SL_RF   = 1u << 8;
static constexpr uint16_t SL_CL   = 1u << 9;
static constexpr uint16_t SL_SIB  = 1u << 10;
static constexpr uint16_t SL_ZIMM = 1u << 11;
static constexpr uint16_t SL_XGP  = 1u << 12;
static constexpr uint16_t SL_XXM  = 1u << 13;
static constexpr uint16_t SL_ALL  = 1u << 14;
static constexpr uint16_t SL_SPEC = 1u << 15;

struct SelOpLut {
    uint16_t t[256];
    constexpr SelOpLut() : t{} {
        for (int i = 0; i < 256; i++) t[i] = SL_ALL;
        t[IR_NOP] = 0u; t[IR_ASM_BARRIER] = 0u; t[IR_CLABEL] = 0u;
        t[IR_MFENCE] = 0u; t[IR_UD2] = 0u; t[IR_JMP] = 0u;
        t[IR_RET]   = SL_SPEC;
        t[IR_LEAVE] = SL_SPEC;
        t[IR_PROLOGUE_SUB_RSP] = SL_SPEC;
        t[IR_PUSH]  = SL_GU1 | SL_SPEC;
        t[IR_POP]   = SL_GD1 | SL_SPEC;
        t[IR_MOV_RR64] = SL_GU2 | SL_GD1; t[IR_MOV_RR32] = SL_GU2 | SL_GD1;
        t[IR_MOVSX_RR8] = SL_GU2 | SL_GD1; t[IR_MOVZX_RR8] = SL_GU2 | SL_GD1;
        t[IR_MOVSX_RR16] = SL_GU2 | SL_GD1; t[IR_MOVZX_RR16] = SL_GU2 | SL_GD1;
        t[IR_MOVSXD_RR] = SL_GU2 | SL_GD1;
        t[IR_MOV_RI64] = SL_GD1 | SL_ZIMM; t[IR_MOV_RI32] = SL_GD1 | SL_ZIMM;
        t[IR_MOV_RM64] = SL_GU2 | SL_GD1; t[IR_MOV_RM32] = SL_GU2 | SL_GD1;
        t[IR_MOVSXD_RM] = SL_GU2 | SL_GD1;
        t[IR_MOVSX_RM8] = SL_GU2 | SL_GD1; t[IR_MOVZX_RM8] = SL_GU2 | SL_GD1;
        t[IR_MOVSX_RM16] = SL_GU2 | SL_GD1; t[IR_MOVZX_RM16] = SL_GU2 | SL_GD1;
        t[IR_MOV_MR64] = SL_GU1 | SL_GU2; t[IR_MOV_MR32] = SL_GU1 | SL_GU2;
        t[IR_MOV_MR16] = SL_GU1 | SL_GU2; t[IR_MOV_MR8]  = SL_GU1 | SL_GU2;
        t[IR_LEA] = SL_GU2 | SL_GD1;
        t[IR_LEA_RIP_RELOC] = SL_GD1; t[IR_MOV_RIP_GOT] = SL_GD1; t[IR_MOV_SYM_32S] = SL_GD1;
        t[IR_ADD_RR64] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_SUB_RR64] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_AND_RR64] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_OR_RR64]  = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_IMUL_RR64]= SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_ADD_RR32] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_SUB_RR32] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_AND_RR32] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_OR_RR32]  = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_IMUL_RR32]= SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_XOR_RR64] = SL_GD1 | SL_WF | SL_XGP;
        t[IR_XOR_RR32] = SL_GD1 | SL_WF | SL_XGP;
        t[IR_CMP_RR64] = SL_GU1 | SL_GU2 | SL_WF; t[IR_TEST_RR64] = SL_GU1 | SL_GU2 | SL_WF;
        t[IR_CMP_RR32] = SL_GU1 | SL_GU2 | SL_WF; t[IR_TEST_RR32] = SL_GU1 | SL_GU2 | SL_WF;
        t[IR_ADD_RI64] = SL_GU1 | SL_GD1 | SL_WF; t[IR_OR_RI64]  = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_AND_RI64] = SL_GU1 | SL_GD1 | SL_WF; t[IR_SUB_RI64] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_XOR_RI64] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_ADD_RI32] = SL_GU1 | SL_GD1 | SL_WF; t[IR_OR_RI32]  = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_AND_RI32] = SL_GU1 | SL_GD1 | SL_WF; t[IR_SUB_RI32] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_XOR_RI32] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_CMP_RI64] = SL_GU1 | SL_WF; t[IR_CMP_RI32] = SL_GU1 | SL_WF;
        t[IR_IMUL_RRI64] = SL_GU2 | SL_GD1 | SL_WF; t[IR_IMUL_RRI32] = SL_GU2 | SL_GD1 | SL_WF;
        t[IR_CQO] = SL_SPEC; t[IR_CDQ] = SL_SPEC;
        t[IR_IDIV64] = SL_GU1 | SL_WF | SL_SPEC; t[IR_DIV64] = SL_GU1 | SL_WF | SL_SPEC;
        t[IR_IDIV32] = SL_GU1 | SL_WF | SL_SPEC; t[IR_DIV32] = SL_GU1 | SL_WF | SL_SPEC;
        t[IR_MUL64]  = SL_GU1 | SL_WF | SL_SPEC; t[IR_IMUL64] = SL_GU1 | SL_WF | SL_SPEC;
        t[IR_NEG64] = SL_GU1 | SL_GD1 | SL_WF; t[IR_NEG32] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_NOT64] = SL_GU1 | SL_GD1; t[IR_NOT32] = SL_GU1 | SL_GD1;
        t[IR_BSWAP32] = SL_GU1 | SL_GD1; t[IR_BSWAP64] = SL_GU1 | SL_GD1;
        t[IR_SHL_CL64] = SL_GU1 | SL_GD1 | SL_WF | SL_CL; t[IR_SHR_CL64] = SL_GU1 | SL_GD1 | SL_WF | SL_CL;
        t[IR_SAR_CL64] = SL_GU1 | SL_GD1 | SL_WF | SL_CL; t[IR_SHL_CL32] = SL_GU1 | SL_GD1 | SL_WF | SL_CL;
        t[IR_SHR_CL32] = SL_GU1 | SL_GD1 | SL_WF | SL_CL; t[IR_SAR_CL32] = SL_GU1 | SL_GD1 | SL_WF | SL_CL;
        t[IR_ROL_CL64] = SL_GU1 | SL_GD1 | SL_WF | SL_CL; t[IR_ROR_CL64] = SL_GU1 | SL_GD1 | SL_WF | SL_CL;
        t[IR_ROL_CL32] = SL_GU1 | SL_GD1 | SL_WF | SL_CL; t[IR_ROR_CL32] = SL_GU1 | SL_GD1 | SL_WF | SL_CL;
        t[IR_SHL_I64] = SL_GU1 | SL_GD1 | SL_WF; t[IR_SHR_I64] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_SAR_I64] = SL_GU1 | SL_GD1 | SL_WF; t[IR_SHL_I32] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_SHR_I32] = SL_GU1 | SL_GD1 | SL_WF; t[IR_SAR_I32] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_ROL_I64] = SL_GU1 | SL_GD1 | SL_WF; t[IR_ROR_I64] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_ROL_I32] = SL_GU1 | SL_GD1 | SL_WF; t[IR_ROR_I32] = SL_GU1 | SL_GD1 | SL_WF;
        t[IR_CMOVCC64] = SL_GU1 | SL_GU2 | SL_GD1 | SL_RF;
        t[IR_CMOVCC32] = SL_GU1 | SL_GU2 | SL_GD1 | SL_RF;
        t[IR_LEA_SIB]  = SL_GU2 | SL_GD1 | SL_SIB;
        t[IR_SETCC]    = SL_GD2 | SL_RF;
        t[IR_JCC]      = SL_RF;
        t[IR_CALL_SYM] = SL_SPEC;
        t[IR_CALL_R64] = SL_SPEC;
        t[IR_REP_MOVSB] = SL_SPEC;
        t[IR_REP_STOSB] = SL_SPEC;
        t[IR_BSR32] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF; t[IR_BSR64] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_BSF32] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF; t[IR_BSF64] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_POPCNT32] = SL_GU2 | SL_GD1 | SL_WF; t[IR_POPCNT64] = SL_GU2 | SL_GD1 | SL_WF;
        t[IR_MOVSD_RR] = SL_XU2 | SL_XD1; t[IR_MOVSS_RR] = SL_XU2 | SL_XD1;
        t[IR_CVTSS2SD] = SL_XU2 | SL_XD1; t[IR_CVTSD2SS] = SL_XU2 | SL_XD1;
        t[IR_MOVSD_XM] = SL_GU2 | SL_XD1; t[IR_MOVSS_XM] = SL_GU2 | SL_XD1;
        t[IR_MOVSD_MX] = SL_GU1 | SL_XU2; t[IR_MOVSS_MX] = SL_GU1 | SL_XU2;
        t[IR_MOVQ_XR]  = SL_GU2 | SL_XD1; t[IR_MOVD_XR]  = SL_GU2 | SL_XD1;
        t[IR_CVTSI2SD64] = SL_GU2 | SL_XD1; t[IR_CVTSI2SS64] = SL_GU2 | SL_XD1;
        t[IR_MOVQ_RX]  = SL_XU2 | SL_GD1; t[IR_MOVD_RX]  = SL_XU2 | SL_GD1;
        t[IR_CVTTSD2SI64] = SL_XU2 | SL_GD1; t[IR_CVTTSS2SI64] = SL_XU2 | SL_GD1;
        t[IR_ADDSD] = SL_XU1 | SL_XU2 | SL_XD1; t[IR_SUBSD] = SL_XU1 | SL_XU2 | SL_XD1;
        t[IR_MULSD] = SL_XU1 | SL_XU2 | SL_XD1; t[IR_DIVSD] = SL_XU1 | SL_XU2 | SL_XD1;
        t[IR_ADDSS] = SL_XU1 | SL_XU2 | SL_XD1; t[IR_SUBSS] = SL_XU1 | SL_XU2 | SL_XD1;
        t[IR_MULSS] = SL_XU1 | SL_XU2 | SL_XD1; t[IR_DIVSS] = SL_XU1 | SL_XU2 | SL_XD1;
        t[IR_UCOMISD] = SL_XU1 | SL_XU2 | SL_WF; t[IR_UCOMISS] = SL_XU1 | SL_XU2 | SL_WF;
        t[IR_PXOR_XX] = SL_XD1 | SL_XXM;
        t[IR_XCHG_MR] = SL_GU1 | SL_GU2 | SL_GD1;
        t[IR_LOCK_XADD_MR] = SL_GU1 | SL_GU2 | SL_GD1 | SL_WF;
        t[IR_LOCK_CMPXCHG_MR] = SL_GU1 | SL_GU2 | SL_WF | SL_SPEC;
        t[IR_LEA_TLS] = SL_GD1 | SL_WF | SL_SPEC;
    }
};

__constant__ SelOpLut c_sel_eff;

// Secondary 512-byte __constant__ property LUT for branchless opcode classification
static constexpr uint16_t SP_CTRL_FLOW    = 1u << 0;
static constexpr uint16_t SP_READS_LO32   = 1u << 1; // always true for post_ra_op_reads_lo32_only
static constexpr uint16_t SP_ZEXT32       = 1u << 2; // always true for is_zext32_producer
static constexpr uint16_t SP_CSE_RESET    = 1u << 3; // resets state in post_ra_load_cse_warp
static constexpr uint16_t SP_GP_LOAD      = 1u << 4;
static constexpr uint16_t SP_XMM_LOAD     = 1u << 5;
static constexpr uint16_t SP_GP_STORE     = 1u << 6;
static constexpr uint16_t SP_XMM_STORE    = 1u << 7;
static constexpr uint16_t SP_W_SHIFT      = 8u;      // bits 8..11 = mem width (0/1/2/4/8)
static constexpr uint16_t SP_COMM64       = 1u << 12;
static constexpr uint16_t SP_COMM32       = 1u << 13;
static constexpr uint16_t SP_INPL64       = 1u << 14;
static constexpr uint16_t SP_INPL32       = 1u << 15;

struct SelPropLut {
    uint16_t t[256];
    constexpr SelPropLut() : t{} {
        // Control flow
        t[IR_JMP] |= SP_CTRL_FLOW | SP_CSE_RESET;
        t[IR_JCC] |= SP_CTRL_FLOW;
        t[IR_RET] |= SP_CTRL_FLOW | SP_CSE_RESET;
        t[IR_LEAVE] |= SP_CTRL_FLOW;
        t[IR_UD2] |= SP_CTRL_FLOW | SP_CSE_RESET;
        t[IR_CALL_SYM] |= SP_CTRL_FLOW | SP_CSE_RESET;
        t[IR_CALL_R64] |= SP_CTRL_FLOW | SP_CSE_RESET;
        t[IR_INLINE_ASM] |= SP_CTRL_FLOW | SP_CSE_RESET;
        t[IR_RAW_BYTES] |= SP_CTRL_FLOW | SP_CSE_RESET;
        t[IR_ASM_BARRIER] |= SP_CTRL_FLOW | SP_CSE_RESET;
        t[IR_LOCK_XADD_MR] |= SP_CSE_RESET;
        t[IR_LOCK_CMPXCHG_MR] |= SP_CSE_RESET;
        t[IR_XCHG_MR] |= SP_CSE_RESET;
        t[IR_REP_MOVSB] |= SP_CSE_RESET;
        t[IR_REP_STOSB] |= SP_CSE_RESET;
        t[IR_LEA_TLS] |= SP_CSE_RESET;

        // Loads
        t[IR_MOV_RM64]   |= SP_GP_LOAD | (8u << SP_W_SHIFT);
        t[IR_MOV_RM32]   |= SP_GP_LOAD | (4u << SP_W_SHIFT) | SP_ZEXT32;
        t[IR_MOVSXD_RM]  |= SP_GP_LOAD | (4u << SP_W_SHIFT);
        t[IR_MOVSX_RM16] |= SP_GP_LOAD | (2u << SP_W_SHIFT);
        t[IR_MOVZX_RM16] |= SP_GP_LOAD | (2u << SP_W_SHIFT) | SP_ZEXT32;
        t[IR_MOVSX_RM8]  |= SP_GP_LOAD | (1u << SP_W_SHIFT);
        t[IR_MOVZX_RM8]  |= SP_GP_LOAD | (1u << SP_W_SHIFT) | SP_ZEXT32;
        t[IR_MOVSD_XM]   |= SP_XMM_LOAD | (8u << SP_W_SHIFT);
        t[IR_MOVSS_XM]   |= SP_XMM_LOAD | (4u << SP_W_SHIFT);

        // Stores
        t[IR_MOV_MR64] |= SP_GP_STORE | (8u << SP_W_SHIFT);
        t[IR_MOV_MR32] |= SP_GP_STORE | (4u << SP_W_SHIFT);
        t[IR_MOV_MR16] |= SP_GP_STORE | (2u << SP_W_SHIFT);
        t[IR_MOV_MR8]  |= SP_GP_STORE | (1u << SP_W_SHIFT);
        t[IR_MOVSD_MX] |= SP_XMM_STORE | (8u << SP_W_SHIFT);
        t[IR_MOVSS_MX] |= SP_XMM_STORE | (4u << SP_W_SHIFT);

        // Commutative & Inplace GP64
        t[IR_ADD_RR64] |= SP_COMM64 | SP_INPL64; t[IR_AND_RR64] |= SP_COMM64 | SP_INPL64;
        t[IR_OR_RR64]  |= SP_COMM64 | SP_INPL64; t[IR_XOR_RR64] |= SP_COMM64 | SP_INPL64;
        t[IR_IMUL_RR64]|= SP_COMM64 | SP_INPL64;
        t[IR_SUB_RR64] |= SP_INPL64;
        t[IR_ADD_RI64] |= SP_INPL64; t[IR_SUB_RI64] |= SP_INPL64; t[IR_AND_RI64] |= SP_INPL64;
        t[IR_OR_RI64]  |= SP_INPL64; t[IR_XOR_RI64] |= SP_INPL64;
        t[IR_SHL_I64]  |= SP_INPL64; t[IR_SHR_I64]  |= SP_INPL64; t[IR_SAR_I64]  |= SP_INPL64;
        t[IR_ROL_I64]  |= SP_INPL64; t[IR_ROR_I64]  |= SP_INPL64;
        t[IR_NEG64]    |= SP_INPL64; t[IR_NOT64]    |= SP_INPL64; t[IR_BSWAP64]  |= SP_INPL64;

        // Commutative & Inplace GP32 + ZEXT32 + READS_LO32
        t[IR_ADD_RR32] |= SP_COMM32 | SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_AND_RR32] |= SP_COMM32 | SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_OR_RR32]  |= SP_COMM32 | SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_XOR_RR32] |= SP_COMM32 | SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_IMUL_RR32]|= SP_COMM32 | SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_SUB_RR32] |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_ADD_RI32] |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_SUB_RI32] |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_AND_RI32] |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_OR_RI32]  |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_XOR_RI32] |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_SHL_I32]  |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_SHR_I32]  |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_SAR_I32]  |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_ROL_I32]  |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_ROR_I32]  |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_NEG32]    |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_NOT32]    |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;
        t[IR_BSWAP32]  |= SP_INPL32 | SP_ZEXT32 | SP_READS_LO32;

        // Additional ZEXT32
        t[IR_MOV_RR32]   |= SP_ZEXT32 | SP_READS_LO32;
        t[IR_MOV_RI32]   |= SP_ZEXT32;
        t[IR_MOVZX_RR8]  |= SP_ZEXT32 | SP_READS_LO32;
        t[IR_MOVZX_RR16] |= SP_ZEXT32 | SP_READS_LO32;
        t[IR_IMUL_RRI32] |= SP_ZEXT32 | SP_READS_LO32;
        t[IR_POPCNT32]   |= SP_ZEXT32 | SP_READS_LO32;
        t[IR_CMOVCC32]   |= SP_ZEXT32 | SP_READS_LO32;

        // Additional READS_LO32
        t[IR_CMP_RR32]   |= SP_READS_LO32; t[IR_TEST_RR32] |= SP_READS_LO32;
        t[IR_CMP_RI32]   |= SP_READS_LO32;
        t[IR_BSR32]      |= SP_READS_LO32; t[IR_BSF32]     |= SP_READS_LO32;
        t[IR_SHL_CL32]   |= SP_READS_LO32; t[IR_SHR_CL32]  |= SP_READS_LO32;
        t[IR_SAR_CL32]   |= SP_READS_LO32; t[IR_ROL_CL32]  |= SP_READS_LO32;
        t[IR_ROR_CL32]   |= SP_READS_LO32;
        t[IR_MOVSXD_RR]  |= SP_READS_LO32;
        t[IR_MOVSX_RR8]  |= SP_READS_LO32; t[IR_MOVSX_RR16] |= SP_READS_LO32;
        t[IR_MOVD_XR]    |= SP_READS_LO32;
        t[IR_CDQ]        |= SP_READS_LO32; t[IR_IDIV32]    |= SP_READS_LO32;
        t[IR_DIV32]      |= SP_READS_LO32;
    }
};

__constant__ SelPropLut c_sel_props;

__device__ __noinline__ SelOpEff sel_op_effects_special(const IrOp& o, uint16_t d, uint16_t g1) {
    SelOpEff e{0u, 0u, 0u, 0u, 0u};
    if (d & SL_ALL) {
        e.gu = 0xFFFFu; e.gd = 0xFFFFu;
        e.xu = 0xFFFFu; e.xd = 0xFFFFu;
        e.fl = 3u;
        return e;
    }
    auto gbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };
    auto xbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };
    switch (o.op) {
        case IR_RET:
            e.gu = gbit(RAX) | gbit(RDX) | gbit(RSP);
            e.xu = xbit(XMM0) | xbit(XMM1);
            break;
        case IR_LEAVE:
            e.gu = gbit(RBP) | gbit(RAX) | gbit(RDX);
            e.gd = gbit(RSP) | gbit(RBP);
            e.xu = xbit(XMM0) | xbit(XMM1);
            break;
        case IR_PROLOGUE_SUB_RSP:
            e.gu = gbit(RSP) | gbit(RBP);
            e.gd = gbit(RSP) | ((o.r2 != 0u || o.aux > 16u) ? gbit(R11) : 0u);
            if (o.imm != 0ULL || o.aux > 16u) e.fl = 1u;
            break;
        case IR_PUSH:
            e.gu = g1 | gbit(RSP);
            e.gd = gbit(RSP);
            break;
        case IR_POP:
            e.gu = gbit(RSP);
            e.gd = g1 | gbit(RSP);
            break;
        case IR_CQO:
        case IR_CDQ:
            e.gu = gbit(RAX);
            e.gd = gbit(RDX);
            break;
        case IR_IDIV64: case IR_DIV64:
        case IR_IDIV32: case IR_DIV32:
            e.gu = gbit(RAX) | gbit(RDX) | g1;
            e.gd = gbit(RAX) | gbit(RDX);
            e.fl = 1u;
            break;
        case IR_MUL64:
        case IR_IMUL64:
            e.gu = gbit(RAX) | g1;
            e.gd = gbit(RAX) | gbit(RDX);
            e.fl = 1u;
            break;
        case IR_CALL_SYM:
            e.gu = gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
            e.gd = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
            e.xu = 0x00FFu;
            e.xd = 0xFFFFu;
            e.fl = 1u;
            break;
        case IR_CALL_R64:
            if (o.r2 == 1u) {
                e.gu = 0xFFFFu; e.xu = 0xFFFFu; e.fl = 2u;
            } else {
                e.gu = g1 | gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
                e.gd = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
                e.xu = 0x00FFu;
                e.xd = 0xFFFFu;
                e.fl = 1u;
            }
            break;
        case IR_REP_MOVSB:
            e.gu = gbit(RDI) | gbit(RSI) | gbit(RCX);
            e.gd = gbit(RDI) | gbit(RSI) | gbit(RCX);
            break;
        case IR_REP_STOSB:
            e.gu = gbit(RAX) | gbit(RDI) | gbit(RCX);
            e.gd = gbit(RDI) | gbit(RCX);
            break;
        case IR_LOCK_CMPXCHG_MR: {
            uint16_t g2 = (o.r2 < 16u) ? (uint16_t)(1u << o.r2) : 0u;
            e.gu = gbit(RAX) | g1 | g2;
            e.gd = gbit(RAX);
            e.fl = 1u;
            break;
        }
        case IR_LEA_TLS:
            e.gd = gbit(RAX) | g1;
            e.fl = 1u;
            break;
        default:
            e.gu = 0xFFFFu; e.gd = 0xFFFFu;
            e.xu = 0xFFFFu; e.xd = 0xFFFFu;
            e.fl = 3u;
            break;
    }
    return e;
}

__device__ __forceinline__ SelOpEff sel_op_effects_fast(const IrOp& o) {
    uint16_t d = c_sel_eff.t[o.op];
    uint16_t g1 = (o.r1 < 16u) ? (uint16_t)(1u << o.r1) : 0u;
    if (__builtin_expect((d & (SL_ALL | SL_SPEC)) != 0u, 0)) {
        return sel_op_effects_special(o, d, g1);
    }
    uint16_t g2 = (o.r2 < 16u) ? (uint16_t)(1u << o.r2) : 0u;
    SelOpEff e{};
    e.gu = ((d & SL_GU1) ? g1 : 0u) | ((d & SL_GU2) ? g2 : 0u);
    e.gd = ((d & SL_GD1) ? g1 : 0u) | ((d & SL_GD2) ? g2 : 0u);
    e.xu = ((d & SL_XU1) ? g1 : 0u) | ((d & SL_XU2) ? g2 : 0u);
    e.xd = ((d & SL_XD1) ? g1 : 0u);
    e.fl = (uint8_t)((d >> 7) & 3u);
    if (__builtin_expect((d & (SL_CL | SL_SIB | SL_ZIMM | SL_XGP | SL_XXM)) != 0u, 0)) {
        if (d & SL_CL)   e.gu |= (uint16_t)(1u << RCX);
        if (d & SL_SIB)  { uint8_t ix = (uint8_t)(o.aux & 0xFFu); if (ix < 16u) e.gu |= (uint16_t)(1u << ix); }
        if ((d & SL_ZIMM) && o.imm == 0ULL) e.fl |= 1u;
        if ((d & SL_XGP)  && o.r1 != o.r2)  e.gu |= (uint16_t)(g1 | g2);
        if ((d & SL_XXM)  && o.r1 != o.r2)  e.xu |= (uint16_t)(g1 | g2);
    }
    return e;
}

__device__ __forceinline__ bool is_ctrl_flow_fast(uint8_t op) {
    return (c_sel_props.t[op] & SP_CTRL_FLOW) != 0u;
}
__device__ __forceinline__ bool is_zext32_fast(const IrOp& o) {
    return ((c_sel_props.t[o.op] & SP_ZEXT32) != 0u) || (o.op == IR_MOV_RI64 && (o.imm >> 32) == 0ULL);
}
__device__ __forceinline__ bool op_reads_lo32_only_fast(const IrOp& o, uint8_t reg) {
    if (c_sel_props.t[o.op] & SP_READS_LO32) return true;
    uint8_t op = o.op;
    if (op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8) return (o.r1 != reg && o.r2 == reg);
    if (op == IR_SHL_CL64 || op == IR_SHR_CL64 || op == IR_SAR_CL64 || op == IR_ROL_CL64 || op == IR_ROR_CL64) {
        return (reg == RCX && o.r1 != RCX);
    }
    return false;
}
[[maybe_unused]] __device__ __forceinline__ bool is_gp_load_fast(uint8_t op, uint8_t& out_w) {
    uint16_t p = c_sel_props.t[op];
    out_w = (uint8_t)((p >> SP_W_SHIFT) & 0xFu);
    return (p & SP_GP_LOAD) != 0u;
}
__device__ __forceinline__ bool is_any_load_fast(uint8_t op, uint8_t& out_w, bool& out_xmm) {
    uint16_t p = c_sel_props.t[op];
    out_w = (uint8_t)((p >> SP_W_SHIFT) & 0xFu);
    out_xmm = (p & SP_XMM_LOAD) != 0u;
    return (p & (SP_GP_LOAD | SP_XMM_LOAD)) != 0u;
}
__device__ __forceinline__ bool is_any_store_fast(uint8_t op, uint8_t& out_w, bool& out_xmm) {
    uint16_t p = c_sel_props.t[op];
    out_w = (uint8_t)((p >> SP_W_SHIFT) & 0xFu);
    out_xmm = (p & SP_XMM_STORE) != 0u;
    return (p & (SP_GP_STORE | SP_XMM_STORE)) != 0u;
}

__device__ __forceinline__ IrOp ld_irop(const IrOp* p) {
    uint4 v = *reinterpret_cast<const uint4*>(p);
    IrOp o;
    *reinterpret_cast<uint4*>(&o) = v;
    return o;
}

__device__ __forceinline__ bool is_gp_load_op(uint8_t op, uint8_t& out_w) {
    switch (op) {
        case IR_MOV_RM64:   out_w = 8u; return true;
        case IR_MOV_RM32:
        case IR_MOVSXD_RM:  out_w = 4u; return true;
        case IR_MOVSX_RM16:
        case IR_MOVZX_RM16: out_w = 2u; return true;
        case IR_MOVSX_RM8:
        case IR_MOVZX_RM8:  out_w = 1u; return true;
        default:            out_w = 0u; return false;
    }
}

__device__ __forceinline__ bool is_any_mem_load(uint8_t op, uint8_t& out_w, bool& out_xmm) {
    out_xmm = false;
    if (is_gp_load_op(op, out_w)) return true;
    if (op == IR_MOVSD_XM) { out_w = 8u; out_xmm = true; return true; }
    if (op == IR_MOVSS_XM) { out_w = 4u; out_xmm = true; return true; }
    out_w = 0u;
    return false;
}

__device__ __forceinline__ bool is_any_mem_store(uint8_t op, uint8_t& out_w, bool& out_xmm) {
    out_xmm = false;
    switch (op) {
        case IR_MOV_MR64: out_w = 8u; return true;
        case IR_MOV_MR32: out_w = 4u; return true;
        case IR_MOV_MR16: out_w = 2u; return true;
        case IR_MOV_MR8:  out_w = 1u; return true;
        case IR_MOVSD_MX: out_w = 8u; out_xmm = true; return true;
        case IR_MOVSS_MX: out_w = 4u; out_xmm = true; return true;
        default:          out_w = 0u; return false;
    }
}

__device__ __forceinline__ bool is_int_cmp_or_test(uint8_t op) {
    // STRICTLY INTEGER ONLY! NEVER IR_UCOMISD / IR_UCOMISS (IEEE-754 NaN safety)!
    return op == IR_CMP_RR64 || op == IR_CMP_RR32 ||
           op == IR_CMP_RI64 || op == IR_CMP_RI32 ||
           op == IR_TEST_RR64 || op == IR_TEST_RR32;
}

__device__ __forceinline__ bool is_zext32_producer(const IrOp& o) {
    switch (o.op) {
        case IR_MOV_RR32: case IR_MOV_RI32: case IR_MOV_RM32:
        case IR_MOVZX_RM8: case IR_MOVZX_RM16: case IR_MOVZX_RR8: case IR_MOVZX_RR16:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_IMUL_RR32: case IR_IMUL_RRI32:
        case IR_NEG32: case IR_NOT32: case IR_BSWAP32:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I32: case IR_ROR_I32:
        case IR_POPCNT32: case IR_CMOVCC32:
            return true;
        case IR_MOV_RI64:
            return (o.imm >> 32) == 0ULL;
        default:
            return false;
    }
}

__device__ __noinline__ void refresh_branch_targets(IrOp* ops, uint32_t n, uint32_t lane) {
    for (uint32_t i = lane; i < n; i += 32u) {
        ops[i].flags &= 0x30u; // strictly preserve %gs/%fs segment bits
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && ops[i].r2 == 255u)) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) {
                atomicOr((uint32_t*)((uintptr_t)&ops[tgt] & ~3ULL),
                         1u << ((((uintptr_t)&ops[tgt].flags) & 3u) * 8u));
            }
        }
    }
    __syncwarp();
}

__device__ __noinline__ bool func_has_cmov_hazards(const IrOp* ops, uint32_t n, const TuEnv& env, uint32_t lane) {
    uint32_t my_haz = 0u;
    uint32_t nsyms = env.num_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) {
            my_haz = 1u;
        } else if ((op == IR_LEA && ops[i].r2 == 255u) || (op == IR_CALL_R64 && ops[i].r2 == 1u)) {
            my_haz = 1u;
        } else if (op == IR_CALL_SYM) {
            uint32_t sid = (uint32_t)ops[i].imm;
            if (sid < nsyms && is_hazard_callee_hash(env.syms[sid].name_hash)) my_haz = 1u;
        }
    }
    return (__any_sync(0xFFFFFFFFu, my_haz != 0u) != 0);
}

// ============================================================
// PART 1: GPU-PARALLEL CMOVcc IF-CONVERTER (`launch_ir_opt_cmov_select`)
// ============================================================

struct CmovWarpSmem {
    int32_t  ht_disp[SLOT_HT_CAP];
    uint8_t  ht_width[SLOT_HT_CAP];
    uint8_t  ht_flags[SLOT_HT_CAP];   // bit0=escaped/overlap/mixed, bit1=has_load, bit2=has_store, bit3=has_fp
    uint8_t  ht_load_op[SLOT_HT_CAP]; // consistent GP load opcode for clean slot (0=none, 255=mixed)
    uint8_t  ht_used[MAX_CLEAN_SLOTS];
    uint16_t ht_loads[SLOT_HT_CAP];
    uint32_t ht_meta[SLOT_HT_CAP];    // packed atomic (w | flags<<8 | load_op<<16) for 32-lane parallel classify!
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
    uint32_t ht_ovf;

    uint16_t use_gp[MAX_CFG_BBS];
    uint16_t def_gp[MAX_CFG_BBS];
    uint16_t in_gp[MAX_CFG_BBS];
    uint16_t out_gp[MAX_CFG_BBS];
    uint8_t  use_fl[MAX_CFG_BBS];
    uint8_t  def_fl[MAX_CFG_BBS];
    uint8_t  in_fl[MAX_CFG_BBS];
    uint8_t  out_fl[MAX_CFG_BBS];
};

struct alignas(16) CmovWorkerScratch {
    IrOp     work[MAX_CMOV_IR_OPS];
    IrOp     out_buf[MAX_CMOV_IR_OPS];
    IrOp     t_raw[6];
    IrOp     f_raw[6];
    IrOp     seq[24];
    IrOp     addr_t[4];
    IrOp     addr_f[4];
    IrOp     body[5];
    IrOp     arm_old[1];
    uint16_t idx_map[MAX_CMOV_IR_OPS + 1u];
    uint16_t op_gu[MAX_CMOV_IR_OPS];
    uint16_t op_gd[MAX_CMOV_IR_OPS];
    uint8_t  op_fl[MAX_CMOV_IR_OPS];
    uint16_t op_live_gp[MAX_CMOV_IR_OPS]; // live GP regs AFTER op[i]
    uint8_t  op_live_fl[MAX_CMOV_IR_OPS]; // EFLAGS live AFTER op[i]
    uint16_t jmp_in_cnt[MAX_CMOV_IR_OPS]; // exact incoming explicit JMP/JCC count per op
    uint8_t  bb_of[MAX_CMOV_IR_OPS];

    uint16_t bb_start[MAX_CFG_BBS];
    uint16_t bb_end[MAX_CFG_BBS];
    int16_t  succ0[MAX_CFG_BBS];
    int16_t  succ1[MAX_CFG_BBS];
    uint8_t  exit_flags[MAX_CFG_BBS];
    uint8_t  reach[MAX_CFG_BBS];
    uint8_t  tmp_q[MAX_CFG_BBS];
    uint16_t cand_i[512];
    uint16_t cand_j[512];
};

__device__ __forceinline__ int cmov_slot_find(const CmovWarpSmem& sm, int32_t d) {
    if (d >= 0) return -1;
    uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & (SLOT_HT_CAP - 1u);
    for (uint32_t step = 0u; step < 32u; step++) {
        uint32_t p = (h + step) & (SLOT_HT_CAP - 1u);
        int32_t cur = sm.ht_disp[p];
        if (cur == d) return (int)p;
        if (cur == 0) return -1;
    }
    return -1;
}

__device__ inline int cmov_slot_find_or_add_lane0(CmovWarpSmem& sm, int32_t d) {
    if (d >= 0) return -1;
    uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & (SLOT_HT_CAP - 1u);
    for (uint32_t step = 0u; step < 32u; step++) {
        uint32_t p = (h + step) & (SLOT_HT_CAP - 1u);
        int32_t cur = sm.ht_disp[p];
        if (cur == d) return (int)p;
        if (cur == 0) {
            if (sm.ht_count >= MAX_CLEAN_SLOTS) { sm.ht_ovf = 1u; return -1; }
            sm.ht_disp[p] = d;
            sm.ht_used[sm.ht_count] = (uint8_t)p;
            sm.ht_count++;
            return (int)p;
        }
    }
    sm.ht_ovf = 1u;
    return -1;
}

__device__ __noinline__ void cmov_classify_rbp_slots(
    const IrOp* ops, uint32_t n, uint32_t lane, CmovWarpSmem& sm)
{
    for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
        sm.ht_disp[s]    = 0;
        sm.ht_width[s]   = 0u;
        sm.ht_flags[s]   = 0u;
        sm.ht_load_op[s] = 0u;
        sm.ht_loads[s]   = 0u;
    }
    if (lane == 0u) {
        sm.n_leas   = 0u;
        sm.lea_ovf  = 0u;
        sm.ht_count = 0u;
        sm.ht_ovf   = 0u;
    }
    __syncwarp();

    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool cand = false;
        if (i < n) {
            const IrOp o = ops[i];
            if (o.op != IR_NOP && (o.flags & 0x30u) == 0u &&
                (o.r1 == RBP || o.r2 == RBP) && (int32_t)(int64_t)o.imm < 0) {
                cand = true;
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, cand);
        if (m == 0u) continue;
        if (lane == 0u) {
            while (m) {
                int b = __ffs(m) - 1;
                m &= (m - 1u);
                const IrOp o = ops[base + (uint32_t)b];
                uint8_t op = o.op;
                int32_t d = (int32_t)(int64_t)o.imm;

                if (op == IR_LEA && o.r2 == RBP) {
                    int32_t sp = (o.aux > 0u && o.aux <= 0x40000000u) ? (int32_t)o.aux : 4096;
                    if (sm.n_leas < 128u) {
                        bool merged = false;
                        for (uint32_t l = 0u; l < sm.n_leas; l++) {
                            if (sm.lea_disp[l] == d) {
                                if (sp > sm.lea_span[l]) sm.lea_span[l] = sp;
                                merged = true;
                                break;
                            }
                        }
                        if (!merged) {
                            sm.lea_disp[sm.n_leas] = d;
                            sm.lea_span[sm.n_leas] = sp;
                            sm.n_leas++;
                        }
                    } else {
                        sm.lea_ovf = 1u;
                    }
                    continue;
                }

                if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) {
                    int s = cmov_slot_find_or_add_lane0(sm, d);
                    if (s >= 0) {
                        sm.ht_width[s]   = 255u;
                        sm.ht_flags[s]  |= 1u | 2u | 4u;
                        sm.ht_load_op[s] = 255u;
                    }
                    continue;
                }

                uint8_t w = 0u;
                bool is_xmm = false;
                if (is_any_mem_load(op, w, is_xmm)) {
                    if (o.r2 != RBP) continue;
                    int s = cmov_slot_find_or_add_lane0(sm, d);
                    if (s < 0) continue;
                    if (sm.ht_width[s] == 0u) sm.ht_width[s] = w;
                    else if (sm.ht_width[s] != w) { sm.ht_width[s] = 255u; sm.ht_flags[s] |= 1u; }
                    sm.ht_flags[s] |= 2u | (is_xmm ? 8u : 0u);
                    if (!is_xmm) {
                        if (sm.ht_load_op[s] == 0u) sm.ht_load_op[s] = op;
                        else if (sm.ht_load_op[s] != op) sm.ht_load_op[s] = 255u;
                    }
                    if (sm.ht_loads[s] < 65534u) sm.ht_loads[s]++;
                } else if (is_any_mem_store(op, w, is_xmm)) {
                    if (o.r1 != RBP) continue;
                    int s = cmov_slot_find_or_add_lane0(sm, d);
                    if (s < 0) continue;
                    if (sm.ht_width[s] == 0u) sm.ht_width[s] = w;
                    else if (sm.ht_width[s] != w) { sm.ht_width[s] = 255u; sm.ht_flags[s] |= 1u; }
                    sm.ht_flags[s] |= 4u | (is_xmm ? 8u : 0u);
                }
            }
        }
    }
    __syncwarp();

    uint32_t hc = sm.ht_count;
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        int32_t cd = sm.ht_disp[s];
        if (cd >= 0) continue;
        int32_t cw = (sm.ht_width[s] >= 1u && sm.ht_width[s] <= 8u) ? (int32_t)sm.ht_width[s] : 8;
        bool esc = ((sm.ht_flags[s] & 1u) != 0u) || (sm.lea_ovf != 0u);
        if (!esc) {
            for (uint32_t l = 0u; l < sm.n_leas; l++) {
                int32_t ld = sm.lea_disp[l];
                int32_t ls = sm.lea_span[l];
                if (cd < ld + ls && ld < cd + cw) { esc = true; break; }
            }
        }
        if (!esc) {
            for (uint32_t j = 0u; j < hc; j++) {
                if (j == idx) continue;
                uint32_t t = (uint32_t)sm.ht_used[j];
                int32_t od = sm.ht_disp[t];
                int32_t ow = (sm.ht_width[t] >= 1u && sm.ht_width[t] <= 8u) ? (int32_t)sm.ht_width[t] : 8;
                if (cd < od + ow && od < cd + cw) { esc = true; break; }
            }
        }
        if (esc) sm.ht_flags[s] |= 1u;
    }
    __syncwarp();
}

__device__ __forceinline__ bool is_clean_gp_rbp_slot(const CmovWarpSmem& sm, int32_t disp) {
    if (sm.ht_ovf != 0u || disp >= 0) return false;
    int s = cmov_slot_find(sm, disp);
    return s >= 0 && (sm.ht_flags[s] & (1u | 8u)) == 0u;
}

__device__ __noinline__ uint32_t cmov_build_cfg_and_liveness(
    const IrOp* ops, uint32_t n, uint32_t lane, CmovWarpSmem& sm, CmovWorkerScratch& wsc)
{
    static constexpr uint16_t RET_GP =
        (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                   (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));

    for (uint32_t i = lane; i < n; i += 32u) {
        wsc.jmp_in_cnt[i] = 0u;
        wsc.op_live_fl[i] = (i == 0u) ? 1u : 0u; // temp BB leader marker
    }
    __syncwarp();

    // 32-lane parallel incoming-branch count + BB leader marking!
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (i > 0u && (o.flags & 1u) != 0u) wsc.op_live_fl[i] = 1u;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt = (uint32_t)o.imm;
            if (tgt < n) {
                wsc.op_live_fl[tgt] = 1u;
                // Atomic increment on uint16_t slot using 32-bit aligned word
                uint32_t* wptr = (uint32_t*)((uintptr_t)&wsc.jmp_in_cnt[tgt] & ~3ULL);
                uint32_t shift = (uint32_t)(((uintptr_t)&wsc.jmp_in_cnt[tgt] & 2u) * 8u);
                atomicAdd(wptr, 1u << shift);
            }
            if (i + 1u < n) wsc.op_live_fl[i + 1u] = 1u;
        } else if (op == IR_RET || op == IR_UD2 || (op == IR_CALL_R64 && o.r2 == 1u)) {
            if (i + 1u < n) wsc.op_live_fl[i + 1u] = 1u;
        }
    }
    __syncwarp();

    // 32-lane warp-ballot BB construction (`bb_start`, `bb_end`, `bb_of`)!
    uint32_t cur_bb = 0u;
    uint32_t lane_inc_mask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool ldr = (i < n) && (wsc.op_live_fl[i] != 0u);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, ldr);
        uint32_t cnt = (uint32_t)__popc(m);
        if (cur_bb + cnt <= MAX_CFG_BBS) {
            uint32_t inc = (uint32_t)__popc(m & lane_inc_mask);
            uint32_t bid = cur_bb + inc - 1u;
            if (ldr) {
                wsc.bb_start[bid]   = (uint16_t)i;
                wsc.succ0[bid]      = -1;
                wsc.succ1[bid]      = -1;
                wsc.exit_flags[bid] = 0u;
                wsc.reach[bid]      = 0u;
            }
            if (i < n) wsc.bb_of[i] = (uint8_t)bid;
        }
        cur_bb += cnt;
    }
    __syncwarp();
    uint32_t num_bbs = (cur_bb > 0u && cur_bb <= MAX_CFG_BBS) ? cur_bb : 0u;
    if (num_bbs == 0u) return 0u;

    // 32-lane parallel BB end & successor edges!
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        uint32_t bs = wsc.bb_start[b];
        uint32_t be = (b + 1u < num_bbs) ? (uint32_t)wsc.bb_start[b + 1u] : n;
        wsc.bb_end[b] = (uint16_t)be;
        int32_t last_i = -1;
        for (int32_t k = (int32_t)be - 1; k >= (int32_t)bs; k--) {
            if (ops[k].op != IR_NOP) { last_i = k; break; }
        }
        if (last_i < 0) {
            wsc.succ0[b] = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
            continue;
        }
        const IrOp lo = ops[last_i];
        uint8_t lop = lo.op;
        if (lop == IR_RET || lop == IR_UD2) {
            wsc.exit_flags[b] |= 1u;
        } else if (lop == IR_CALL_R64 && lo.r2 == 1u) {
            wsc.exit_flags[b] |= 2u;
        } else if (lop == IR_JMP) {
            uint32_t tgt = (uint32_t)lo.imm;
            wsc.succ0[b] = (tgt < n) ? (int16_t)wsc.bb_of[tgt] : -1;
            if (tgt >= n) wsc.exit_flags[b] |= 1u;
        } else if (lop == IR_JCC) {
            int16_t s0 = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
            uint32_t tgt = (uint32_t)lo.imm;
            int16_t s1 = (tgt < n) ? (int16_t)wsc.bb_of[tgt] : -1;
            if (tgt >= n) wsc.exit_flags[b] |= 1u;
            wsc.succ0[b] = s0;
            wsc.succ1[b] = (s1 != s0) ? s1 : -1;
        } else {
            wsc.succ0[b] = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
        }
    }
    __syncwarp();
    if (lane == 0u) {
        uint32_t qh = 0u, qt = 0u;
        wsc.reach[0] = 1u;
        wsc.tmp_q[qt++] = 0u;
        while (qh < qt) {
            uint8_t u = wsc.tmp_q[qh++];
            int16_t s0 = wsc.succ0[u], s1 = wsc.succ1[u];
            if (s0 >= 0 && !wsc.reach[s0]) { wsc.reach[s0] = 1u; wsc.tmp_q[qt++] = (uint8_t)s0; }
            if (s1 >= 0 && !wsc.reach[s1]) { wsc.reach[s1] = 1u; wsc.tmp_q[qt++] = (uint8_t)s1; }
        }
    }
    __syncwarp();

    // 32-lane parallel per-op register/flag effect precomputation
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) {
            wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_fl[i] = 0u;
        } else {
            SelOpEff ef = sel_op_effects(o);
            wsc.op_gu[i] = ef.gu;
            wsc.op_gd[i] = ef.gd;
            wsc.op_fl[i] = ef.fl;
        }
    }
    __syncwarp();

    // 32-lane parallel BB use/def summary
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        if (!wsc.reach[b]) {
            sm.use_gp[b] = 0u; sm.def_gp[b] = 0u; sm.in_gp[b] = 0u; sm.out_gp[b] = 0u;
            sm.use_fl[b] = 0u; sm.def_fl[b] = 0u; sm.in_fl[b] = 0u; sm.out_fl[b] = 0u;
            continue;
        }
        uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
        uint16_t ug = 0u, dg = 0u;
        uint8_t  uf = 0u, df = 0u;
        for (uint32_t i = bs; i < be; i++) {
            uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
            uint8_t  flm = wsc.op_fl[i];
            ug |= (uint16_t)(gu & ~dg);
            dg |= gd;
            if ((flm & 2u) && !df) uf = 1u;
            if (flm & 1u) df = 1u;
        }
        sm.use_gp[b] = ug; sm.def_gp[b] = dg; sm.in_gp[b] = ug; sm.out_gp[b] = 0u;
        sm.use_fl[b] = uf; sm.def_fl[b] = df; sm.in_fl[b] = uf; sm.out_fl[b] = 0u;
    }
    __syncwarp();

    if (lane == 0u) {
        bool converged = false;
        for (uint32_t iter = 0u; iter < 24u; iter++) {
            bool changed = false;
            for (int32_t bi = (int32_t)num_bbs - 1; bi >= 0; bi--) {
                uint32_t b = (uint32_t)bi;
                if (!wsc.reach[b]) continue;
                uint16_t og = 0u;
                uint8_t  of = 0u;
                uint8_t ef = wsc.exit_flags[b];
                if (ef & 2u) { og = 0xFFFFu; of = 1u; }
                else if (ef & 1u) { og = RET_GP; of = 0u; }
                int16_t s0 = wsc.succ0[b], s1 = wsc.succ1[b];
                if (s0 >= 0) { og |= sm.in_gp[s0]; of |= sm.in_fl[s0]; }
                if (s1 >= 0) { og |= sm.in_gp[s1]; of |= sm.in_fl[s1]; }
                sm.out_gp[b] = og;
                sm.out_fl[b] = of;
                uint16_t ig = (uint16_t)(sm.use_gp[b] | (og & ~sm.def_gp[b]));
                uint8_t  if_ = (uint8_t)(sm.use_fl[b] | (sm.def_fl[b] ? 0u : of));
                if (ig != sm.in_gp[b] || if_ != sm.in_fl[b]) {
                    sm.in_gp[b] = ig;
                    sm.in_fl[b] = if_;
                    changed = true;
                }
            }
            if (!changed) { converged = true; break; }
        }
        if (!converged) {
            for (uint32_t b = 0u; b < num_bbs; b++) {
                sm.out_gp[b] = 0xFFFFu; sm.in_gp[b] = 0xFFFFu;
                sm.out_fl[b] = 1u;      sm.in_fl[b] = 1u;
            }
        }
    }
    __syncwarp();

    // 32-lane parallel per-op live-out tables
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
        if (!wsc.reach[b]) {
            for (uint32_t i = bs; i < be; i++) {
                wsc.op_live_gp[i] = 0xFFFFu;
                wsc.op_live_fl[i] = 1u;
            }
            continue;
        }
        uint16_t lg = sm.out_gp[b];
        uint8_t  lf = sm.out_fl[b];
        for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
            uint32_t i = (uint32_t)ii;
            wsc.op_live_gp[i] = lg;
            wsc.op_live_fl[i] = lf;
            uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
            uint8_t  flm = wsc.op_fl[i];
            lg = (uint16_t)((lg & ~gd) | gu);
            lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
        }
    }
    __syncwarp();
    return num_bbs;
}

template <bool FAST>
__device__ __forceinline__ SelOpEff cmov_op_eff(const IrOp& o) {
    return FAST ? sel_op_effects_fast(o) : sel_op_effects(o);
}
template <bool FAST>
__device__ __forceinline__ bool cmov_is_any_load(uint8_t op, uint8_t& w, bool& xmm) {
    return FAST ? is_any_load_fast(op, w, xmm) : is_any_mem_load(op, w, xmm);
}
template <bool FAST>
__device__ __forceinline__ bool cmov_is_any_store(uint8_t op, uint8_t& w, bool& xmm) {
    return FAST ? is_any_store_fast(op, w, xmm) : is_any_mem_store(op, w, xmm);
}
template <bool FAST>
__device__ __forceinline__ bool cmov_is_zext32(const IrOp& o) {
    return FAST ? is_zext32_fast(o) : is_zext32_producer(o);
}

// Check if an instruction is 100% trap-free, side-effect-free, pure GP compute
// (ONLY allows clean unescaped non-volatile [RBP - disp] memory loads; NEVER non-RBP loads, DIV, CALL, stores, FP, atomics!)
template <bool FAST = false>
__device__ __noinline__ bool is_trap_free_arm_op(
    const IrOp& o, const CmovWarpSmem& sm, bool allow_alu, uint8_t& out_dst, bool& out_writes_fl)
{
    out_dst = 255u;
    out_writes_fl = false;
    if ((o.flags & 0x30u) != 0u) return false;

    SelOpEff ef = cmov_op_eff<FAST>(o);
    if (ef.xu != 0u || ef.xd != 0u) return false;
    out_writes_fl = (ef.fl & 1u) != 0u;

    // Must write exactly 1 caller-saved GP reg (NEVER RSP, RBP, or callee-saved RBX/R12..R15!)
    if (ef.gd == 0u || (ef.gd & (ef.gd - 1u)) != 0u) return false;
    uint8_t dst = (uint8_t)(__ffs((int)ef.gd) - 1);
    if (!is_caller_scratch_gp(dst)) return false;
    out_dst = dst;

    switch (o.op) {
        case IR_MOV_RR64:
        case IR_MOV_RR32:
        case IR_MOV_RI64:
        case IR_MOV_RI32:
        case IR_MOVSX_RR8:
        case IR_MOVZX_RR8:
        case IR_MOVSX_RR16:
        case IR_MOVZX_RR16:
        case IR_MOVSXD_RR:
        case IR_LEA_RIP_RELOC:
        case IR_MOV_SYM_32S:
            return true;

        case IR_LEA:
            return o.r2 != 255u;

        case IR_LEA_SIB:
            return true;

        case IR_MOV_RM64:
        case IR_MOV_RM32:
        case IR_MOVSXD_RM:
        case IR_MOVSX_RM8:
        case IR_MOVZX_RM8:
        case IR_MOVSX_RM16:
        case IR_MOVZX_RM16:
            // ONLY clean, unescaped, non-volatile local stack slot [RBP - disp]!
            return (o.r2 == RBP) && is_clean_gp_rbp_slot(sm, (int32_t)(int64_t)o.imm);

        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_IMUL_RR64: case IR_IMUL_RR32: case IR_IMUL_RRI64: case IR_IMUL_RRI32:
        case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32:
        case IR_BSWAP32: case IR_BSWAP64:
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I64: case IR_ROR_I64: case IR_ROL_I32: case IR_ROR_I32:
            return allow_alu;

        default:
            return false;
    }
}

// Pick a free caller-saved scratch GP register not in `forbidden_mask`.
// Prioritizes RDX, RCX first because opt_regalloc's CALLER_POOL is {R8,R9,R10,R11,RSI,RDI}!
__device__ __forceinline__ int pick_scratch_gp(uint16_t forbidden_mask) {
    static const uint8_t PREF[7] = {RDX, RCX, R10, R11, R9, R8, RAX};
    for (int i = 0; i < 7; i++) {
        uint8_t r = PREF[i];
        if ((forbidden_mask & (uint16_t)(1u << r)) == 0u) return (int)r;
    }
    return -1;
}

// Rename a pure single-destination arm (all ops write `old_dst`, no implicit regs) so it writes `new_dst` instead,
// preserving `old_dst` completely untouched even if the arm reads `old_dst` before overwriting it!
template <bool FAST = false>
__device__ __noinline__ bool emit_renamed_arm(
    const IrOp* src_ops, uint32_t cnt, uint8_t old_dst, uint8_t new_dst,
    IrOp* dst_buf, uint32_t& dst_len, uint32_t dst_cap)
{
    if (old_dst == new_dst) {
        if (dst_len + cnt > dst_cap) return false;
        for (uint32_t k = 0u; k < cnt; k++) {
            IrOp o = src_ops[k];
            o.flags &= 0x30u;
            dst_buf[dst_len++] = o;
        }
        return true;
    }

    bool renamed = false;
    for (uint32_t k = 0u; k < cnt; k++) {
        IrOp o = src_ops[k];
        o.flags &= 0x30u;
        SelOpEff ef = cmov_op_eff<FAST>(o);
        uint16_t obit = (uint16_t)(1u << old_dst);
        bool reads_old = (ef.gu & obit) != 0u;

        if (!renamed) {
            if (!reads_old) {
                // First op overwrites old_dst without reading it -> simply change destination r1!
                o.r1 = new_dst;
                renamed = true;
                if (dst_len >= dst_cap) return false;
                dst_buf[dst_len++] = o;
                continue;
            }
            // First op BOTH reads and writes old_dst:
            bool non_destructive =
                o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 ||
                o.op == IR_MOVSX_RR8 || o.op == IR_MOVZX_RR8 ||
                o.op == IR_MOVSX_RR16 || o.op == IR_MOVZX_RR16 ||
                o.op == IR_MOVSXD_RR || o.op == IR_LEA || o.op == IR_LEA_SIB ||
                o.op == IR_IMUL_RRI64 || o.op == IR_IMUL_RRI32;
            if (non_destructive) {
                o.r1 = new_dst; // source operand(s) still read old_dst!
                renamed = true;
                if (dst_len >= dst_cap) return false;
                dst_buf[dst_len++] = o;
                continue;
            }
            // Read-modify-write (e.g. ADD_RI64 old_dst, 1): copy old_dst -> new_dst first (preserves EFLAGS!)
            if (dst_len + 2u > dst_cap) return false;
            dst_buf[dst_len++] = {IR_MOV_RR64, new_dst, old_dst, 0u, 0u, 0ULL};
            // Now replace old_dst with new_dst in o
            if (o.r1 == old_dst) o.r1 = new_dst;
            if (o.op == IR_ADD_RR64 || o.op == IR_SUB_RR64 || o.op == IR_AND_RR64 ||
                o.op == IR_OR_RR64  || o.op == IR_XOR_RR64 || o.op == IR_IMUL_RR64 ||
                o.op == IR_ADD_RR32 || o.op == IR_SUB_RR32 || o.op == IR_AND_RR32 ||
                o.op == IR_OR_RR32  || o.op == IR_XOR_RR32 || o.op == IR_IMUL_RR32) {
                if (o.r2 == old_dst) o.r2 = new_dst;
            }
            dst_buf[dst_len++] = o;
            renamed = true;
        } else {
            // Already computing in new_dst: remap ALL reads & writes of old_dst -> new_dst
            if (o.r1 == old_dst) o.r1 = new_dst;
            switch (o.op) {
                case IR_MOV_RR64: case IR_MOV_RR32:
                case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR:
                case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
                case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
                case IR_IMUL_RRI64: case IR_IMUL_RRI32:
                case IR_LEA:
                    if (o.r2 == old_dst) o.r2 = new_dst;
                    break;
                case IR_LEA_SIB: {
                    if (o.r2 == old_dst) o.r2 = new_dst;
                    uint8_t idx = (uint8_t)(o.aux & 0xFFu);
                    if (idx == old_dst) o.aux = (o.aux & ~0xFFu) | (uint32_t)new_dst;
                    break;
                }
                default:
                    break;
            }
            if (dst_len >= dst_cap) return false;
            dst_buf[dst_len++] = o;
        }
    }
    return true;
}

// Compute live-in GP registers of a sequence of ops (ignoring writes to `single_dst` after first write)
template <bool FAST = false>
__device__ __forceinline__ void arm_use_def_info(
    const IrOp* aops, uint32_t cnt, uint16_t& out_live_in, bool& out_clobbers_fl, bool& out_zext32)
{
    uint16_t ug = 0u, dg = 0u;
    bool cfl = false;
    for (uint32_t k = 0u; k < cnt; k++) {
        SelOpEff ef = cmov_op_eff<FAST>(aops[k]);
        ug |= (uint16_t)(ef.gu & ~dg);
        dg |= ef.gd;
        if (ef.fl & 1u) cfl = true;
    }
    out_live_in = ug;
    out_clobbers_fl = cfl;
    out_zext32 = (cnt > 0u) && cmov_is_zext32<FAST>(aops[cnt - 1u]);
}

// Emit branchless `cond ? arm_t : arm_f` into `dst` (arms write `t_dst` / `f_dst`, defaulting to `dst`)
template <bool FAST = false>
__device__ __noinline__ bool emit_branchless_diamond(
    const IrOp& cmp_op, uint8_t cc_false, uint8_t dst,
    const IrOp* arm_t, uint32_t nt,
    const IrOp* arm_f, uint32_t nf,
    uint16_t live_out_join,
    IrOp* out_seq, uint32_t& out_cnt, uint32_t out_cap,
    uint8_t t_dst_in = 255u, uint8_t f_dst_in = 255u)
{
    uint8_t t_dst = (t_dst_in < 16u) ? t_dst_in : dst;
    uint8_t f_dst = (f_dst_in < 16u) ? f_dst_in : dst;
    out_cnt = 0u;
    SelOpEff cmp_ef = cmov_op_eff<FAST>(cmp_op);
    uint16_t cmp_uses = cmp_ef.gu;
    uint16_t live_other = (uint16_t)(live_out_join & ~(uint16_t)(1u << dst));
    uint8_t cc_true = (uint8_t)(cc_false ^ 1u);

    uint16_t t_in = 0u, f_in = 0u;
    bool t_fl = false, f_fl = false;
    bool t_z32 = false, f_z32 = false;
    arm_use_def_info<FAST>(arm_t, nt, t_in, t_fl, t_z32);
    arm_use_def_info<FAST>(arm_f, nf, f_in, f_fl, f_z32);

    uint8_t cmov_op = (t_z32 && f_z32) ? IR_CMOVCC32 : IR_CMOVCC64;
    uint16_t dbit = (uint16_t)(1u << dst);
    IrOp clean_cmp = cmp_op;
    clean_cmp.flags &= 0x30u;

    // Case 1: NEITHER arm clobbers EFLAGS -> emit CMP FIRST, then both arms, then CMOV!
    if (!t_fl && !f_fl) {
        // Check if we can emit one arm into r_tmp and the other directly into dst
        uint16_t forb_tmp = (uint16_t)(live_other | dbit | t_in | f_in);
        int r_tmp = pick_scratch_gp(forb_tmp);
        if (r_tmp >= 0) {
            if (out_cnt >= out_cap) return false;
            out_seq[out_cnt++] = clean_cmp;
            // If arm_f reads dst and arm_t does not, emit arm_f -> r_tmp FIRST so dst is intact!
            if ((f_in & dbit) != 0u && (t_in & dbit) == 0u) {
                if (!emit_renamed_arm<FAST>(arm_f, nf, f_dst, (uint8_t)r_tmp, out_seq, out_cnt, out_cap)) return false;
                if (!emit_renamed_arm<FAST>(arm_t, nt, t_dst, dst, out_seq, out_cnt, out_cap)) return false;
                if (out_cnt >= out_cap) return false;
                out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
                return true;
            }
            // If arm_t reads dst and arm_f does not, emit arm_t -> r_tmp FIRST!
            if ((t_in & dbit) != 0u && (f_in & dbit) == 0u) {
                if (!emit_renamed_arm<FAST>(arm_t, nt, t_dst, (uint8_t)r_tmp, out_seq, out_cnt, out_cap)) return false;
                if (!emit_renamed_arm<FAST>(arm_f, nf, f_dst, dst, out_seq, out_cnt, out_cap)) return false;
                if (out_cnt >= out_cap) return false;
                out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_tmp, 0u, cc_true, 0ULL};
                return true;
            }
            // If NEITHER reads dst, emit arm_t -> dst, arm_f -> r_tmp, CMOV cc_false dst, r_tmp!
            if ((t_in & dbit) == 0u && (f_in & dbit) == 0u) {
                if (!emit_renamed_arm<FAST>(arm_t, nt, t_dst, dst, out_seq, out_cnt, out_cap)) return false;
                if (!emit_renamed_arm<FAST>(arm_f, nf, f_dst, (uint8_t)r_tmp, out_seq, out_cnt, out_cap)) return false;
                if (out_cnt >= out_cap) return false;
                out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
                return true;
            }
            // Both read dst: emit arm_f -> r_tmp first (dst intact!), then arm_t -> dst, then CMOV!
            if (!emit_renamed_arm<FAST>(arm_f, nf, f_dst, (uint8_t)r_tmp, out_seq, out_cnt, out_cap)) return false;
            if (!emit_renamed_arm<FAST>(arm_t, nt, t_dst, dst, out_seq, out_cnt, out_cap)) return false;
            if (out_cnt >= out_cap) return false;
            out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
            return true;
        }
        return false;
    }

    // Case 2: ONLY ONE arm clobbers EFLAGS (e.g. `MOV_RI 0` or `ADD`)!
    // Hoist ONLY the flag-clobbering arm BEFORE `cmp_op` into `r_hoist`, keep the other AFTER `cmp_op` into `dst`!
    if (t_fl != f_fl) {
        const IrOp* h_arm = t_fl ? arm_t : arm_f;
        uint32_t    h_cnt = t_fl ? nt : nf;
        uint16_t    h_in  = t_fl ? t_in : f_in;
        uint8_t     h_dst = t_fl ? t_dst : f_dst;
        const IrOp* p_arm = t_fl ? arm_f : arm_t;
        uint32_t    p_cnt = t_fl ? nf : nt;
        uint16_t    p_in  = t_fl ? f_in : t_in;
        uint8_t     p_dst = t_fl ? f_dst : t_dst;
        uint8_t     cc_h  = t_fl ? cc_true : cc_false;

        uint16_t forb_h = (uint16_t)(cmp_uses | live_other | dbit | p_in | h_in);
        int r_h = pick_scratch_gp(forb_h);
        if (r_h >= 0) {
            if (!emit_renamed_arm<FAST>(h_arm, h_cnt, h_dst, (uint8_t)r_h, out_seq, out_cnt, out_cap)) return false;
            if (out_cnt >= out_cap) return false;
            out_seq[out_cnt++] = clean_cmp;
            if (!emit_renamed_arm<FAST>(p_arm, p_cnt, p_dst, dst, out_seq, out_cnt, out_cap)) return false;
            if (out_cnt >= out_cap) return false;
            out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_h, 0u, cc_h, 0ULL};
            return true;
        }
    }

    // Case 3: BOTH arms clobber EFLAGS (or Case 2 fallback): hoist BOTH arms BEFORE `cmp_op`!
    uint16_t forb_t = (uint16_t)(cmp_uses | live_other | f_in);
    int r_t = ((forb_t & dbit) == 0u) ? (int)dst : pick_scratch_gp((uint16_t)(forb_t | t_in | dbit));
    if (r_t < 0) return false;
    uint16_t forb_f = (uint16_t)(cmp_uses | live_other | f_in | (uint16_t)(1u << r_t));
    int r_f = pick_scratch_gp((uint16_t)(forb_f | dbit));
    if (r_f < 0) return false;

    if (!emit_renamed_arm<FAST>(arm_t, nt, t_dst, (uint8_t)r_t, out_seq, out_cnt, out_cap)) return false;
    if (!emit_renamed_arm<FAST>(arm_f, nf, f_dst, (uint8_t)r_f, out_seq, out_cnt, out_cap)) return false;
    if (out_cnt >= out_cap) return false;
    out_seq[out_cnt++] = clean_cmp;
    if (out_cnt >= out_cap) return false;
    out_seq[out_cnt++] = {cmov_op, (uint8_t)r_t, (uint8_t)r_f, 0u, cc_false, 0ULL};
    if ((uint8_t)r_t != dst) {
        if (out_cnt >= out_cap) return false;
        out_seq[out_cnt++] = {IR_MOV_RR64, dst, (uint8_t)r_t, 0u, 0u, 0ULL};
    }
    return true;
}

// Match an integer condition feeding `IR_JCC` at `j_idx` (handles BOTH unfused CMP+SETCC+TEST+JCC and fused CMP+JCC!)
__device__ __forceinline__ bool match_int_jcc_cond(
    const IrOp* ops, uint32_t j_idx, const uint16_t* jmp_in_cnt,
    uint32_t& out_cond_start, IrOp& out_cmp, uint8_t& out_cc_false, uint8_t& out_bool_reg)
{
    out_bool_reg = 255u;
    if (j_idx < 4u || ops[j_idx].op != IR_JCC) return false;
    if ((ops[j_idx].flags & 1u) != 0u || jmp_in_cnt[j_idx] > 0u) return false;

    auto prev_non_nop = [&](int32_t p) -> int32_t {
        while (p >= 3 && ops[p].op == IR_NOP) {
            if ((ops[p].flags & 1u) != 0u || jmp_in_cnt[p] > 0u) return -1;
            p--;
        }
        return (p >= 3) ? p : -1;
    };

    int32_t p1 = prev_non_nop((int32_t)j_idx - 1);
    if (p1 < 3) return false;

    // Form A: Unfused `CMP/TEST; SETCC cc_set, reg_b; TEST_RR reg_b, reg_b; JCC (CC_E|CC_NE), tgt`
    if ((ops[j_idx].r1 == CC_E || ops[j_idx].r1 == CC_NE) &&
        (ops[p1].op == IR_TEST_RR64 || ops[p1].op == IR_TEST_RR32) &&
        ops[p1].r1 == ops[p1].r2 && (ops[p1].flags & 1u) == 0u && jmp_in_cnt[p1] == 0u) {
        uint8_t reg_b = ops[p1].r1;
        int32_t p2 = prev_non_nop(p1 - 1);
        if (p2 >= 3 && ops[p2].op == IR_SETCC && ops[p2].r2 == reg_b &&
            (ops[p2].flags & 1u) == 0u && jmp_in_cnt[p2] == 0u) {
            int32_t p3 = prev_non_nop(p2 - 1);
            if (p3 >= 3 && is_int_cmp_or_test(ops[p3].op) && (ops[p3].flags & 0x30u) == 0u) {
                uint8_t cc_set = ops[p2].r1;
                out_cond_start = (uint32_t)p3;
                out_cmp        = ops[p3];
                out_cc_false   = (ops[j_idx].r1 == CC_E) ? (uint8_t)(cc_set ^ 1u) : cc_set;
                out_bool_reg   = reg_b;
                return true;
            }
        }
    }

    // Form B: Already-fused `CMP/TEST; JCC cc_false, tgt`
    if (is_int_cmp_or_test(ops[p1].op) && (ops[p1].flags & 0x30u) == 0u) {
        out_cond_start = (uint32_t)p1;
        out_cmp        = ops[p1];
        out_cc_false   = ops[j_idx].r1;
        return true;
    }
    return false;
}

// Sub-pass 1A: Fold short-circuit materialized boolean branches:
//   MOV_RI RAX, c1; JMP L_test; L_b: MOV_RI RAX, c2; L_test: TEST RAX, RAX; JCC CC_E/CC_NE, L_tgt
// Eliminates redundant 0/1 materialization & branch, exposing clean triangles for CMOV!
__device__ __noinline__ bool fold_short_circuit_bools_lane0(
    IrOp* ops, uint32_t n, const CmovWorkerScratch& wsc)
{
    bool changed = false;
    for (uint32_t i = 3u; i + 4u < n; i++) {
        const IrOp& o0 = ops[i];
        if ((o0.op != IR_MOV_RI32 && o0.op != IR_MOV_RI64) || o0.r1 != RAX) continue;
        if (o0.imm != 0ULL && o0.imm != 1ULL) continue;

        uint32_t i1 = i + 1u;
        if (ops[i1].op != IR_JMP || wsc.jmp_in_cnt[i1] > 0u) continue;
        uint32_t i2 = i + 2u;
        if ((ops[i2].op != IR_MOV_RI32 && ops[i2].op != IR_MOV_RI64) || ops[i2].r1 != RAX) continue;
        if (ops[i2].imm != (1ULL - o0.imm)) continue;

        uint32_t i3 = i + 3u;
        if ((uint32_t)ops[i1].imm != i3) continue;
        if ((ops[i3].op != IR_TEST_RR64 && ops[i3].op != IR_TEST_RR32) ||
            ops[i3].r1 != RAX || ops[i3].r2 != RAX) continue;
        if (wsc.jmp_in_cnt[i3] != 1u) continue; // ONLY targeted by i1!

        uint32_t i4 = i + 4u;
        if (ops[i4].op != IR_JCC || (ops[i4].r1 != CC_E && ops[i4].r1 != CC_NE) ||
            wsc.jmp_in_cnt[i4] > 0u) continue;

        // RAX and EFLAGS MUST be dead after i4!
        if ((wsc.op_live_gp[i4] & (uint16_t)(1u << RAX)) != 0u) continue;
        if (wsc.op_live_fl[i4] != 0u) continue;

        uint32_t l_tgt  = (uint32_t)ops[i4].imm;
        uint32_t l_fall = i4 + 1u;
        if (l_tgt >= n || l_fall >= n) continue;

        bool a_jumps = (o0.imm == 0ULL && ops[i4].r1 == CC_E) || (o0.imm != 0ULL && ops[i4].r1 == CC_NE);
        uint32_t dest_a = a_jumps ? l_tgt : l_fall;
        uint32_t dest_b = a_jumps ? l_fall : l_tgt;

        // Redirect all jumps targeting i2 -> dest_b, and i -> dest_a
        for (uint32_t k = 0u; k < n; k++) {
            uint8_t kop = ops[k].op;
            if (kop == IR_JMP || kop == IR_JCC) {
                uint32_t kt = (uint32_t)ops[k].imm;
                if (kt == i2) ops[k].imm = (uint64_t)dest_b;
                else if (kt == i) ops[k].imm = (uint64_t)dest_a;
            }
        }
        ops[i]  = (dest_a == l_fall) ? IrOp{IR_NOP, 0, 0, 0u, 0u, 0ULL}
                                     : IrOp{IR_JMP, 0, 0, 0u, 0u, (uint64_t)dest_a};
        ops[i1] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        ops[i2] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        ops[i3] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        ops[i4] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        changed = true;
        i = i4;
    }
    return changed;
}

// One full rewrite pass over `ops[0..n-1]` -> `wsc.out_buf[0..new_n-1]` (lane 0).
// Zero-copy on non-matching functions: defers writing `out_buf` & `idx_map` until the FIRST match!
// When FAST=true: iterates ONLY over 32-lane pre-scanned candidate pairs `wsc.cand_i/cand_j[0..num_cands-1]`,
// uses constant-memory LUTs, and leaves final JMP/JCC target remapping to the 32-lane warp!
template <bool FAST = false>
__device__ __noinline__ uint32_t cmov_rewrite_pass_lane0(
    const IrOp* ops, uint32_t n, bool is_o3, const CmovWarpSmem& sm, CmovWorkerScratch& wsc, bool& out_changed,
    uint32_t num_cands = 0u, bool use_cand_list = false)
{
    out_changed = false;
    IrOp* out = wsc.out_buf;
    uint32_t out_n = 0u;
    uint32_t copied_upto = 0u;
    auto can_fit_seq = [&](uint32_t cur_i, uint32_t sn) -> bool {
        if (FAST && use_cand_list) return (out_n + (cur_i - copied_upto)) + sn <= MAX_CMOV_IR_OPS;
        return (out_changed ? out_n : cur_i) + sn <= MAX_CMOV_IR_OPS;
    };
    auto ensure_prefix_copied = [&](uint32_t upto) {
        if (FAST && use_cand_list) {
            for (uint32_t p = copied_upto; p < upto; p++) {
                wsc.idx_map[p] = (uint16_t)out_n;
                if (ops[p].op != IR_NOP) {
                    IrOp o = ld_irop(ops + p);
                    o.flags &= 0x30u;
                    out[out_n++] = o;
                }
            }
            copied_upto = upto;
            return;
        }
        if (out_changed) return;
        out_n = 0u;
        for (uint32_t p = 0u; p < upto; p++) {
            wsc.idx_map[p] = (uint16_t)out_n;
            if (ops[p].op != IR_NOP) {
                IrOp o = ops[p];
                o.flags &= 0x30u;
                out[out_n++] = o;
            }
        }
    };

    const uint32_t max_diamond_arm = is_o3 ? 4u : 1u;
    const uint32_t max_tri_body    = is_o3 ? 3u : 0u; // compute ops before store (up to 3 at -O3)

    uint32_t i = 0u;
    uint32_t cand_pos = 0u;
    while (true) {
        bool matched = false;
        uint32_t cond_j = n;
        if (FAST && use_cand_list) {
            while (cand_pos < num_cands && (uint32_t)wsc.cand_i[cand_pos] < copied_upto) cand_pos++;
            if (cand_pos >= num_cands) break;
            i = (uint32_t)wsc.cand_i[cand_pos];
            cond_j = (uint32_t)wsc.cand_j[cand_pos];
            cand_pos++;
        } else {
            if (i >= n) break;
            if (i >= 3u && is_int_cmp_or_test(ops[i].op) && (ops[i].flags & 0x30u) == 0u) {
                uint32_t scan_lim = (i + 8u < n) ? (i + 8u) : n;
                for (uint32_t j = i + 1u; j < scan_lim; j++) {
                    if (ops[j].op == IR_JCC) {
                        uint32_t cs = 0u;
                        IrOp cmp_op{};
                        uint8_t cc_false = 0u, bool_reg = 255u;
                        if (match_int_jcc_cond(ops, j, wsc.jmp_in_cnt, cs, cmp_op, cc_false, bool_reg) && cs == i) {
                            cond_j = j;
                        }
                        break;
                    }
                    if (ops[j].op != IR_NOP && ops[j].op != IR_SETCC &&
                        ops[j].op != IR_TEST_RR64 && ops[j].op != IR_TEST_RR32) {
                        break;
                    }
                }
            }
        }

        if (cond_j < n) {
            uint32_t cs = 0u;
            IrOp cmp_op{};
            uint8_t cc_false = 0u, bool_reg = 255u;
            match_int_jcc_cond(ops, cond_j, wsc.jmp_in_cnt, cs, cmp_op, cc_false, bool_reg);
            uint32_t else_idx = (uint32_t)ops[cond_j].imm;

            // =================================================================
            // TRY PATTERN 1 & 2: DIAMOND (Standard or Return-Diamond)
            // =================================================================
            if (else_idx > cond_j + 1u && else_idx < n && wsc.jmp_in_cnt[else_idx] == 1u) {
                // Collect true arm ops in [cond_j + 1 .. t_jmp) where t_jmp is IR_JMP join_idx right before else_idx
                int32_t t_jmp = -1;
                bool t_shape_ok = true;
                IrOp* t_raw = wsc.t_raw;
                uint32_t t_raw_n = 0u;
                for (uint32_t k = cond_j + 1u; k < else_idx; k++) {
                    if ((ops[k].flags & 1u) != 0u || wsc.jmp_in_cnt[k] > 0u) { t_shape_ok = false; break; }
                    if (ops[k].op == IR_NOP) continue;
                    if (ops[k].op == IR_JMP) {
                        t_jmp = (int32_t)k;
                        // Ensure only NOPs between t_jmp and else_idx
                        for (uint32_t q = k + 1u; q < else_idx; q++) {
                            if (ops[q].op != IR_NOP || (ops[q].flags & 1u) != 0u || wsc.jmp_in_cnt[q] > 0u) {
                                t_shape_ok = false;
                                break;
                            }
                        }
                        break;
                    }
                    if (t_raw_n >= 6u) { t_shape_ok = false; break; }
                    t_raw[t_raw_n++] = ops[k];
                }

                if (t_shape_ok && t_jmp >= 0 && t_raw_n >= 1u) {
                    uint32_t join_idx = (uint32_t)ops[t_jmp].imm;
                    if (join_idx > else_idx && join_idx < n) {
                        // Collect false arm ops starting at else_idx until either join_idx (standard)
                        // OR an `IR_JMP join_idx` (return-diamond)!
                        IrOp* f_raw = wsc.f_raw;
                        uint32_t f_raw_n = 0u;
                        uint32_t region_end = n; // exclusive end in ops[]
                        bool need_trail_jmp = false;
                        bool f_shape_ok = true;

                        for (uint32_t k = else_idx; k < n; k++) {
                            if (k == join_idx) {
                                region_end = k;
                                need_trail_jmp = false;
                                break;
                            }
                            if (k > else_idx && ((ops[k].flags & 1u) != 0u || wsc.jmp_in_cnt[k] > 0u)) {
                                f_shape_ok = false;
                                break;
                            }
                            if (ops[k].op == IR_NOP) continue;
                            if (ops[k].op == IR_JMP) {
                                if ((uint32_t)ops[k].imm == join_idx) {
                                    region_end = k + 1u;
                                    need_trail_jmp = (region_end != join_idx);
                                    break;
                                }
                                f_shape_ok = false;
                                break;
                            }
                            if (f_raw_n >= 6u) { f_shape_ok = false; break; }
                            f_raw[f_raw_n++] = ops[k];
                        }

                        // Live-in at join_idx: compute from BB or op_live_gp!
                        if (f_shape_ok && region_end <= n && f_raw_n >= 1u) {
                            // EFLAGS live-in at join_idx MUST be 0
                            uint8_t join_bb = wsc.bb_of[join_idx];
                            uint16_t live_join_gp = (join_idx == wsc.bb_start[join_bb])
                                ? sm.in_gp[join_bb]
                                : (uint16_t)((wsc.op_live_gp[join_idx] & ~wsc.op_gd[join_idx]) | wsc.op_gu[join_idx]);
                            uint8_t live_join_fl = (join_idx == wsc.bb_start[join_bb])
                                ? sm.in_fl[join_bb]
                                : wsc.op_live_fl[join_idx];

                            if (live_join_fl == 0u) {
                                // Check for common trailing clean-slot store (sinkable!)
                                bool has_sink_store = false;
                                IrOp sink_store{};
                                uint8_t sw_t = 0u, sw_f = 0u;
                                bool sx_t = false, sx_f = false;
                                if (t_raw_n >= 2u && f_raw_n >= 2u &&
                                    cmov_is_any_store<FAST>(t_raw[t_raw_n - 1u].op, sw_t, sx_t) && !sx_t &&
                                    cmov_is_any_store<FAST>(f_raw[f_raw_n - 1u].op, sw_f, sx_f) && !sx_f &&
                                    t_raw[t_raw_n - 1u].op == f_raw[f_raw_n - 1u].op &&
                                    t_raw[t_raw_n - 1u].r1 == RBP && f_raw[f_raw_n - 1u].r1 == RBP &&
                                    t_raw[t_raw_n - 1u].r2 == f_raw[f_raw_n - 1u].r2 &&
                                    t_raw[t_raw_n - 1u].imm == f_raw[f_raw_n - 1u].imm &&
                                    (t_raw[t_raw_n - 1u].flags & 0x30u) == 0u &&
                                    (f_raw[f_raw_n - 1u].flags & 0x30u) == 0u &&
                                    is_clean_gp_rbp_slot(sm, (int32_t)(int64_t)t_raw[t_raw_n - 1u].imm)) {
                                    has_sink_store = true;
                                    sink_store = t_raw[t_raw_n - 1u];
                                    sink_store.flags &= 0x30u;
                                    t_raw_n--;
                                    f_raw_n--;
                                }

                                // ---- Try Pattern 1: Pure Trap-Free Value Diamond ----
                                // Also supports non-commutative scratch-reg arms like `SUB_RR32 rcx, rax; MOV_RR32 rax, rcx`
                                // (e.g. zlib `m >= wsize ? m - wsize : 0`) when the scratch reg is dead at join!
                                if (t_raw_n <= max_diamond_arm && f_raw_n <= max_diamond_arm) {
                                    uint8_t dst = 255u;
                                    uint8_t t_eff_dst = 255u, f_eff_dst = 255u;
                                    uint32_t t_eff_n = t_raw_n, f_eff_n = f_raw_n;
                                    bool all_ok = true;
                                    auto check_arm = [&](const IrOp* raw, uint32_t rn, uint8_t& out_final_dst, uint8_t& out_eff_dst, uint32_t& out_eff_n) -> bool {
                                        uint8_t d0 = 255u;
                                        bool single_ok = true;
                                        for (uint32_t k = 0u; k < rn; k++) {
                                            uint8_t d = 255u; bool wf = false;
                                            if (!is_trap_free_arm_op<FAST>(raw[k], sm, is_o3, d, wf)) return false;
                                            if (d0 == 255u) d0 = d;
                                            else if (d != d0) { single_ok = false; break; }
                                        }
                                        if (single_ok && d0 < 16u) {
                                            out_final_dst = d0; out_eff_dst = d0; out_eff_n = rn;
                                            return true;
                                        }
                                        // Allow trailing `MOV_RR64/32 final_dst, r_scr` where r_scr is dead at join and all prior ops write r_scr!
                                        if (rn >= 2u) {
                                            const IrOp& last = raw[rn - 1u];
                                            if ((last.op == IR_MOV_RR64 || last.op == IR_MOV_RR32) &&
                                                last.r1 != last.r2 && is_caller_scratch_gp(last.r1) && is_caller_scratch_gp(last.r2) &&
                                                (last.flags & 0x30u) == 0u &&
                                                (live_join_gp & (uint16_t)(1u << last.r2)) == 0u) {
                                                if (last.op == IR_MOV_RR32 && !cmov_is_zext32<FAST>(raw[rn - 2u])) return false;
                                                uint8_t r_scr = last.r2;
                                                for (uint32_t k = 0u; k + 1u < rn; k++) {
                                                    uint8_t d = 255u; bool wf = false;
                                                    if (!is_trap_free_arm_op<FAST>(raw[k], sm, is_o3, d, wf) || d != r_scr) return false;
                                                }
                                                out_final_dst = last.r1;
                                                out_eff_dst   = r_scr;
                                                out_eff_n     = rn - 1u;
                                                return true;
                                            }
                                        }
                                        return false;
                                    };
                                    uint8_t t_fin = 255u, f_fin = 255u;
                                    if (!check_arm(t_raw, t_raw_n, t_fin, t_eff_dst, t_eff_n) ||
                                        !check_arm(f_raw, f_raw_n, f_fin, f_eff_dst, f_eff_n) ||
                                        t_fin != f_fin || t_fin >= 16u) {
                                        all_ok = false;
                                    } else {
                                        dst = t_fin;
                                    }
                                    // If we sank a store, it must store `dst`!
                                    if (all_ok && has_sink_store && sink_store.r2 != dst) all_ok = false;
                                    // If Form A (unfused SETCC wrote bool_reg), bool_reg must not be read by arms
                                    // and must either be overwritten (`dst == bool_reg`) or dead at join!
                                    if (all_ok && bool_reg < 16u) {
                                        uint16_t bbit = (uint16_t)(1u << bool_reg);
                                        uint16_t tin = 0u, fin = 0u; bool tfl = false, ffl = false, tz = false, fz = false;
                                        arm_use_def_info<FAST>(t_raw, t_eff_n, tin, tfl, tz);
                                        arm_use_def_info<FAST>(f_raw, f_eff_n, fin, ffl, fz);
                                        if ((tin & bbit) != 0u || (fin & bbit) != 0u) all_ok = false;
                                        if (dst != bool_reg && (live_join_gp & bbit) != 0u) all_ok = false;
                                    }

                                    if (all_ok && dst < 16u) {
                                        IrOp* seq = wsc.seq;
                                        uint32_t seq_n = 0u;
                                        if (emit_branchless_diamond<FAST>(
                                                cmp_op, cc_false, dst, t_raw, t_eff_n, f_raw, f_eff_n,
                                                live_join_gp, seq, seq_n, 22u, t_eff_dst, f_eff_dst)) {
                                            if (has_sink_store) seq[seq_n++] = sink_store;
                                            if (need_trail_jmp) seq[seq_n++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)join_idx};
                                            if (can_fit_seq(i, seq_n)) {
                                                ensure_prefix_copied(i);
                                                for (uint32_t m = i; m < region_end; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                                for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                                out_changed = true;
                                                matched = true;
                                                i = region_end;
                                            }
                                        }
                                    }
                                }

                                // Pattern 1b (-O3): 2-temp binary ALU arm (4-op or 5-op Fast-Path 3) vs 1-op arm
                                // e.g. zlib `m >= wsize ? m - wsize : 0` where t_raw is:
                                //   4-op: {LD d0; LD d1; ALU d0, d1; MOV df, d0}
                                //   5-op: {LD d0; MOV d1, d0; LD d0; ALU d1, d0; MOV df, d1}
                                if (!matched && is_o3 && !has_sink_store &&
                                    (((t_raw_n == 4u || t_raw_n == 5u) && f_raw_n == 1u) ||
                                     ((f_raw_n == 4u || f_raw_n == 5u) && t_raw_n == 1u))) {
                                    bool t_is_big = (t_raw_n >= 4u);
                                    const IrOp* ab = t_is_big ? t_raw : f_raw;
                                    uint32_t    nb = t_is_big ? t_raw_n : f_raw_n;
                                    const IrOp* a1 = t_is_big ? f_raw : t_raw;
                                    const IrOp& op_a   = ab[0];
                                    const IrOp& op_b   = (nb == 5u) ? ab[2] : ab[1];
                                    const IrOp& op_alu = (nb == 5u) ? ab[3] : ab[2];
                                    const IrOp& op_fin = (nb == 5u) ? ab[4] : ab[3];
                                    uint8_t da = 255u, db = 255u, dalu = 255u, dfin = 255u, df = 255u;
                                    bool wa = false, wb = false, walu = false, wfin = false, wf1 = false;
                                    bool shape_ok =
                                        is_trap_free_arm_op<FAST>(op_a,   sm, true, da,   wa) &&
                                        is_trap_free_arm_op<FAST>(op_b,   sm, true, db,   wb) &&
                                        is_trap_free_arm_op<FAST>(op_alu, sm, true, dalu, walu) &&
                                        is_trap_free_arm_op<FAST>(op_fin, sm, true, dfin, wfin) &&
                                        is_trap_free_arm_op<FAST>(a1[0],  sm, true, df,   wf1) &&
                                        dfin == df &&
                                        (op_fin.op == IR_MOV_RR32 || op_fin.op == IR_MOV_RR64) &&
                                        op_fin.r1 == df && op_fin.r2 == dalu &&
                                        (op_fin.op != IR_MOV_RR32 || cmov_is_zext32<FAST>(op_alu)) &&
                                        (op_alu.op == IR_SUB_RR32 || op_alu.op == IR_SUB_RR64 ||
                                         op_alu.op == IR_ADD_RR32 || op_alu.op == IR_ADD_RR64 ||
                                         op_alu.op == IR_AND_RR32 || op_alu.op == IR_AND_RR64 ||
                                         op_alu.op == IR_OR_RR32  || op_alu.op == IR_OR_RR64  ||
                                         op_alu.op == IR_XOR_RR32 || op_alu.op == IR_XOR_RR64);
                                    uint8_t lhs_r = 255u, rhs_r = 255u;
                                    if (shape_ok) {
                                        if (nb == 4u) {
                                            lhs_r = da; rhs_r = db;
                                            if (da == db || dalu != da || op_alu.r1 != da || op_alu.r2 != db) shape_ok = false;
                                        } else {
                                            const IrOp& op_cp = ab[1];
                                            uint8_t dcp = 255u; bool wcp = false;
                                            if (!is_trap_free_arm_op<FAST>(op_cp, sm, true, dcp, wcp) ||
                                                (op_cp.op != IR_MOV_RR64 && !(op_cp.op == IR_MOV_RR32 && cmov_is_zext32<FAST>(op_a))) ||
                                                op_cp.r2 != da || dcp == da || db != da ||
                                                dalu != dcp || op_alu.r1 != dcp || op_alu.r2 != db) {
                                                shape_ok = false;
                                            }
                                            lhs_r = dcp; rhs_r = db;
                                        }
                                    }
                                    if (shape_ok &&
                                        (lhs_r == df || (live_join_gp & (uint16_t)(1u << lhs_r)) == 0u) &&
                                        (rhs_r == df || (live_join_gp & (uint16_t)(1u << rhs_r)) == 0u)) {
                                        SelOpEff ea    = cmov_op_eff<FAST>(op_a);
                                        SelOpEff eb    = cmov_op_eff<FAST>(op_b);
                                        SelOpEff e_a1  = cmov_op_eff<FAST>(a1[0]);
                                        SelOpEff e_cmp = cmov_op_eff<FAST>(cmp_op);
                                        bool reg_indep =
                                            (ea.gu & (uint16_t)(1u << da)) == 0u &&
                                            (eb.gu & (uint16_t)((1u << lhs_r) | (1u << rhs_r) | (1u << da))) == 0u;
                                        if (reg_indep && bool_reg < 16u) {
                                            uint16_t bbit = (uint16_t)(1u << bool_reg);
                                            if (((ea.gu | eb.gu | e_a1.gu) & bbit) != 0u) reg_indep = false;
                                            if (df != bool_reg && (live_join_gp & bbit) != 0u) reg_indep = false;
                                        }
                                        if (reg_indep) {
                                            uint16_t live_other = (uint16_t)(live_join_gp & ~(uint16_t)(1u << df));
                                            uint16_t base_forb  = (uint16_t)(e_cmp.gu | live_other | ea.gu | eb.gu | e_a1.gu);
                                            int r_a = pick_scratch_gp((uint16_t)(base_forb | (1u << df)));
                                            int r_b = (r_a >= 0) ? pick_scratch_gp((uint16_t)(base_forb | (1u << df) | (1u << r_a))) : -1;
                                            int r_c = (r_b >= 0) ? pick_scratch_gp((uint16_t)(base_forb | (1u << df) | (1u << r_a) | (1u << r_b))) : -1;
                                            if (r_a >= 0 && r_b >= 0 && r_c >= 0) {
                                                IrOp* seq = wsc.seq;
                                                uint32_t seq_n = 0u;
                                                IrOp o0 = op_a;   o0.flags &= 0x30u; o0.r1 = (uint8_t)r_a;
                                                IrOp o1 = op_b;   o1.flags &= 0x30u; o1.r1 = (uint8_t)r_b;
                                                IrOp o2 = op_alu; o2.flags &= 0x30u; o2.r1 = (uint8_t)r_a; o2.r2 = (uint8_t)r_b;
                                                seq[seq_n++] = o0;
                                                seq[seq_n++] = o1;
                                                seq[seq_n++] = o2;
                                                if (emit_renamed_arm<FAST>(a1, 1u, df, (uint8_t)r_c, seq, seq_n, 20u)) {
                                                    IrOp clean_cmp = cmp_op; clean_cmp.flags &= 0x30u;
                                                    seq[seq_n++] = clean_cmp;
                                                    uint8_t cm_op = (cmov_is_zext32<FAST>(op_alu) && cmov_is_zext32<FAST>(a1[0])) ? IR_CMOVCC32 : IR_CMOVCC64;
                                                    uint8_t cm_cc = t_is_big ? cc_false : (uint8_t)(cc_false ^ 1u);
                                                    seq[seq_n++] = {cm_op, (uint8_t)r_a, (uint8_t)r_c, 0u, cm_cc, 0ULL};
                                                    seq[seq_n++] = {IR_MOV_RR64, df, (uint8_t)r_a, 0u, 0u, 0ULL};
                                                    if (need_trail_jmp) seq[seq_n++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)join_idx};
                                                    if (can_fit_seq(i, seq_n)) {
                                                        ensure_prefix_copied(i);
                                                        for (uint32_t m = i; m < region_end; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                                        for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                                        out_changed = true;
                                                        matched = true;
                                                        i = region_end;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                // ---- Try Pattern 2: Trap-Free Address-Select Diamond (`*(cond ? addr1 : addr2)`) ----
                                // ZERO speculative loads! Computes addresses with LEA, selects address via CMOVCC64,
                                // then executes ONE SINGLE load at the chosen address! (e.g. BST `cur = (k < cur->k) ? cur->l : cur->r`)
                                if (!matched && t_raw_n >= 1u && f_raw_n >= 1u && t_raw_n <= 3u && f_raw_n <= 3u) {
                                    const IrOp& tl = t_raw[t_raw_n - 1u];
                                    const IrOp& fl = f_raw[f_raw_n - 1u];
                                    uint8_t lw_t = 0u, lw_f = 0u;
                                    if (is_gp_load_op(tl.op, lw_t) && is_gp_load_op(fl.op, lw_f) &&
                                        tl.op == fl.op && tl.r1 == fl.r1 &&
                                        is_caller_scratch_gp(tl.r1) &&
                                        (tl.flags & 0x30u) == 0u && (fl.flags & 0x30u) == 0u &&
                                        tl.r2 != RBP && fl.r2 != RBP &&
                                        tl.r2 != RSP && fl.r2 != RSP &&
                                        (!has_sink_store || sink_store.r2 == tl.r1)) {
                                        uint8_t dst = tl.r1;
                                        bool pref_ok = true;
                                        uint32_t ptn = t_raw_n - 1u;
                                        uint32_t pfn = f_raw_n - 1u;
                                        // Prefix ops compute the base pointer into `tl.r2` / `fl.r2`, all writing `dst`
                                        // (or empty prefix if base pointer is already in a register)
                                        for (uint32_t k = 0u; k < ptn; k++) {
                                            uint8_t d = 255u; bool wf = false;
                                            if (!is_trap_free_arm_op<FAST>(t_raw[k], sm, is_o3, d, wf) || d != dst) {
                                                pref_ok = false; break;
                                            }
                                        }
                                        for (uint32_t k = 0u; pref_ok && k < pfn; k++) {
                                            uint8_t d = 255u; bool wf = false;
                                            if (!is_trap_free_arm_op<FAST>(f_raw[k], sm, is_o3, d, wf) || d != dst) {
                                                pref_ok = false; break;
                                            }
                                        }
                                        if (pref_ok && ((ptn > 0u && tl.r2 != dst) || (pfn > 0u && fl.r2 != dst))) {
                                            pref_ok = false;
                                        }

                                        if (pref_ok) {
                                            // Special ultra-compact fast path when BOTH arms have the EXACT SAME
                                            // 0-or-1-op flag-preserving base prefix (e.g. `cur->left` vs `cur->right`)!
                                            bool same_pref = (ptn == pfn) && (tl.r2 == fl.r2);
                                            for (uint32_t k = 0u; same_pref && k < ptn; k++) {
                                                if (t_raw[k].op != f_raw[k].op || t_raw[k].r1 != f_raw[k].r1 ||
                                                    t_raw[k].r2 != f_raw[k].r2 || t_raw[k].aux != f_raw[k].aux ||
                                                    t_raw[k].imm != f_raw[k].imm) {
                                                    same_pref = false;
                                                }
                                            }

                                            bool bool_ok = true;
                                            if (bool_reg < 16u) {
                                                uint16_t bbit = (uint16_t)(1u << bool_reg);
                                                if (dst != bool_reg && (live_join_gp & bbit) != 0u) bool_ok = false;
                                                if (ptn == 0u && tl.r2 == bool_reg) bool_ok = false;
                                                if (pfn == 0u && fl.r2 == bool_reg) bool_ok = false;
                                            }

                                            if (bool_ok && same_pref && ptn <= 1u &&
                                                (ptn == 0u || (cmov_op_eff<FAST>(t_raw[0]).fl & 1u) == 0u)) {
                                                uint16_t live_other = (uint16_t)(live_join_gp & ~(uint16_t)(1u << dst));
                                                uint16_t base_bit = (uint16_t)(1u << tl.r2);
                                                int r_tmp = pick_scratch_gp((uint16_t)(live_other | (1u << dst) | base_bit));
                                                if (r_tmp >= 0) {
                                                    // Check if BOTH arms load fields of the EXACT SAME struct (tagged with `aux == struct_size <= 64`)
                                                    // AND the struct pointer was ALREADY dereferenced right before `cmp_op` in the dominating header!
                                                    // If provably non-trapping, load BOTH fields in parallel BEFORE CMOV (matches gcc -O3 on BST!)!
                                                    bool safe_dual_load = false;
                                                    if (is_o3 && tl.aux > 0u && tl.aux <= 64u && tl.aux == fl.aux &&
                                                        (tl.op == IR_MOV_RM64 || tl.op == IR_MOV_RM32 || tl.op == IR_MOVSXD_RM)) {
                                                        uint32_t st_sz = tl.aux;
                                                        int32_t td = (int32_t)(int64_t)tl.imm;
                                                        int32_t fd = (int32_t)(int64_t)fl.imm;
                                                        if (td >= 0 && fd >= 0 &&
                                                            (uint32_t)td + (uint32_t)lw_t <= st_sz &&
                                                            (uint32_t)fd + (uint32_t)lw_f <= st_sz) {
                                                            auto proved_deref_in_bb = [&](uint32_t scan_lo, uint32_t scan_hi) -> bool {
                                                                if (ptn == 0u) {
                                                                    uint8_t br = tl.r2;
                                                                    uint16_t brb = (uint16_t)(1u << br);
                                                                    for (int32_t k = (int32_t)scan_hi - 1; k >= (int32_t)scan_lo; k--) {
                                                                        const IrOp& ko = ops[k];
                                                                        if (ko.op == IR_NOP) continue;
                                                                        if (ko.op == IR_CALL_SYM || ko.op == IR_CALL_R64) return false;
                                                                        uint8_t kw = 0u; bool kx = false;
                                                                        if (cmov_is_any_load<FAST>(ko.op, kw, kx) && ko.r2 == br && (ko.flags & 0x30u) == 0u) {
                                                                            int32_t kd = (int32_t)(int64_t)ko.imm;
                                                                            if (kd >= 0 && (uint32_t)kd + (uint32_t)kw <= st_sz) return true;
                                                                        }
                                                                        if ((wsc.op_gd[k] & brb) != 0u) return false;
                                                                    }
                                                                    return false;
                                                                } else if (t_raw[0].op == IR_MOV_RM64 && t_raw[0].r2 == RBP &&
                                                                           is_clean_gp_rbp_slot(sm, (int32_t)(int64_t)t_raw[0].imm)) {
                                                                    int32_t pslot = (int32_t)(int64_t)t_raw[0].imm;
                                                                    uint16_t derefed_regs = 0u;
                                                                    for (int32_t k = (int32_t)scan_hi - 1; k >= (int32_t)scan_lo; k--) {
                                                                        const IrOp& ko = ops[k];
                                                                        if (ko.op == IR_NOP) continue;
                                                                        if (ko.op == IR_CALL_SYM || ko.op == IR_CALL_R64) return false;
                                                                        if (ko.op == IR_MOV_MR64 && ko.r1 == RBP && (int32_t)(int64_t)ko.imm == pslot) return false;
                                                                        if (ko.op == IR_MOV_RM64 && ko.r2 == RBP && (int32_t)(int64_t)ko.imm == pslot && ko.r1 < 16u) {
                                                                            if ((derefed_regs & (uint16_t)(1u << ko.r1)) != 0u) return true;
                                                                        }
                                                                        uint16_t add_src = 0u;
                                                                        if (ko.op == IR_MOV_RR64 && ko.r1 < 16u && ko.r2 < 16u &&
                                                                            (derefed_regs & (uint16_t)(1u << ko.r1)) != 0u) {
                                                                            add_src = (uint16_t)(1u << ko.r2);
                                                                        }
                                                                        derefed_regs &= (uint16_t)~wsc.op_gd[k];
                                                                        derefed_regs |= add_src;
                                                                        uint8_t kw = 0u; bool kx = false;
                                                                        if (cmov_is_any_load<FAST>(ko.op, kw, kx) && ko.r2 < 16u && ko.r2 != RBP && ko.r2 != RSP &&
                                                                            (ko.flags & 0x30u) == 0u) {
                                                                            int32_t kd = (int32_t)(int64_t)ko.imm;
                                                                            if (kd >= 0 && (uint32_t)kd + (uint32_t)kw <= st_sz) {
                                                                                derefed_regs |= (uint16_t)(1u << ko.r2);
                                                                            }
                                                                        }
                                                                    }
                                                                    return false;
                                                                }
                                                                return false;
                                                            };
                                                            uint8_t cur_bb = wsc.bb_of[i];
                                                            uint32_t bbs = wsc.bb_start[cur_bb];
                                                            if (proved_deref_in_bb(bbs, i)) {
                                                                safe_dual_load = true;
                                                            } else if (cur_bb > 0u && wsc.jmp_in_cnt[bbs] == 1u) {
                                                                // Check sole predecessor BB if no fallthrough from cur_bb - 1!
                                                                bool has_ft = (wsc.succ0[cur_bb - 1u] == (int16_t)cur_bb ||
                                                                               wsc.succ1[cur_bb - 1u] == (int16_t)cur_bb);
                                                                if (!has_ft) {
                                                                    int32_t pbb = -1;
                                                                    for (uint32_t b = 0u; b < MAX_CFG_BBS; b++) {
                                                                        if (!wsc.reach[b]) continue;
                                                                        if (wsc.succ0[b] == (int16_t)cur_bb || wsc.succ1[b] == (int16_t)cur_bb) {
                                                                            if (pbb < 0) pbb = (int32_t)b;
                                                                            else { pbb = -2; break; }
                                                                        }
                                                                    }
                                                                    if (pbb >= 0) {
                                                                        // Ensure nothing in [bbs..i) overwrote base_r/pslot or called
                                                                        bool clean_prefix = true;
                                                                        for (uint32_t k = bbs; k < i; k++) {
                                                                            uint8_t kop = ops[k].op;
                                                                            if (kop == IR_CALL_SYM || kop == IR_CALL_R64) { clean_prefix = false; break; }
                                                                            if (ptn == 0u && (wsc.op_gd[k] & base_bit) != 0u) { clean_prefix = false; break; }
                                                                            if (ptn == 1u && kop == IR_MOV_MR64 && ops[k].r1 == RBP && ops[k].imm == t_raw[0].imm) { clean_prefix = false; break; }
                                                                        }
                                                                        if (clean_prefix && proved_deref_in_bb(wsc.bb_start[pbb], wsc.bb_end[pbb])) {
                                                                            safe_dual_load = true;
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }

                                                    IrOp* seq = wsc.seq;
                                                    uint32_t seq_n = 0u;
                                                    IrOp clean_cmp = cmp_op;
                                                    clean_cmp.flags &= 0x30u;
                                                    seq[seq_n++] = clean_cmp;
                                                    uint8_t base_r = tl.r2;
                                                    if (ptn == 1u) {
                                                        IrOp p0 = t_raw[0];
                                                        p0.flags &= 0x30u;
                                                        seq[seq_n++] = p0;
                                                        base_r = dst;
                                                    }
                                                    if (safe_dual_load) {
                                                        uint8_t cm_op = (tl.op == IR_MOV_RM32) ? IR_CMOVCC32 : IR_CMOVCC64;
                                                        seq[seq_n++] = {fl.op, (uint8_t)r_tmp, base_r, 0u, 0u, fl.imm};
                                                        seq[seq_n++] = {tl.op, dst, base_r, 0u, 0u, tl.imm};
                                                        seq[seq_n++] = {cm_op, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
                                                    } else {
                                                        // LEA r_tmp, [base_r + disp_F] (preserves EFLAGS!)
                                                        seq[seq_n++] = {IR_LEA, (uint8_t)r_tmp, base_r, 0u, 0u, fl.imm};
                                                        // LEA dst, [base_r + disp_T] (or MOV if disp_T == 0 && base_r != dst)
                                                        if (tl.imm != 0ULL) {
                                                            seq[seq_n++] = {IR_LEA, dst, base_r, 0u, 0u, tl.imm};
                                                        } else if (base_r != dst) {
                                                            seq[seq_n++] = {IR_MOV_RR64, dst, base_r, 0u, 0u, 0ULL};
                                                        }
                                                        seq[seq_n++] = {IR_CMOVCC64, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
                                                        // Single non-speculative load from selected address!
                                                        seq[seq_n++] = {tl.op, dst, dst, 0u, 0u, 0ULL};
                                                    }
                                                    if (has_sink_store) seq[seq_n++] = sink_store;
                                                    if (need_trail_jmp) seq[seq_n++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)join_idx};
                                                    if (can_fit_seq(i, seq_n)) {
                                                        ensure_prefix_copied(i);
                                                        for (uint32_t m = i; m < region_end; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                                        for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                                        out_changed = true;
                                                        matched = true;
                                                        i = region_end;
                                                    }
                                                }
                                            } else if (bool_ok) {
                                                // General Address-Select: replace trailing load with LEA addr into dst!
                                                IrOp* addr_t = wsc.addr_t;
                                                IrOp* addr_f = wsc.addr_f;
                                                uint32_t atn = 0u, afn = 0u;
                                                for (uint32_t k = 0u; k < ptn; k++) addr_t[atn++] = t_raw[k];
                                                if (ptn == 0u || tl.imm != 0ULL) {
                                                    addr_t[atn++] = (tl.imm == 0ULL)
                                                        ? IrOp{IR_MOV_RR64, dst, tl.r2, 0u, 0u, 0ULL}
                                                        : IrOp{IR_LEA, dst, tl.r2, 0u, 0u, tl.imm};
                                                }
                                                for (uint32_t k = 0u; k < pfn; k++) addr_f[afn++] = f_raw[k];
                                                if (pfn == 0u || fl.imm != 0ULL) {
                                                    addr_f[afn++] = (fl.imm == 0ULL)
                                                        ? IrOp{IR_MOV_RR64, dst, fl.r2, 0u, 0u, 0ULL}
                                                        : IrOp{IR_LEA, dst, fl.r2, 0u, 0u, fl.imm};
                                                }
                                                IrOp* seq = wsc.seq;
                                                uint32_t seq_n = 0u;
                                                if (emit_branchless_diamond<FAST>(
                                                        cmp_op, cc_false, dst, addr_t, atn, addr_f, afn,
                                                        live_join_gp, seq, seq_n, 20u)) {
                                                    seq[seq_n++] = {tl.op, dst, dst, 0u, 0u, 0ULL};
                                                    if (has_sink_store) seq[seq_n++] = sink_store;
                                                    if (need_trail_jmp) seq[seq_n++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)join_idx};
                                                    if (can_fit_seq(i, seq_n)) {
                                                        ensure_prefix_copied(i);
                                                        for (uint32_t m = i; m < region_end; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                                        for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                                        out_changed = true;
                                                        matched = true;
                                                        i = region_end;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // =================================================================
            // TRY PATTERN 3 (-O3 ONLY): CLEAN STACK-SLOT TRIANGLE (`if (cond) local = val;`)
            // =================================================================
            if (!matched && is_o3 && max_tri_body > 0u && else_idx > cond_j + 1u && else_idx < n) {
                uint32_t join_idx = else_idx;
                IrOp* body = wsc.body;
                uint32_t body_n = 0u;
                bool tri_ok = true;
                for (uint32_t k = cond_j + 1u; k < join_idx; k++) {
                    if ((ops[k].flags & 1u) != 0u || wsc.jmp_in_cnt[k] > 0u) { tri_ok = false; break; }
                    if (ops[k].op == IR_NOP) continue;
                    if (body_n >= max_tri_body + 1u) { tri_ok = false; break; }
                    body[body_n++] = ops[k];
                }
                if (tri_ok && body_n >= 2u) {
                    const IrOp& st = body[body_n - 1u];
                    uint32_t comp_n = body_n - 1u;
                    int32_t st_disp = (int32_t)(int64_t)st.imm;
                    int s_idx = ((st.op == IR_MOV_MR64 || st.op == IR_MOV_MR32) &&
                                 st.r1 == RBP && (st.flags & 0x30u) == 0u &&
                                 is_clean_gp_rbp_slot(sm, st_disp))
                                ? cmov_slot_find(sm, st_disp) : -1;
                    // Require consistent load opcode on this clean slot so opt_regalloc STILL promotes it!
                    uint8_t slot_ld_op = (s_idx >= 0) ? sm.ht_load_op[s_idx] : 0u;
                    bool ld_ok = (st.op == IR_MOV_MR64 && (slot_ld_op == IR_MOV_RM64 || slot_ld_op == 0u)) ||
                                 (st.op == IR_MOV_MR32 && (slot_ld_op == IR_MOVSXD_RM || slot_ld_op == IR_MOV_RM32));
                    if (s_idx >= 0 && ld_ok && is_caller_scratch_gp(st.r2)) {
                        uint8_t load_op = (st.op == IR_MOV_MR64) ? IR_MOV_RM64 : slot_ld_op;
                        uint8_t dst = st.r2;
                        uint8_t join_bb = wsc.bb_of[join_idx];
                        uint16_t live_join_gp = (join_idx == wsc.bb_start[join_bb])
                            ? sm.in_gp[join_bb]
                            : (uint16_t)((wsc.op_live_gp[join_idx] & ~wsc.op_gd[join_idx]) | wsc.op_gu[join_idx]);
                        uint8_t live_join_fl = (join_idx == wsc.bb_start[join_bb])
                            ? sm.in_fl[join_bb]
                            : wsc.op_live_fl[join_idx];

                        // `dst` (usually RAX) must be DEAD at join_idx (since untaken path didn't set dst!)
                        // and EFLAGS must be DEAD at join_idx!
                        if (live_join_fl == 0u && (live_join_gp & (uint16_t)(1u << dst)) == 0u) {
                            bool comp_ok = true;
                            for (uint32_t k = 0u; k < comp_n; k++) {
                                uint8_t d = 255u; bool wf = false;
                                if (!is_trap_free_arm_op<FAST>(body[k], sm, true, d, wf) || d != dst) {
                                    comp_ok = false; break;
                                }
                            }
                            if (comp_ok && bool_reg < 16u) {
                                uint16_t bbit = (uint16_t)(1u << bool_reg);
                                uint16_t cin = 0u; bool cfl = false, cz = false;
                                arm_use_def_info<FAST>(body, comp_n, cin, cfl, cz);
                                if ((cin & bbit) != 0u || (live_join_gp & bbit) != 0u) comp_ok = false;
                            }
                            if (comp_ok) {
                                wsc.arm_old[0] = {load_op, dst, RBP, 0u, 0u, st.imm};
                                IrOp* seq = wsc.seq;
                                uint32_t seq_n = 0u;
                                // Diamond: cond ? body_val : old_slot_val -> dst; then store dst -> slot!
                                if (emit_branchless_diamond<FAST>(
                                        cmp_op, cc_false, dst, body, comp_n, wsc.arm_old, 1u,
                                        live_join_gp, seq, seq_n, 22u)) {
                                    IrOp clean_st = st;
                                    clean_st.flags &= 0x30u;
                                    seq[seq_n++] = clean_st;
                                    if (can_fit_seq(i, seq_n)) {
                                        ensure_prefix_copied(i);
                                        for (uint32_t m = i; m < join_idx; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                        for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                        out_changed = true;
                                        matched = true;
                                        i = join_idx;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (FAST && use_cand_list) {
            if (matched) copied_upto = i;
        } else if (!matched) {
            if (out_changed) {
                wsc.idx_map[i] = (uint16_t)out_n;
                if (ops[i].op != IR_NOP) {
                    if (out_n >= MAX_CMOV_IR_OPS) {
                        out_changed = false;
                        return n;
                    }
                    IrOp o = ops[i];
                    o.flags &= 0x30u;
                    out[out_n++] = o;
                }
            }
            i++;
        }
    }
    if (!out_changed) return n;
    if (FAST && use_cand_list) {
        for (uint32_t p = copied_upto; p < n; p++) {
            wsc.idx_map[p] = (uint16_t)out_n;
            if (ops[p].op != IR_NOP) {
                if (out_n >= MAX_CMOV_IR_OPS) {
                    out_changed = false;
                    return n;
                }
                IrOp o = ld_irop(ops + p);
                o.flags &= 0x30u;
                out[out_n++] = o;
            }
        }
    }
    if (out_n < 3u) return n;
    wsc.idx_map[n] = (uint16_t)out_n;

    if (!FAST) {
        // Remap all JMP / JCC targets via idx_map (FAST mode does this in 32-lane parallel!)
        for (uint32_t k = 0u; k < out_n; k++) {
            uint8_t kop = out[k].op;
            if (kop == IR_JMP || kop == IR_JCC) {
                uint32_t old_t = (uint32_t)out[k].imm;
                uint32_t new_t = (old_t <= n) ? (uint32_t)wsc.idx_map[old_t] : out_n;
                if (new_t >= out_n) new_t = out_n - 1u;
                out[k].imm = (uint64_t)new_t;
            }
        }
    }
    return out_n;
}

__global__ __launch_bounds__(BLOCK_THREADS, 2) void k_ir_opt_cmov_select(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    CmovWorkerScratch* __restrict__ d_wscratch,
    CmovProfRec* __restrict__ d_cprof = nullptr,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    __shared__ CmovWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;

    CmovWarpSmem& sm       = s_smem[wid_blk];
    CmovWorkerScratch& wsc = d_wscratch[g_wid];
    unsigned long long warp_t0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(d_work_cursor, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        uint32_t cfl = env.compile_flags;
        uint32_t opt_lvl = cf_opt_level(cfl);
        if (opt_lvl < 2u || (cfl & CF_SYNTAX_ONLY) != 0u) continue;
        bool is_o3 = (opt_lvl >= 3u) && !cf_is_opt_size(cfl);

        IrFuncMeta fm = d_meta[jid];
        uint32_t orig_n = fm.ir_len;
        if (orig_n < 6u || orig_n > MAX_CMOV_IR_OPS || fm.used_callee_mask != 0u) continue;
        IrOp* arena_ops = d_ir_arena + fm.ir_off;

        unsigned long long ft0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (d_cprof && lane == 0u) atomicAdd(&d_cprof->n_entered, 1u);
        if (func_has_cmov_hazards(arena_ops, orig_n, env, lane)) continue;

        // Tight lossless warp-parallel pre-filter:
        //   bit 0: short-circuit 0/1 boolean materialization (`MOV_RI 0/1; JMP +2; MOV_RI 1/0; TEST RAX,RAX; JCC`)
        //   bit 1: int-cmp/test-fed short forward `IR_JCC` (`tgt - i <= 20`) with <= 6 non-NOP arm ops,
        //          ZERO calls/ret/div/rep/atomic/FP ops, and ZERO non-RBP memory stores!
        uint32_t my_cand = 0u;
        for (uint32_t i = lane; i < orig_n; i += 32u) {
            const IrOp oi = arena_ops[i];
            if (oi.op == IR_JCC && i >= 4u) {
                uint32_t tgt = (uint32_t)oi.imm;
                // Check short-circuit bool candidate right at i
                if ((oi.r1 == CC_E || oi.r1 == CC_NE) &&
                    (arena_ops[i - 1u].op == IR_TEST_RR64 || arena_ops[i - 1u].op == IR_TEST_RR32) &&
                    arena_ops[i - 1u].r1 == RAX && arena_ops[i - 1u].r2 == RAX &&
                    (arena_ops[i - 2u].op == IR_MOV_RI32 || arena_ops[i - 2u].op == IR_MOV_RI64) &&
                    arena_ops[i - 2u].r1 == RAX && arena_ops[i - 2u].imm <= 1ULL &&
                    arena_ops[i - 3u].op == IR_JMP) {
                    my_cand |= 1u;
                }
                if (tgt > i + 1u && tgt - i <= 20u && tgt < orig_n) {
                    // Require an integer CMP/TEST within the preceding 4 ops
                    bool has_cmp = false;
                    uint32_t lo_c = (i >= 7u) ? (i - 4u) : 3u;
                    for (uint32_t c = i - 1u; c >= lo_c; c--) {
                        uint8_t cop = arena_ops[c].op;
                        if (is_int_cmp_or_test(cop)) { has_cmp = true; break; }
                        if (cop != IR_NOP && cop != IR_SETCC && cop != IR_TEST_RR64 && cop != IR_TEST_RR32) break;
                    }
                    if (has_cmp) {
                        bool arm_bad = false;
                        uint32_t arm_ops = 0u;
                        for (uint32_t k = i + 1u; k < tgt; k++) {
                            const IrOp ko = arena_ops[k];
                            uint8_t kop = ko.op;
                            if (kop == IR_NOP) continue;
                            if (kop == IR_JMP) break; // diamond true arm ends at JMP join
                            arm_ops++;
                            if (arm_ops > 6u) { arm_bad = true; break; }
                            if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_RET || kop == IR_LEAVE ||
                                kop == IR_REP_MOVSB || kop == IR_REP_STOSB || kop == IR_UD2 ||
                                kop == IR_IDIV64 || kop == IR_DIV64 || kop == IR_IDIV32 || kop == IR_DIV32 ||
                                kop == IR_PUSH || kop == IR_POP || kop == IR_JCC ||
                                (kop >= IR_MOVSD_RR && kop <= IR_PXOR_XX) ||
                                kop == IR_XCHG_MR || kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR) {
                                arm_bad = true; break;
                            }
                            uint8_t sw = 0u; bool sx = false;
                            if (is_any_mem_store(kop, sw, sx) && (sx || ko.r1 != RBP)) {
                                arm_bad = true; break;
                            }
                        }
                        if (!arm_bad && arm_ops >= 1u) my_cand |= 2u;
                    }
                }
            }
        }
        uint32_t cand_mask = my_cand;
        for (int off = 16; off > 0; off >>= 1) cand_mask |= __shfl_xor_sync(0xFFFFFFFFu, cand_mask, off);
        unsigned long long ft1 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[0], ft1 - ft0);
        if (cand_mask == 0u) continue;
        if (d_cprof && lane == 0u) atomicAdd(&d_cprof->n_cands, 1u);

        // Zero-copy Round 0 directly on `arena_ops` (only materialize `wsc.work` if modified!)
        uint32_t cur_n = orig_n;
        bool in_work = false;
        bool any_changed = false;
        const uint32_t max_rounds = is_o3 ? 3u : 2u;

        for (uint32_t round = 0u; round < max_rounds; round++) {
            unsigned long long rt0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
            IrOp* cur_ops = in_work ? wsc.work : arena_ops;
            refresh_branch_targets(cur_ops, cur_n, lane);
            uint32_t nb = cmov_build_cfg_and_liveness(cur_ops, cur_n, lane, sm, wsc);
            unsigned long long rt1 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[1], rt1 - rt0);
            if (nb == 0u) break;

            // Sub-pass 1A: fold short-circuit boolean 0/1 materializations (only when SC candidate present!)
            if ((cand_mask & 1u) != 0u || round > 0u) {
                if (!in_work) {
                    uint32_t sc_hit = 0u;
                    if (lane == 0u) {
                        for (uint32_t k = 3u; k + 4u < cur_n; k++) {
                            if ((cur_ops[k].op == IR_MOV_RI32 || cur_ops[k].op == IR_MOV_RI64) && cur_ops[k].r1 == RAX && cur_ops[k].imm <= 1ULL &&
                                cur_ops[k + 1u].op == IR_JMP && (uint32_t)cur_ops[k + 1u].imm == k + 3u &&
                                (cur_ops[k + 3u].op == IR_TEST_RR64 || cur_ops[k + 3u].op == IR_TEST_RR32) &&
                                cur_ops[k + 3u].r1 == RAX && cur_ops[k + 3u].r2 == RAX &&
                                cur_ops[k + 4u].op == IR_JCC) {
                                sc_hit = 1u; break;
                            }
                        }
                    }
                    if (__shfl_sync(0xFFFFFFFFu, sc_hit, 0) != 0u) {
                        for (uint32_t k = lane; k < cur_n; k += 32u) wsc.work[k] = arena_ops[k];
                        __syncwarp();
                        in_work = true;
                        cur_ops = wsc.work;
                    }
                }
                if (in_work) {
                    uint32_t sc_chg = 0u;
                    if (lane == 0u && fold_short_circuit_bools_lane0(cur_ops, cur_n, wsc)) sc_chg = 1u;
                    sc_chg = __shfl_sync(0xFFFFFFFFu, sc_chg, 0);
                    if (sc_chg != 0u) {
                        any_changed = true;
                        refresh_branch_targets(cur_ops, cur_n, lane);
                        nb = cmov_build_cfg_and_liveness(cur_ops, cur_n, lane, sm, wsc);
                        if (nb == 0u) break;
                    }
                }
            }
            unsigned long long rt2 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[2], rt2 - rt1);

            cmov_classify_rbp_slots(cur_ops, cur_n, lane, sm);
            unsigned long long rt3 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[3], rt3 - rt2);

            uint32_t new_n = cur_n;
            uint32_t chg_flag = 0u;
            if (lane == 0u) {
                bool chg = false;
                new_n = cmov_rewrite_pass_lane0(cur_ops, cur_n, is_o3, sm, wsc, chg);
                if (chg) chg_flag = 1u;
            }
            new_n    = __shfl_sync(0xFFFFFFFFu, new_n, 0);
            chg_flag = __shfl_sync(0xFFFFFFFFu, chg_flag, 0);
            unsigned long long rt4 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[4], rt4 - rt3);

            if (chg_flag == 0u) break;
            any_changed = true;
            in_work = true;
            cur_n = new_n;
            for (uint32_t i = lane; i < cur_n; i += 32u) wsc.work[i] = wsc.out_buf[i];
            __syncwarp();
        }

        unsigned long long wb0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (any_changed) {
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->n_changed, 1u);
            refresh_branch_targets(wsc.work, cur_n, lane);

            if (cur_n <= orig_n) {
                for (uint32_t i = lane; i < cur_n; i += 32u) arena_ops[i] = wsc.work[i];
                __syncwarp();
                if (d_ir_loc) {
                    uint32_t* my_loc = d_ir_loc + fm.ir_off;
                    arch_d::ir_loc_copy_approx(my_loc, my_loc, reinterpret_cast<uint32_t*>(wsc.out_buf), orig_n, cur_n, lane);
                }
                if (lane == 0u) d_meta[jid].ir_len = cur_n;
            } else {
                uint32_t new_off = UINT32_MAX;
                if (lane == 0u) {
                    uint32_t o = atomicAdd(d_ir_bump, cur_n);
                    if (o <= ir_arena_cap && cur_n <= ir_arena_cap - o) new_off = o;
                }
                new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
                if (new_off != UINT32_MAX) {
                    IrOp* dst_ops = d_ir_arena + new_off;
                    for (uint32_t i = lane; i < cur_n; i += 32u) dst_ops[i] = wsc.work[i];
                    __syncwarp();
                    if (d_ir_loc) {
                        arch_d::ir_loc_copy_approx(d_ir_loc + fm.ir_off, d_ir_loc + new_off, nullptr, orig_n, cur_n, lane);
                    }
                    if (lane == 0u) {
                        d_meta[jid].ir_off = new_off;
                        d_meta[jid].ir_len = cur_n;
                    }
                }
            }
            __syncwarp();
        }
        if (d_cprof && lane == 0u) {
            unsigned long long ft_end = (unsigned long long)clock64();
            atomicAdd(&d_cprof->sum_clk[5], ft_end - wb0);
            unsigned long long fdt = ft_end - ft0;
            unsigned long long prev = atomicMax(&d_cprof->max_func_clk, fdt);
            if (fdt > prev) d_cprof->max_ir_len = orig_n;
        }
    }
    if (d_cprof && lane == 0u) {
        atomicMax(&d_cprof->max_warp_clk, (unsigned long long)clock64() - warp_t0);
    }
}

// ============================================================
// FAST CMOV SELECT PIPELINE (Default; opt-out via GPUCC_NO_O3_FAST=1)
// 100% bit-for-bit identical IR output to baseline k_ir_opt_cmov_select!
// ============================================================

__device__ __noinline__ void cmov_classify_rbp_slots_fast(
    const IrOp* ops, uint32_t n, uint32_t lane, CmovWarpSmem& sm)
{
    for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
        sm.ht_disp[s]    = 0;
        sm.ht_meta[s]    = 0u;
    }
    if (lane == 0u) {
        sm.n_leas   = 0u;
        sm.lea_ovf  = 0u;
        sm.ht_count = 0u;
        sm.ht_ovf   = 0u;
    }
    __syncwarp();

    auto slot_find_or_add_par = [&](int32_t d) -> int {
        if (d >= 0) return -1;
        uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & (SLOT_HT_CAP - 1u);
        for (uint32_t step = 0u; step < 32u; step++) {
            uint32_t p = (h + step) & (SLOT_HT_CAP - 1u);
            int32_t cur = sm.ht_disp[p];
            if (cur == d) return (int)p;
            if (cur == 0) {
                int32_t prev = atomicCAS(&sm.ht_disp[p], 0, d);
                if (prev == 0) {
                    uint32_t id = atomicAdd(&sm.ht_count, 1u);
                    if (id < MAX_CLEAN_SLOTS) {
                        sm.ht_used[id] = (uint8_t)p;
                    } else {
                        sm.ht_ovf = 1u;
                        atomicOr(&sm.ht_meta[p], 1u << 8); // mark escaped if overflowed
                    }
                    return (int)p;
                }
                if (prev == d) return (int)p;
            }
        }
        sm.ht_ovf = 1u;
        return -1;
    };

    auto update_meta_par = [&](int s, uint8_t w, uint8_t add_fl, uint8_t lop, bool is_load_gp, bool is_atomic) {
        uint32_t cur = sm.ht_meta[s];
        while (true) {
            uint8_t cw = (uint8_t)(cur & 0xFFu);
            uint8_t cf = (uint8_t)((cur >> 8) & 0xFFu);
            uint8_t cl = (uint8_t)((cur >> 16) & 0xFFu);
            uint8_t nw = cw, nf = (uint8_t)(cf | add_fl), nl = cl;
            if (is_atomic) {
                nw = 255u; nf |= (1u | 2u | 4u); nl = 255u;
            } else {
                if (cw == 0u) nw = w;
                else if (cw != w) { nw = 255u; nf |= 1u; }
                if (is_load_gp) {
                    if (cl == 0u) nl = lop;
                    else if (cl != lop) nl = 255u;
                }
            }
            uint32_t nxt = (uint32_t)nw | ((uint32_t)nf << 8) | ((uint32_t)nl << 16);
            if (nxt == cur) break;
            uint32_t prev = atomicCAS(&sm.ht_meta[s], cur, nxt);
            if (prev == cur) break;
            cur = prev;
        }
    };

    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool is_lea = false;
        if (i < n) {
            const IrOp o = ld_irop(ops + i);
            int32_t d = (int32_t)(int64_t)o.imm;
            if ((o.flags & 0x30u) == 0u && d < 0) {
                uint8_t op = o.op;
                uint16_t pr = c_sel_props.t[op];
                if (op == IR_LEA && o.r2 == RBP) {
                    is_lea = true;
                } else if ((pr & (SP_GP_LOAD | SP_XMM_LOAD)) != 0u && o.r2 == RBP) {
                    int s = slot_find_or_add_par(d);
                    if (s >= 0) {
                        uint8_t w = (uint8_t)((pr >> SP_W_SHIFT) & 0xFu);
                        bool is_xmm = (pr & SP_XMM_LOAD) != 0u;
                        update_meta_par(s, w, (uint8_t)(2u | (is_xmm ? 8u : 0u)), op, !is_xmm, false);
                    }
                } else if ((pr & (SP_GP_STORE | SP_XMM_STORE)) != 0u && o.r1 == RBP) {
                    int s = slot_find_or_add_par(d);
                    if (s >= 0) {
                        uint8_t w = (uint8_t)((pr >> SP_W_SHIFT) & 0xFu);
                        bool is_xmm = (pr & SP_XMM_STORE) != 0u;
                        update_meta_par(s, w, (uint8_t)(4u | (is_xmm ? 8u : 0u)), 0u, false, false);
                    }
                } else if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) {
                    int s = slot_find_or_add_par(d);
                    if (s >= 0) update_meta_par(s, 255u, 7u, 255u, false, true);
                }
            }
        }
        uint32_t m_lea = __ballot_sync(0xFFFFFFFFu, is_lea);
        if (m_lea != 0u && lane == 0u) {
            while (m_lea) {
                int b = __ffs(m_lea) - 1;
                m_lea &= (m_lea - 1u);
                const IrOp o = ld_irop(ops + base + (uint32_t)b);
                int32_t d = (int32_t)(int64_t)o.imm;
                int32_t sp = (o.aux > 0u && o.aux <= 0x40000000u) ? (int32_t)o.aux : 4096;
                if (sm.n_leas < 128u) {
                    bool merged = false;
                    for (uint32_t l = 0u; l < sm.n_leas; l++) {
                        if (sm.lea_disp[l] == d) {
                            if (sp > sm.lea_span[l]) sm.lea_span[l] = sp;
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        sm.lea_disp[sm.n_leas] = d;
                        sm.lea_span[sm.n_leas] = sp;
                        sm.n_leas++;
                    }
                } else {
                    sm.lea_ovf = 1u;
                }
            }
        }
    }
    __syncwarp();

    // Unpack ht_meta -> ht_width/ht_flags/ht_load_op in 32-lane parallel
    for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
        uint32_t m = sm.ht_meta[s];
        sm.ht_width[s]   = (uint8_t)(m & 0xFFu);
        sm.ht_flags[s]   = (uint8_t)((m >> 8) & 0xFFu);
        sm.ht_load_op[s] = (uint8_t)((m >> 16) & 0xFFu);
    }
    __syncwarp();

    uint32_t hc = sm.ht_count;
    if (hc > MAX_CLEAN_SLOTS) hc = MAX_CLEAN_SLOTS;
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        int32_t cd = sm.ht_disp[s];
        if (cd >= 0) continue;
        int32_t cw = (sm.ht_width[s] >= 1u && sm.ht_width[s] <= 8u) ? (int32_t)sm.ht_width[s] : 8;
        bool esc = ((sm.ht_flags[s] & 1u) != 0u) || (sm.lea_ovf != 0u);
        if (!esc) {
            for (uint32_t l = 0u; l < sm.n_leas; l++) {
                int32_t ld = sm.lea_disp[l];
                int32_t ls = sm.lea_span[l];
                if (cd < ld + ls && ld < cd + cw) { esc = true; break; }
            }
        }
        if (!esc) {
            for (uint32_t j = 0u; j < hc; j++) {
                if (j == idx) continue;
                uint32_t t = (uint32_t)sm.ht_used[j];
                int32_t od = sm.ht_disp[t];
                int32_t ow = (sm.ht_width[t] >= 1u && sm.ht_width[t] <= 8u) ? (int32_t)sm.ht_width[t] : 8;
                if (cd < od + ow && od < cd + cw) { esc = true; break; }
            }
        }
        if (esc) sm.ht_flags[s] |= 1u;
    }
    __syncwarp();
}

__device__ __noinline__ uint32_t cmov_build_cfg_and_liveness_fast(
    IrOp* ops, uint32_t n, uint32_t lane, CmovWarpSmem& sm, CmovWorkerScratch& wsc)
{
    static constexpr uint16_t RET_GP =
        (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                   (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));

    // Fused pass 1: clear branch-target flag (preserving %gs/%fs), zero jmp_in_cnt, init BB leader
    for (uint32_t i = lane; i < n; i += 32u) {
        ops[i].flags &= 0x30u;
        wsc.jmp_in_cnt[i] = 0u;
        wsc.op_live_fl[i] = (i == 0u) ? 1u : 0u;
    }
    __syncwarp();

    // Fused pass 2: mark branch-target flags, incoming branch counts, BB leaders, AND precompute op effects!
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ld_irop(ops + i);
        uint8_t op = o.op;
        if (op == IR_NOP) {
            wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_fl[i] = 0u;
            continue;
        }
        SelOpEff ef = sel_op_effects_fast(o);
        wsc.op_gu[i] = ef.gu;
        wsc.op_gd[i] = ef.gd;
        wsc.op_fl[i] = ef.fl;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt = (uint32_t)o.imm;
            if (tgt < n) {
                atomicOr((uint32_t*)((uintptr_t)&ops[tgt] & ~3ULL),
                         1u << ((((uintptr_t)&ops[tgt].flags) & 3u) * 8u));
                wsc.op_live_fl[tgt] = 1u;
                uint32_t* wptr = (uint32_t*)((uintptr_t)&wsc.jmp_in_cnt[tgt] & ~3ULL);
                uint32_t shift = (uint32_t)(((uintptr_t)&wsc.jmp_in_cnt[tgt] & 2u) * 8u);
                atomicAdd(wptr, 1u << shift);
            }
            if (i + 1u < n) wsc.op_live_fl[i + 1u] = 1u;
        } else if (op == IR_LEA && o.r2 == 255u) {
            uint32_t tgt = (uint32_t)o.imm;
            if (tgt < n) {
                atomicOr((uint32_t*)((uintptr_t)&ops[tgt] & ~3ULL),
                         1u << ((((uintptr_t)&ops[tgt].flags) & 3u) * 8u));
                wsc.op_live_fl[tgt] = 1u;
            }
        } else if (op == IR_RET || op == IR_UD2 || (op == IR_CALL_R64 && o.r2 == 1u)) {
            if (i + 1u < n) wsc.op_live_fl[i + 1u] = 1u;
        }
    }
    __syncwarp();

    // 32-lane warp-ballot BB construction
    uint32_t cur_bb = 0u;
    uint32_t lane_inc_mask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool ldr = (i < n) && (wsc.op_live_fl[i] != 0u);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, ldr);
        uint32_t cnt = (uint32_t)__popc(m);
        if (cur_bb + cnt <= MAX_CFG_BBS) {
            uint32_t inc = (uint32_t)__popc(m & lane_inc_mask);
            uint32_t bid = cur_bb + inc - 1u;
            if (ldr) {
                wsc.bb_start[bid]   = (uint16_t)i;
                wsc.succ0[bid]      = -1;
                wsc.succ1[bid]      = -1;
                wsc.exit_flags[bid] = 0u;
                wsc.reach[bid]      = 0u;
            }
            if (i < n) wsc.bb_of[i] = (uint8_t)bid;
        }
        cur_bb += cnt;
    }
    __syncwarp();
    uint32_t num_bbs = (cur_bb > 0u && cur_bb <= MAX_CFG_BBS) ? cur_bb : 0u;
    if (num_bbs == 0u) return 0u;

    // 32-lane parallel BB edges
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        uint32_t bs = wsc.bb_start[b];
        uint32_t be = (b + 1u < num_bbs) ? (uint32_t)wsc.bb_start[b + 1u] : n;
        wsc.bb_end[b] = (uint16_t)be;
        int32_t last_i = -1;
        for (int32_t k = (int32_t)be - 1; k >= (int32_t)bs; k--) {
            if (ops[k].op != IR_NOP) { last_i = k; break; }
        }
        if (last_i < 0) {
            wsc.succ0[b] = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
            continue;
        }
        const IrOp lo = ld_irop(ops + last_i);
        uint8_t lop = lo.op;
        if (lop == IR_RET || lop == IR_UD2) {
            wsc.exit_flags[b] |= 1u;
        } else if (lop == IR_CALL_R64 && lo.r2 == 1u) {
            wsc.exit_flags[b] |= 2u;
        } else if (lop == IR_JMP) {
            uint32_t tgt = (uint32_t)lo.imm;
            wsc.succ0[b] = (tgt < n) ? (int16_t)wsc.bb_of[tgt] : -1;
            if (tgt >= n) wsc.exit_flags[b] |= 1u;
        } else if (lop == IR_JCC) {
            int16_t s0 = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
            uint32_t tgt = (uint32_t)lo.imm;
            int16_t s1 = (tgt < n) ? (int16_t)wsc.bb_of[tgt] : -1;
            if (tgt >= n) wsc.exit_flags[b] |= 1u;
            wsc.succ0[b] = s0;
            wsc.succ1[b] = (s1 != s0) ? s1 : -1;
        } else {
            wsc.succ0[b] = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
        }
    }
    __syncwarp();
    if (lane == 0u) {
        uint32_t qh = 0u, qt = 0u;
        wsc.reach[0] = 1u;
        wsc.tmp_q[qt++] = 0u;
        while (qh < qt) {
            uint8_t u = wsc.tmp_q[qh++];
            int16_t s0 = wsc.succ0[u], s1 = wsc.succ1[u];
            if (s0 >= 0 && !wsc.reach[s0]) { wsc.reach[s0] = 1u; wsc.tmp_q[qt++] = (uint8_t)s0; }
            if (s1 >= 0 && !wsc.reach[s1]) { wsc.reach[s1] = 1u; wsc.tmp_q[qt++] = (uint8_t)s1; }
        }
    }
    __syncwarp();

    // 32-lane parallel BB use/def summary
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        if (!wsc.reach[b]) {
            sm.use_gp[b] = 0u; sm.def_gp[b] = 0u; sm.in_gp[b] = 0u; sm.out_gp[b] = 0u;
            sm.use_fl[b] = 0u; sm.def_fl[b] = 0u; sm.in_fl[b] = 0u; sm.out_fl[b] = 0u;
            continue;
        }
        uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
        uint16_t ug = 0u, dg = 0u;
        uint8_t  uf = 0u, df = 0u;
        for (uint32_t i = bs; i < be; i++) {
            uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
            uint8_t  flm = wsc.op_fl[i];
            ug |= (uint16_t)(gu & ~dg);
            dg |= gd;
            if ((flm & 2u) && !df) uf = 1u;
            if (flm & 1u) df = 1u;
        }
        sm.use_gp[b] = ug; sm.def_gp[b] = dg; sm.in_gp[b] = ug; sm.out_gp[b] = 0u;
        sm.use_fl[b] = uf; sm.def_fl[b] = df; sm.in_fl[b] = uf; sm.out_fl[b] = 0u;
    }
    __syncwarp();

    // 32-lane PARALLEL reverse-chunk backward liveness fixed-point!
    // (96 iters guarantees identical convergence to sequential lane-0 even on 32-BB fallthrough chains!)
    bool converged = false;
    int32_t top_base = (int32_t)(((num_bbs - 1u) >> 5) << 5);
    for (uint32_t iter = 0u; iter < 96u; iter++) {
        uint32_t chg_it = 0u;
        for (int32_t base = top_base; base >= 0; base -= 32) {
            uint32_t b = (uint32_t)base + lane;
            if (b < num_bbs && wsc.reach[b]) {
                uint16_t og = 0u;
                uint8_t  of = 0u;
                uint8_t ef = wsc.exit_flags[b];
                if (ef & 2u) { og = 0xFFFFu; of = 1u; }
                else if (ef & 1u) { og = RET_GP; of = 0u; }
                int16_t s0 = wsc.succ0[b], s1 = wsc.succ1[b];
                if (s0 >= 0) { og |= sm.in_gp[s0]; of |= sm.in_fl[s0]; }
                if (s1 >= 0) { og |= sm.in_gp[s1]; of |= sm.in_fl[s1]; }
                sm.out_gp[b] = og;
                sm.out_fl[b] = of;
                uint16_t ig = (uint16_t)(sm.use_gp[b] | (og & ~sm.def_gp[b]));
                uint8_t  if_ = (uint8_t)(sm.use_fl[b] | (sm.def_fl[b] ? 0u : of));
                if (ig != sm.in_gp[b] || if_ != sm.in_fl[b]) {
                    sm.in_gp[b] = ig;
                    sm.in_fl[b] = if_;
                    chg_it = 1u;
                }
            }
            __syncwarp();
        }
        if (__any_sync(0xFFFFFFFFu, chg_it != 0u) == 0) { converged = true; break; }
    }
    if (!converged) {
        for (uint32_t b = lane; b < num_bbs; b += 32u) {
            sm.out_gp[b] = 0xFFFFu; sm.in_gp[b] = 0xFFFFu;
            sm.out_fl[b] = 1u;      sm.in_fl[b] = 1u;
        }
        __syncwarp();
    }

    // 32-lane parallel per-op live-out tables
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
        if (!wsc.reach[b]) {
            for (uint32_t i = bs; i < be; i++) {
                wsc.op_live_gp[i] = 0xFFFFu;
                wsc.op_live_fl[i] = 1u;
            }
            continue;
        }
        uint16_t lg = sm.out_gp[b];
        uint8_t  lf = sm.out_fl[b];
        for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
            uint32_t i = (uint32_t)ii;
            wsc.op_live_gp[i] = lg;
            wsc.op_live_fl[i] = lf;
            uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
            uint8_t  flm = wsc.op_fl[i];
            lg = (uint16_t)((lg & ~gd) | gu);
            lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
        }
    }
    __syncwarp();
    return num_bbs;
}

// 32-lane PARALLEL short-circuit boolean folder (eliminates lane0 scan & O(N^2) jump redirect!)
__device__ __noinline__ bool cmov_fold_sc_warp_fast(
    IrOp*& cur_ops, IrOp* arena_ops, uint32_t n, uint32_t lane, bool& in_work, CmovWorkerScratch& wsc)
{
    auto is_sc_at = [&](const IrOp* ops, uint32_t i) -> bool {
        if (i + 4u >= n) return false;
        const IrOp o0 = ld_irop(ops + i);
        if ((o0.op != IR_MOV_RI32 && o0.op != IR_MOV_RI64) || o0.r1 != RAX || o0.imm > 1ULL) return false;
        uint32_t i1 = i + 1u;
        const IrOp o1 = ld_irop(ops + i1);
        if (o1.op != IR_JMP || wsc.jmp_in_cnt[i1] > 0u || (uint32_t)o1.imm != i + 3u) return false;
        uint32_t i2 = i + 2u;
        const IrOp o2 = ld_irop(ops + i2);
        if ((o2.op != IR_MOV_RI32 && o2.op != IR_MOV_RI64) || o2.r1 != RAX || o2.imm != (1ULL - o0.imm)) return false;
        uint32_t i3 = i + 3u;
        const IrOp o3 = ld_irop(ops + i3);
        if ((o3.op != IR_TEST_RR64 && o3.op != IR_TEST_RR32) || o3.r1 != RAX || o3.r2 != RAX || wsc.jmp_in_cnt[i3] != 1u) return false;
        uint32_t i4 = i + 4u;
        const IrOp o4 = ld_irop(ops + i4);
        if (o4.op != IR_JCC || (o4.r1 != CC_E && o4.r1 != CC_NE) || wsc.jmp_in_cnt[i4] > 0u) return false;
        if ((wsc.op_live_gp[i4] & (uint16_t)(1u << RAX)) != 0u || wsc.op_live_fl[i4] != 0u) return false;
        return ((uint32_t)o4.imm < n) && (i4 + 1u < n);
    };

    uint32_t my_hit = 0u;
    for (uint32_t i = 3u + lane; i + 4u < n; i += 32u) {
        if (is_sc_at(cur_ops, i)) { my_hit = 1u; break; }
    }
    if (__any_sync(0xFFFFFFFFu, my_hit != 0u) == 0) return false;

    if (!in_work) {
        for (uint32_t k = lane; k < n; k += 32u) wsc.work[k] = ld_irop(arena_ops + k);
        __syncwarp();
        in_work = true;
        cur_ops = wsc.work;
    }

    // Collect all non-overlapping matches (32-lane parallel scan, lane 0 records tuples)
    uint32_t sc_cnt = 0u;
    uint32_t next_ok = 3u;
    for (uint32_t base = 3u; base + 4u < n; base += 32u) {
        uint32_t i = base + lane;
        bool h = (i + 4u < n) && is_sc_at(cur_ops, i);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, h);
        if (m == 0u) continue;
        if (lane == 0u) {
            while (m) {
                int b = __ffs(m) - 1;
                m &= (m - 1u);
                uint32_t idx = base + (uint32_t)b;
                if (idx < next_ok || sc_cnt >= 64u) continue;
                uint32_t i4 = idx + 4u;
                uint32_t l_tgt  = (uint32_t)cur_ops[i4].imm;
                uint32_t l_fall = i4 + 1u;
                bool a_jumps = (cur_ops[idx].imm == 0ULL && cur_ops[i4].r1 == CC_E) ||
                               (cur_ops[idx].imm != 0ULL && cur_ops[i4].r1 == CC_NE);
                uint32_t dest_a = a_jumps ? l_tgt : l_fall;
                uint32_t dest_b = a_jumps ? l_fall : l_tgt;
                wsc.cand_i[sc_cnt]        = (uint16_t)idx;
                wsc.cand_j[sc_cnt]        = (uint16_t)dest_a;
                wsc.cand_j[64u + sc_cnt]  = (uint16_t)dest_b;
                sc_cnt++;
                next_ok = i4 + 1u;
            }
        }
    }
    sc_cnt = __shfl_sync(0xFFFFFFFFu, sc_cnt, 0);
    if (sc_cnt == 0u) return false;

    // Resolve chained redirects in-order on lane 0 and write the 5-op rewrites!
    if (lane == 0u) {
        for (uint32_t m = 0u; m < sc_cnt; m++) {
            uint32_t idx = wsc.cand_i[m];
            uint32_t da  = wsc.cand_j[m];
            uint32_t l_fall = idx + 5u;
            // Apply any earlier matches? No, da is only redirected by subsequent matches m2 > m!
            uint32_t da_final = da;
            for (uint32_t m2 = m + 1u; m2 < sc_cnt; m2++) {
                uint32_t idx2 = wsc.cand_i[m2];
                if (da_final == idx2 + 2u) da_final = wsc.cand_j[64u + m2];
                else if (da_final == idx2) da_final = wsc.cand_j[m2];
            }
            cur_ops[idx]      = (da == l_fall) ? IrOp{IR_NOP, 0, 0, 0u, 0u, 0ULL}
                                               : IrOp{IR_JMP, 0, 0, 0u, 0u, (uint64_t)da_final};
            cur_ops[idx + 1u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
            cur_ops[idx + 2u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
            cur_ops[idx + 3u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
            cur_ops[idx + 4u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        }
    }
    __syncwarp();

    // 32-lane PARALLEL jump redirect across ALL existing JMP/JCC instructions!
    for (uint32_t k = lane; k < n; k += 32u) {
        uint8_t kop = cur_ops[k].op;
        if (kop == IR_JMP || kop == IR_JCC) {
            // Skip newly created JMPs at cand_i[m] (already resolved above!)
            bool is_new = false;
            for (uint32_t m = 0u; m < sc_cnt; m++) {
                if (k == (uint32_t)wsc.cand_i[m]) { is_new = true; break; }
            }
            if (is_new) continue;
            uint32_t kt = (uint32_t)cur_ops[k].imm;
            uint32_t orig_kt = kt;
            for (uint32_t m = 0u; m < sc_cnt; m++) {
                uint32_t idx = wsc.cand_i[m];
                if (kt == idx + 2u) kt = wsc.cand_j[64u + m];
                else if (kt == idx) kt = wsc.cand_j[m];
            }
            if (kt != orig_kt) cur_ops[k].imm = (uint64_t)kt;
        }
    }
    __syncwarp();
    return true;
}

__global__ __launch_bounds__(BLOCK_THREADS, 2) void k_ir_opt_cmov_select_fast(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    CmovWorkerScratch* __restrict__ d_wscratch,
    CmovProfRec* __restrict__ d_cprof = nullptr,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    __shared__ CmovWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;
    uint32_t exc_mask = (1u << lane) - 1u;

    CmovWarpSmem& sm       = s_smem[wid_blk];
    CmovWorkerScratch& wsc = d_wscratch[g_wid];
    unsigned long long warp_t0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(d_work_cursor, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        uint32_t cfl = env.compile_flags;
        uint32_t opt_lvl = cf_opt_level(cfl);
        if (opt_lvl < 2u || (cfl & CF_SYNTAX_ONLY) != 0u) continue;
        bool is_o3 = (opt_lvl >= 3u) && !cf_is_opt_size(cfl);

        IrFuncMeta fm = d_meta[jid];
        uint32_t orig_n = fm.ir_len;
        if (orig_n < 6u || orig_n > MAX_CMOV_IR_OPS || fm.used_callee_mask != 0u) continue;
        IrOp* arena_ops = d_ir_arena + fm.ir_off;

        unsigned long long ft0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (d_cprof && lane == 0u) atomicAdd(&d_cprof->n_entered, 1u);
        if (func_has_cmov_hazards(arena_ops, orig_n, env, lane)) continue;

        // Tight lossless 32-lane parallel pre-filter using LUTs + 128b loads!
        uint32_t my_cand = 0u;
        for (uint32_t i = lane; i < orig_n; i += 32u) {
            const IrOp oi = ld_irop(arena_ops + i);
            if (oi.op == IR_JCC && i >= 4u) {
                uint32_t tgt = (uint32_t)oi.imm;
                if ((oi.r1 == CC_E || oi.r1 == CC_NE) &&
                    (arena_ops[i - 1u].op == IR_TEST_RR64 || arena_ops[i - 1u].op == IR_TEST_RR32) &&
                    arena_ops[i - 1u].r1 == RAX && arena_ops[i - 1u].r2 == RAX &&
                    (arena_ops[i - 2u].op == IR_MOV_RI32 || arena_ops[i - 2u].op == IR_MOV_RI64) &&
                    arena_ops[i - 2u].r1 == RAX && arena_ops[i - 2u].imm <= 1ULL &&
                    arena_ops[i - 3u].op == IR_JMP) {
                    my_cand |= 1u;
                }
                if (tgt > i + 1u && tgt - i <= 20u && tgt < orig_n) {
                    bool has_cmp = false;
                    uint32_t lo_c = (i >= 7u) ? (i - 4u) : 3u;
                    for (uint32_t c = i - 1u; c >= lo_c; c--) {
                        uint8_t cop = arena_ops[c].op;
                        if (is_int_cmp_or_test(cop)) { has_cmp = true; break; }
                        if (cop != IR_NOP && cop != IR_SETCC && cop != IR_TEST_RR64 && cop != IR_TEST_RR32) break;
                    }
                    if (has_cmp) {
                        bool arm_bad = false;
                        uint32_t arm_ops = 0u;
                        for (uint32_t k = i + 1u; k < tgt; k++) {
                            const IrOp ko = ld_irop(arena_ops + k);
                            uint8_t kop = ko.op;
                            if (kop == IR_NOP) continue;
                            if (kop == IR_JMP) break;
                            arm_ops++;
                            if (arm_ops > 6u) { arm_bad = true; break; }
                            if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_RET || kop == IR_LEAVE ||
                                kop == IR_REP_MOVSB || kop == IR_REP_STOSB || kop == IR_UD2 ||
                                kop == IR_IDIV64 || kop == IR_DIV64 || kop == IR_IDIV32 || kop == IR_DIV32 ||
                                kop == IR_PUSH || kop == IR_POP || kop == IR_JCC ||
                                (kop >= IR_MOVSD_RR && kop <= IR_PXOR_XX) ||
                                kop == IR_XCHG_MR || kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR) {
                                arm_bad = true; break;
                            }
                            uint8_t sw = 0u; bool sx = false;
                            if (is_any_store_fast(kop, sw, sx) && (sx || ko.r1 != RBP)) {
                                arm_bad = true; break;
                            }
                        }
                        if (!arm_bad && arm_ops >= 1u) my_cand |= 2u;
                    }
                }
            }
        }
        uint32_t cand_mask = my_cand;
        for (int off = 16; off > 0; off >>= 1) cand_mask |= __shfl_xor_sync(0xFFFFFFFFu, cand_mask, off);
        unsigned long long ft1 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[0], ft1 - ft0);
        if (cand_mask == 0u) continue;
        if (d_cprof && lane == 0u) atomicAdd(&d_cprof->n_cands, 1u);

        // Classify RBP slots ONCE (100% invariant across all CMOV/SC rounds!)
        unsigned long long rb0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        cmov_classify_rbp_slots_fast(arena_ops, orig_n, lane, sm);
        if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[3], (unsigned long long)clock64() - rb0);

        uint32_t cur_n = orig_n;
        bool in_work = false;
        bool any_changed = false;
        const uint32_t max_rounds = is_o3 ? 3u : 2u;

        for (uint32_t round = 0u; round < max_rounds; round++) {
            unsigned long long rt0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
            IrOp* cur_ops = in_work ? wsc.work : arena_ops;
            uint32_t nb = cmov_build_cfg_and_liveness_fast(cur_ops, cur_n, lane, sm, wsc);
            unsigned long long rt1 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[1], rt1 - rt0);
            if (nb == 0u) break;

            // Sub-pass 1A: 32-lane PARALLEL short-circuit bool folder (zero cost when none exist!)
            if ((cand_mask & 1u) != 0u || round > 0u) {
                if (cmov_fold_sc_warp_fast(cur_ops, arena_ops, cur_n, lane, in_work, wsc)) {
                    any_changed = true;
                    nb = cmov_build_cfg_and_liveness_fast(cur_ops, cur_n, lane, sm, wsc);
                    if (nb == 0u) break;
                }
            }
            unsigned long long rt2 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[2], rt2 - rt1);

            // Sub-pass 1B: 32-lane PARALLEL candidate pre-scan + sparse lane 0 rewrite!
            uint32_t num_cands = 0u;
            for (uint32_t base = 3u; base < cur_n; base += 32u) {
                uint32_t i = base + lane;
                uint32_t cj = cur_n;
                if (i < cur_n && is_int_cmp_or_test(cur_ops[i].op) && (cur_ops[i].flags & 0x30u) == 0u) {
                    uint32_t scan_lim = (i + 8u < cur_n) ? (i + 8u) : cur_n;
                    for (uint32_t j = i + 1u; j < scan_lim; j++) {
                        uint8_t jop = cur_ops[j].op;
                        if (jop == IR_JCC) {
                            uint32_t cs = 0u;
                            IrOp cmp_op{};
                            uint8_t cc_false = 0u, bool_reg = 255u;
                            if (match_int_jcc_cond(cur_ops, j, wsc.jmp_in_cnt, cs, cmp_op, cc_false, bool_reg) && cs == i) {
                                cj = j;
                            }
                            break;
                        }
                        if (jop != IR_NOP && jop != IR_SETCC && jop != IR_TEST_RR64 && jop != IR_TEST_RR32) break;
                    }
                }
                bool hit = (cj < cur_n);
                uint32_t m = __ballot_sync(0xFFFFFFFFu, hit);
                if (hit) {
                    uint32_t pos = num_cands + (uint32_t)__popc(m & exc_mask);
                    if (pos < 512u) {
                        wsc.cand_i[pos] = (uint16_t)i;
                        wsc.cand_j[pos] = (uint16_t)cj;
                    }
                }
                num_cands += (uint32_t)__popc(m);
            }
            __syncwarp();
            if (num_cands == 0u) {
                if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[4], (unsigned long long)clock64() - rt2);
                break;
            }

            uint32_t new_n = cur_n;
            uint32_t chg_flag = 0u;
            if (lane == 0u) {
                bool chg = false;
                bool use_list = (num_cands <= 512u);
                new_n = cmov_rewrite_pass_lane0<true>(cur_ops, cur_n, is_o3, sm, wsc, chg, num_cands, use_list);
                if (chg) chg_flag = 1u;
            }
            new_n    = __shfl_sync(0xFFFFFFFFu, new_n, 0);
            chg_flag = __shfl_sync(0xFFFFFFFFu, chg_flag, 0);
            if (chg_flag == 0u) {
                if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[4], (unsigned long long)clock64() - rt2);
                break;
            }

            // 32-lane PARALLEL fused JMP/JCC target remap + out_buf -> work copy!
            for (uint32_t k = lane; k < new_n; k += 32u) {
                IrOp o = ld_irop(wsc.out_buf + k);
                if (o.op == IR_JMP || o.op == IR_JCC) {
                    uint32_t old_t = (uint32_t)o.imm;
                    uint32_t new_t = (old_t <= cur_n) ? (uint32_t)wsc.idx_map[old_t] : new_n;
                    if (new_t >= new_n) new_t = new_n - 1u;
                    o.imm = (uint64_t)new_t;
                }
                wsc.work[k] = o;
            }
            __syncwarp();
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->sum_clk[4], (unsigned long long)clock64() - rt2);

            any_changed = true;
            in_work = true;
            cur_n = new_n;
        }

        unsigned long long wb0 = (d_cprof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (any_changed) {
            if (d_cprof && lane == 0u) atomicAdd(&d_cprof->n_changed, 1u);
            refresh_branch_targets(wsc.work, cur_n, lane);

            if (cur_n <= orig_n) {
                for (uint32_t i = lane; i < cur_n; i += 32u) arena_ops[i] = ld_irop(wsc.work + i);
                __syncwarp();
                if (d_ir_loc) {
                    uint32_t* my_loc = d_ir_loc + fm.ir_off;
                    arch_d::ir_loc_copy_approx(my_loc, my_loc, reinterpret_cast<uint32_t*>(wsc.out_buf), orig_n, cur_n, lane);
                }
                if (lane == 0u) d_meta[jid].ir_len = cur_n;
            } else {
                uint32_t new_off = UINT32_MAX;
                if (lane == 0u) {
                    uint32_t o = atomicAdd(d_ir_bump, cur_n);
                    if (o <= ir_arena_cap && cur_n <= ir_arena_cap - o) new_off = o;
                }
                new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
                if (new_off != UINT32_MAX) {
                    IrOp* dst_ops = d_ir_arena + new_off;
                    for (uint32_t i = lane; i < cur_n; i += 32u) dst_ops[i] = ld_irop(wsc.work + i);
                    __syncwarp();
                    if (d_ir_loc) {
                        arch_d::ir_loc_copy_approx(d_ir_loc + fm.ir_off, d_ir_loc + new_off, nullptr, orig_n, cur_n, lane);
                    }
                    if (lane == 0u) {
                        d_meta[jid].ir_off = new_off;
                        d_meta[jid].ir_len = cur_n;
                    }
                }
            }
            __syncwarp();
        }
        if (d_cprof && lane == 0u) {
            unsigned long long ft_end = (unsigned long long)clock64();
            atomicAdd(&d_cprof->sum_clk[5], ft_end - wb0);
            unsigned long long fdt = ft_end - ft0;
            unsigned long long prev = atomicMax(&d_cprof->max_func_clk, fdt);
            if (fdt > prev) d_cprof->max_ir_len = orig_n;
        }
    }
    if (d_cprof && lane == 0u) {
        atomicMax(&d_cprof->max_warp_clk, (unsigned long long)clock64() - warp_t0);
    }
}

// ============================================================
// PART 2: POST-REGALLOC CFG & CODE-SIZE FINISHER (`launch_ir_opt_post_ra_finish`)
// ============================================================

struct PostRaWarpSmem {
    uint16_t idx_map[MAX_POST_RA_COMPACT + 1u]; // 8194 bytes
    uint32_t tgt_any[MAX_POST_RA_COMPACT / 32u]; // 512 bytes: bit i = 1 if op[i] targeted by >= 1 jump
};

__device__ __forceinline__ bool post_ra_is_ctrl_flow(uint8_t op) {
    return op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE ||
           op == IR_UD2 || op == IR_CALL_SYM || op == IR_CALL_R64 ||
           op == IR_INLINE_ASM || op == IR_RAW_BYTES || op == IR_ASM_BARRIER;
}

__device__ __forceinline__ bool post_ra_is_comm_gp64(uint8_t op) {
    return op == IR_ADD_RR64 || op == IR_AND_RR64 || op == IR_OR_RR64 ||
           op == IR_XOR_RR64 || op == IR_IMUL_RR64;
}

__device__ __forceinline__ bool post_ra_is_comm_gp32(uint8_t op) {
    return op == IR_ADD_RR32 || op == IR_AND_RR32 || op == IR_OR_RR32 ||
           op == IR_XOR_RR32 || op == IR_IMUL_RR32;
}

__device__ __forceinline__ bool post_ra_gp_dead_at(
    const IrOp* ops, uint32_t n, uint8_t reg, uint32_t start_idx)
{
    uint16_t bit = (uint16_t)(1u << reg);
    uint32_t wk_k[8];
    uint8_t  wk_jcc[8];
    int wsp = 0;
    wk_k[wsp] = start_idx; wk_jcc[wsp] = 3u; wsp++;
    while (wsp > 0) {
        wsp--;
        uint32_t k = wk_k[wsp];
        uint8_t jcc_ok = wk_jcc[wsp];
        int jmp_hops = 0;
        int live_steps = 0;
        bool path_dead = false;
        for (int tot = 0; tot < 56 && live_steps < 32 && k < n; tot++) {
            const IrOp& o = ops[k];
            uint8_t op = o.op;
            if (op == IR_NOP) { k++; continue; }
            if (op == IR_JMP) {
                uint32_t tgt = (uint32_t)o.imm;
                if (jmp_hops < 3 && tgt < n) {
                    jmp_hops++;
                    k = tgt;
                    continue;
                }
                return false;
            }
            if (op == IR_JCC) {
                uint32_t tgt = (uint32_t)o.imm;
                if (jcc_ok != 0u && wsp <= 6 && tgt < n && k + 1u < n) {
                    uint8_t nj = (uint8_t)(jcc_ok - 1u);
                    wk_k[wsp] = tgt;    wk_jcc[wsp] = nj; wsp++;
                    wk_k[wsp] = k + 1u; wk_jcc[wsp] = nj; wsp++;
                    path_dead = true;
                    break;
                }
                return false;
            }
            live_steps++;
            if (op == IR_LEAVE || op == IR_RET) {
                if (reg == RCX || reg == RSI || reg == RDI ||
                    reg == R8  || reg == R9  || reg == R10 || reg == R11) {
                    path_dead = true;
                    break;
                }
                return false;
            }
            SelOpEff ef = sel_op_effects(o);
            if ((ef.gu & bit) != 0u) return false;
            if ((ef.gd & bit) != 0u) { path_dead = true; break; }
            if (post_ra_is_ctrl_flow(op)) return false;
            k++;
        }
        if (!path_dead) return false;
    }
    return true;
}

// Returns true iff instruction `o` reads ONLY the low <=32 bits of `reg` (never bits 63..32!).
__device__ __forceinline__ bool post_ra_op_reads_lo32_only(const IrOp& o, uint8_t reg) {
    switch (o.op) {
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_IMUL_RR32: case IR_CMP_RR32: case IR_TEST_RR32:
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_CMP_RI32: case IR_IMUL_RRI32:
        case IR_NEG32: case IR_NOT32: case IR_BSWAP32: case IR_POPCNT32: case IR_BSR32: case IR_BSF32:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32: case IR_ROL_I32: case IR_ROR_I32:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: case IR_ROL_CL32: case IR_ROR_CL32:
        case IR_CMOVCC32:
        case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVZX_RR8: case IR_MOVSX_RR8:
        case IR_MOVZX_RR16: case IR_MOVSX_RR16: case IR_MOVD_XR:
        case IR_CDQ: case IR_IDIV32: case IR_DIV32:
            return true;
        case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            // Address base `r1` uses all 64 bits; value `r2` uses only low 32/16/8 bits!
            return (o.r1 != reg && o.r2 == reg);
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_ROL_CL64: case IR_ROR_CL64:
            return (reg == RCX && o.r1 != RCX);
        default:
            return false;
    }
}

// Returns true iff bits 63..32 of `reg` are provably never read before `reg` is completely overwritten (32b or 64b def).
__device__ __forceinline__ bool post_ra_gp_hi32_dead_at(
    const IrOp* ops, uint32_t n, uint8_t reg, uint32_t start_idx)
{
    uint16_t bit = (uint16_t)(1u << reg);
    uint32_t wk_k[4];
    uint8_t  wk_jcc[4];
    int wsp = 0;
    wk_k[wsp] = start_idx; wk_jcc[wsp] = 2u; wsp++;
    while (wsp > 0) {
        wsp--;
        uint32_t k = wk_k[wsp];
        uint8_t jcc_ok = wk_jcc[wsp];
        int jmp_hops = 0;
        int live_steps = 0;
        bool path_dead = false;
        for (int tot = 0; tot < 40 && live_steps < 22 && k < n; tot++) {
            const IrOp& o = ops[k];
            uint8_t op = o.op;
            if (op == IR_NOP) { k++; continue; }
            if (op == IR_JMP) {
                uint32_t tgt = (uint32_t)o.imm;
                if (jmp_hops < 2 && tgt < n) {
                    jmp_hops++;
                    k = tgt;
                    continue;
                }
                return false;
            }
            if (op == IR_JCC) {
                uint32_t tgt = (uint32_t)o.imm;
                if (jcc_ok != 0u && wsp <= 2 && tgt < n && k + 1u < n) {
                    uint8_t nj = (uint8_t)(jcc_ok - 1u);
                    wk_k[wsp] = tgt;    wk_jcc[wsp] = nj; wsp++;
                    wk_k[wsp] = k + 1u; wk_jcc[wsp] = nj; wsp++;
                    path_dead = true;
                    break;
                }
                return false;
            }
            live_steps++;
            if (op == IR_LEAVE || op == IR_RET) {
                if (reg == RCX || reg == RSI || reg == RDI ||
                    reg == R8  || reg == R9  || reg == R10 || reg == R11) {
                    path_dead = true;
                    break;
                }
                return false;
            }
            SelOpEff ef = sel_op_effects(o);
            if ((ef.gu & bit) != 0u) {
                if (!post_ra_op_reads_lo32_only(o, reg)) return false;
                if ((ef.gd & bit) != 0u && op != IR_SETCC) { path_dead = true; break; }
            } else if ((ef.gd & bit) != 0u && op != IR_SETCC) {
                path_dead = true;
                break;
            }
            if (post_ra_is_ctrl_flow(op)) return false;
            k++;
        }
        if (!path_dead) return false;
    }
    return true;
}

// Returns true iff EFLAGS are provably overwritten before being read on all paths starting at `start_idx`.
__device__ __forceinline__ bool post_ra_flags_dead_at(
    const IrOp* ops, uint32_t n, uint32_t start_idx)
{
    uint32_t k = start_idx;
    int jmp_hops = 0;
    int live_steps = 0;
    for (int tot = 0; tot < 32 && live_steps < 18 && k < n; tot++) {
        const IrOp& o = ops[k];
        uint8_t op = o.op;
        if (op == IR_NOP) { k++; continue; }
        if (op == IR_JMP) {
            uint32_t tgt = (uint32_t)o.imm;
            if (jmp_hops < 2 && tgt < n) { jmp_hops++; k = tgt; continue; }
            return false;
        }
        if (op == IR_JCC) return false; // reads EFLAGS!
        live_steps++;
        if (op == IR_LEAVE || op == IR_RET) return true;
        SelOpEff ef = sel_op_effects(o);
        if ((ef.fl & 2u) != 0u) return false;
        if ((ef.fl & 1u) != 0u) return true;
        if (post_ra_is_ctrl_flow(op)) return false;
        k++;
    }
    return false;
}

// Returns true iff `o` provably produces a non-negative 32-bit value `[0..0x7FFFFFFF]` zero-extended in all 64 bits
// (i.e. both zext32 == 1 AND sext32 == 1!).
__device__ __forceinline__ bool is_nonneg_zext32_producer(const IrOp& o) {
    switch (o.op) {
        case IR_MOVZX_RM8: case IR_MOVZX_RM16: case IR_MOVZX_RR8: case IR_MOVZX_RR16:
        case IR_POPCNT32: case IR_POPCNT64: case IR_SETCC:
            return true;
        case IR_XOR_RR32: case IR_XOR_RR64:
            return o.r1 == o.r2;
        case IR_MOV_RI32:
            return ((uint32_t)o.imm & 0x80000000u) == 0u;
        case IR_MOV_RI64:
            return o.imm <= 0x7FFFFFFFULL;
        case IR_AND_RI32:
            return ((uint32_t)(int32_t)o.imm & 0x80000000u) == 0u;
        case IR_AND_RI64:
            return (int32_t)o.imm >= 0;
        case IR_SHR_I32:
            return (o.r2 & 31u) >= 1u;
        case IR_SHR_I64:
            return (o.r2 & 63u) >= 33u;
        default:
            return false;
    }
}

// Post-RA Canonical 32-bit Index `MOVSXD` Elimination:
// If GP reg `r` is only ever read in low 32 bits after BB0 arg-saves, every def of `r` is sext32 or upgradeable
// (`MOV_RR32 -> MOVSXD_RR`, `MOV_RM32 -> MOVSXD_RM`), and every `MOVSXD_RR dst, r` is preceded by a def of `r` on
// all paths from function entry, keep `r` canonically sign-extended and replace every `MOVSXD_RR dst, r` with `MOV_RR64`!
__device__ __noinline__ bool post_ra_elim_sext_index_warp(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmem& sm, bool has_comp_goto)
{
    if (has_comp_goto || n < 8u || n > MAX_POST_RA_COMPACT) return false;
    uint32_t chg_u = 0u;
    if (lane == 0u) {
        uint32_t bb0_end = n;
        for (uint32_t i = 3u; i < n; i++) {
            const IrOp& o = ops[i];
            if ((o.flags & 1u) != 0u || o.op == IR_JMP || o.op == IR_JCC ||
                o.op == IR_RET || o.op == IR_LEAVE || o.op == IR_CALL_SYM || o.op == IR_CALL_R64) {
                bb0_end = i;
                break;
            }
        }

        uint8_t  seen_def_bb0[16];
        uint8_t  bad_use[16];
        uint8_t  bad_def[16];
        uint16_t sext_uses[16];
        for (int r = 0; r < 16; r++) {
            seen_def_bb0[r] = 0u;
            bad_use[r] = (r == RSP || r == RBP || r == RAX || r == RDX) ? 1u : 0u;
            bad_def[r] = 0u;
            sext_uses[r] = 0u;
        }

        for (uint32_t i = 3u; i < n; i++) {
            const IrOp& o = ops[i];
            if (o.op == IR_NOP) continue;
            SelOpEff ef = sel_op_effects(o);
            uint16_t gu = ef.gu;
            while (gu) {
                int r = __ffs((uint32_t)gu) - 1;
                gu &= (uint16_t)(gu - 1u);
                if (bad_use[r]) continue;
                if (!post_ra_op_reads_lo32_only(o, (uint8_t)r)) {
                    if (!(i < bb0_end && !seen_def_bb0[r])) bad_use[r] = 1u;
                }
            }
            if (o.op == IR_MOVSXD_RR && o.r2 < 16u && (o.flags & 0x30u) == 0u) {
                uint8_t r = o.r2;
                if (!bad_use[r]) {
                    if (i < bb0_end && !seen_def_bb0[r]) bad_use[r] = 1u;
                    else if (sext_uses[r] < 65534u) sext_uses[r]++;
                }
            }
            uint16_t gd = ef.gd;
            while (gd) {
                int r = __ffs((uint32_t)gd) - 1;
                gd &= (uint16_t)(gd - 1u);
                if (i < bb0_end) seen_def_bb0[r] = 1u;
                if (bad_def[r] || bad_use[r]) continue;
                bool ok_def = ((o.flags & 0x30u) == 0u) && (
                    is_nonneg_zext32_producer(o) ||
                    o.op == IR_MOVSXD_RR || o.op == IR_MOVSXD_RM ||
                    o.op == IR_MOVSX_RR8 || o.op == IR_MOVSX_RM8 ||
                    o.op == IR_MOVSX_RR16 || o.op == IR_MOVSX_RM16 ||
                    (o.op == IR_MOV_RI64 && (int64_t)(int32_t)(uint32_t)o.imm == (int64_t)o.imm) ||
                    (o.op == IR_MOV_RR32 && o.r1 == (uint8_t)r) ||
                    (o.op == IR_MOV_RM32 && o.r1 == (uint8_t)r));
                if (!ok_def) bad_def[r] = 1u;
            }
        }

        uint16_t cand_mask = 0u;
        for (int r = 0; r < 16; r++) {
            if (!bad_use[r] && !bad_def[r] && sext_uses[r] >= 2u) {
                cand_mask |= (uint16_t)(1u << r);
            }
        }
        if (cand_mask != 0u) {
            uint16_t ok_mask = 0u;
            uint16_t cm = cand_mask;
            while (cm) {
                int r = __ffs((uint32_t)cm) - 1;
                cm &= (uint16_t)(cm - 1u);
                uint16_t rbit = (uint16_t)(1u << r);
                // Exact undef-reachability BFS from i=3 using sm.idx_map[] as visited stamp:
                // Verify NO path from entry reaches `IR_MOVSXD_RR _, r` without first defining `r`!
                for (uint32_t k = 0u; k < n; k++) sm.idx_map[k] = 0u;
                uint16_t q[128];
                uint32_t qh = 0u, qt = 0u;
                bool safe = true;
                q[qt++] = 3u;
                sm.idx_map[3u] = 1u;
                while (qh < qt && safe) {
                    uint32_t k = q[qh++];
                    while (k < n) {
                        const IrOp& o = ops[k];
                        if (o.op == IR_NOP) { k++; continue; }
                        if (o.op == IR_MOVSXD_RR && o.r2 == (uint8_t)r) { safe = false; break; }
                        SelOpEff ef = sel_op_effects(o);
                        if ((ef.gd & rbit) != 0u) break; // defined on this path!
                        if (o.op == IR_RET || o.op == IR_LEAVE || o.op == IR_UD2) break;
                        if (o.op == IR_JMP) {
                            uint32_t t = (uint32_t)o.imm;
                            if (t < n && !sm.idx_map[t]) {
                                if (qt >= 128u) { safe = false; break; }
                                sm.idx_map[t] = 1u; q[qt++] = (uint16_t)t;
                            }
                            break;
                        }
                        if (o.op == IR_JCC) {
                            uint32_t t = (uint32_t)o.imm;
                            if (t < n && !sm.idx_map[t]) {
                                if (qt >= 128u) { safe = false; break; }
                                sm.idx_map[t] = 1u; q[qt++] = (uint16_t)t;
                            }
                        }
                        k++;
                        if (k < n && sm.idx_map[k]) break;
                        if (k < n) sm.idx_map[k] = 1u;
                    }
                }
                if (safe) ok_mask |= rbit;
            }
            if (ok_mask != 0u) {
                for (uint32_t i = 3u; i < n; i++) {
                    IrOp& o = ops[i];
                    if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
                    if (o.op == IR_MOV_RR32 && o.r1 < 16u && (ok_mask & (uint16_t)(1u << o.r1)) != 0u) {
                        o.op = IR_MOVSXD_RR;
                        chg_u = 1u;
                    } else if (o.op == IR_MOV_RM32 && o.r1 < 16u && (ok_mask & (uint16_t)(1u << o.r1)) != 0u) {
                        o.op = IR_MOVSXD_RM;
                        chg_u = 1u;
                    } else if (o.op == IR_MOVSXD_RR && o.r2 < 16u && (ok_mask & (uint16_t)(1u << o.r2)) != 0u) {
                        if (o.r1 == o.r2) o.op = IR_NOP;
                        else o.op = IR_MOV_RR64;
                        chg_u = 1u;
                    }
                }
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

__device__ __forceinline__ uint32_t post_ra_next_live(const IrOp* ops, uint32_t n, uint32_t idx) {
    while (idx < n && ops[idx].op == IR_NOP) idx++;
    return idx;
}

__device__ __forceinline__ int32_t post_ra_next_in_bb(const IrOp* ops, uint32_t n, uint32_t idx) {
    uint32_t k = idx + 1u;
    while (k < n && (ops[k].flags & 1u) == 0u && ops[k].op == IR_NOP) k++;
    if (k >= n || (ops[k].flags & 1u) != 0u) return -1;
    return (int32_t)k;
}

__device__ __forceinline__ bool post_ra_is_inplace_gp64(uint8_t op) {
    return op == IR_ADD_RI64 || op == IR_SUB_RI64 || op == IR_AND_RI64 || op == IR_OR_RI64 || op == IR_XOR_RI64 ||
           op == IR_ADD_RR64 || op == IR_SUB_RR64 || op == IR_AND_RR64 || op == IR_OR_RR64 || op == IR_XOR_RR64 ||
           op == IR_IMUL_RR64 ||
           op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SAR_I64 || op == IR_ROL_I64 || op == IR_ROR_I64 ||
           op == IR_NEG64 || op == IR_NOT64 || op == IR_BSWAP64;
}

__device__ __forceinline__ bool post_ra_is_inplace_gp32(uint8_t op) {
    return op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_AND_RI32 || op == IR_OR_RI32 || op == IR_XOR_RI32 ||
           op == IR_ADD_RR32 || op == IR_SUB_RR32 || op == IR_AND_RR32 || op == IR_OR_RR32 || op == IR_XOR_RR32 ||
           op == IR_IMUL_RR32 ||
           op == IR_SHL_I32 || op == IR_SHR_I32 || op == IR_SAR_I32 || op == IR_ROL_I32 || op == IR_ROR_I32 ||
           op == IR_NEG32 || op == IR_NOT32 || op == IR_BSWAP32;
}

__device__ __forceinline__ bool post_ra_is_peep_cand(const IrOp& o0) {
    uint8_t op = o0.op;
    if (op == IR_NOP || (o0.flags & 0x30u) != 0u) return false;
    if (op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSD_RR || op == IR_MOVSS_RR ||
        op == IR_MOVSXD_RR || op == IR_MOVSXD_RM ||
        op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
        op == IR_LEA || op == IR_LEA_SIB || op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32 ||
        post_ra_is_comm_gp64(op) || post_ra_is_comm_gp32(op) || is_zext32_producer(o0)) {
        return true;
    }
    uint8_t lw = 0u;
    return is_gp_load_op(op, lw);
}

__device__ __noinline__ bool post_ra_peephole_warp(IrOp* ops, uint32_t n, uint32_t lane) {
    const int max_passes = (n > 2048u) ? 2 : 3;
    bool any_chg = false;
    for (int pass = 0; pass < max_passes; pass++) {
        uint32_t chg_u = 0u;
        for (uint32_t base = 3u; base < n; base += 32u) {
            uint32_t idx_l = base + lane;
            bool cand = false;
            if (idx_l < n) {
                const IrOp o0 = ops[idx_l];
                if (post_ra_is_peep_cand(o0)) {
                    uint8_t op = o0.op;
                    if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == o0.r2) {
                        cand = true;
                    } else if (op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                               op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
                               (op == IR_LEA && o0.r1 < 16u && o0.r2 < 16u && o0.r2 != RSP) ||
                               (op == IR_LEA_SIB && o0.r1 < 16u) ||
                               (op == IR_XOR_RR32 && o0.r1 == o0.r2 && o0.r1 < 16u)) {
                        if (o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
                            (op == IR_MOV_RI64 || op == IR_MOV_RI32 || op == IR_LEA || op == IR_LEA_SIB || op == IR_XOR_RR32 || (o0.r2 < 16u && o0.r2 != RSP))) {
                            // Always check dead-mov / dead-const / dead-lea / dead-sext / dead-zext32 / shuttle / copy-fold / LEA-fold candidates!
                            cand = true;
                        }
                    } else if (idx_l + 1u < n) {
                        const IrOp o1 = ops[idx_l + 1u];
                        uint8_t op1 = o1.op;
                        if (op1 == IR_NOP) {
                            cand = true;
                        } else if ((o1.flags & 1u) == 0u) {
                            if ((op1 == IR_MOV_RR64 || op1 == IR_MOV_RR32 ||
                                 op1 == IR_MOVZX_RR8 || op1 == IR_MOVZX_RR16 ||
                                 op1 == IR_MOVSXD_RR) && o1.r2 == o0.r1) cand = true;
                            else if ((op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32) &&
                                     (op1 == IR_ADD_RI64 || op1 == IR_ADD_RI32 || op1 == IR_SUB_RI64 || op1 == IR_SUB_RI32) &&
                                     o1.r1 == o0.r1) cand = true;
                        }
                    }
                }
            }
            uint32_t m = __ballot_sync(0xFFFFFFFFu, cand);
            if (m == 0u) continue;
            if (lane == 0u) {
                while (m) {
                    int bit = __ffs(m) - 1;
                    m &= (m - 1u);
                    uint32_t i = base + (uint32_t)bit;
                    IrOp o0 = ops[i];
                    uint8_t op = o0.op;
                    if (op == IR_NOP || (o0.flags & 0x30u) != 0u) continue;

                    // 1. Identity move elimination (NEVER IR_MOV_RR32 r, r blindly because it zero-extends!)
                    if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == o0.r2) {
                        ops[i].op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }

                    // 1b. Dead flag-free GP move/const/sext/LEA elimination (`MOV_RR64/32/RI64/RI32/MOVSXD_RR/LEA/LEA_SIB rt, ...` where `rt` is dead at i+1!)
                    if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                         op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
                         op == IR_LEA || op == IR_LEA_SIB) &&
                        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
                        !(op == IR_LEA && o0.r2 == 255u) &&
                        !((op == IR_MOV_RI64 || op == IR_MOV_RI32) && o0.imm == 0ULL && !post_ra_flags_dead_at(ops, n, i + 1u)) &&
                        post_ra_gp_dead_at(ops, n, o0.r1, i + 1u)) {
                        ops[i].op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }

                    // 1c. Dead sign-extension / zero-extension elimination (`MOVSXD_RR dst, src` / `MOV_RR32 r, r`
                    //     whose upper 32 bits are provably never read before `dst` is overwritten!)
                    if ((op == IR_MOVSXD_RR || op == IR_MOV_RR32) &&
                        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
                        post_ra_gp_hi32_dead_at(ops, n, o0.r1, i + 1u)) {
                        if (o0.r1 == o0.r2) {
                            ops[i].op = IR_NOP;
                            chg_u = 1u;
                            continue;
                        } else if (op == IR_MOVSXD_RR) {
                            ops[i].op = IR_MOV_RR32;
                            chg_u = 1u;
                            continue;
                        }
                    }

                    // 1d. Narrow load + widening zero-extension folding:
                    //     `MOVSX_RM8 r, [b+d]; MOVZX_RR8 dst, r` -> `MOVZX_RM8 dst, [b+d]` (when r==dst or r dead!)
                    //     `MOVZX_RM8 r, [b+d]; MOVZX_RR8 dst, r` -> `MOVZX_RM8 dst, [b+d]` (when r==dst or r dead!)
                    //     (Same for 16-bit!)
                    if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) &&
                        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u && ops[i1].r2 == o0.r1 &&
                            ops[i1].r1 < 16u && ops[i1].r1 != RSP && ops[i1].r1 != RBP) {
                            bool match8  = (op == IR_MOVSX_RM8  || op == IR_MOVZX_RM8)  && ops[i1].op == IR_MOVZX_RR8;
                            bool match16 = (op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) && ops[i1].op == IR_MOVZX_RR16;
                            if ((match8 || match16) &&
                                (ops[i1].r1 == o0.r1 || post_ra_gp_dead_at(ops, n, o0.r1, (uint32_t)i1 + 1u))) {
                                ops[i].op = match8 ? IR_MOVZX_RM8 : IR_MOVZX_RM16;
                                ops[i].r1 = ops[i1].r1;
                                ops[i1].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                    }

                    // 2. Redundant `MOVSXD_RR r, r` right after `MOVSXD_RR r, _` or `MOVSXD_RM r, _`
                    if (op == IR_MOVSXD_RR || op == IR_MOVSXD_RM) {
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && ops[i1].op == IR_MOVSXD_RR && ops[i1].r1 == o0.r1 && ops[i1].r2 == o0.r1) {
                            ops[i1].op = IR_NOP;
                            chg_u = 1u;
                        }
                    }

                    // 3. Redundant `MOV_RR32 r, r` right after 32-bit zero-extending producer of `r`
                    //    & Redundant `MOVSXD_RR dst, r` right after provably non-negative `[0..2^31-1]` producer of `r`!
                    if (is_zext32_producer(o0) && o0.r1 < 16u) {
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u) {
                            if (ops[i1].op == IR_MOV_RR32 && ops[i1].r1 == o0.r1 && ops[i1].r2 == o0.r1) {
                                ops[i1].op = IR_NOP;
                                chg_u = 1u;
                            } else if (is_nonneg_zext32_producer(o0) && ops[i1].op == IR_MOVSXD_RR && ops[i1].r2 == o0.r1) {
                                if (ops[i1].r1 == o0.r1) ops[i1].op = IR_NOP;
                                else ops[i1].op = IR_MOV_RR64;
                                chg_u = 1u;
                            }
                        }
                    }

                    // 4. Post-RA `MOV_RR64 r_tmp, r_src` single-use copy & shuttle folding
                    if (op == IR_MOV_RR64 && o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u &&
                        o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP) {
                        uint8_t rt = o0.r1;
                        uint8_t rs = o0.r2;
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 < 0) continue;
                        IrOp& o1 = ops[i1];
                        if ((o1.flags & 0x30u) != 0u) continue;

                        // 4a. Triangle post-RA collapse
                        if (o1.op == IR_CMOVCC64 && o1.r1 == rt && o1.r2 != rt && o1.r2 != rs) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && ops[i2].op == IR_MOV_RR64 && ops[i2].r1 == rs && ops[i2].r2 == rt &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                o1.r1 = rs;
                                ops[i].op = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }

                        // 4a2. In-place 2-address ALU/Shift/Rotate shuttle collapse:
                        // `MOV_RR64 rt, rs; OP_INPLACE rt [, r2]; MOV_RR64/32 rs, rt` (rt dead) -> `OP_INPLACE rs [, r2]`!
                        if (rs != RBP && o1.r1 == rt &&
                            (post_ra_is_inplace_gp64(o1.op) || post_ra_is_inplace_gp32(o1.op))) {
                            bool is32_inpl = post_ra_is_inplace_gp32(o1.op);
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].r1 == rs && ops[i2].r2 == rt &&
                                (ops[i2].op == IR_MOV_RR64 || (is32_inpl && ops[i2].op == IR_MOV_RR32)) &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                o1.r1 = rs;
                                if ((o1.op == IR_ADD_RR64 || o1.op == IR_SUB_RR64 || o1.op == IR_AND_RR64 ||
                                     o1.op == IR_OR_RR64  || o1.op == IR_XOR_RR64 || o1.op == IR_IMUL_RR64 ||
                                     o1.op == IR_ADD_RR32 || o1.op == IR_SUB_RR32 || o1.op == IR_AND_RR32 ||
                                     o1.op == IR_OR_RR32  || o1.op == IR_XOR_RR32 || o1.op == IR_IMUL_RR32) &&
                                    o1.r2 == rt) {
                                    o1.r2 = rs;
                                }
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }

                        // 4a3. Swap-forward `MOV_RR64 rt, rs; MOV_RR64 r2, rt` (`r2 != rt, rs`) -> `MOV_RR64 r2, rs; MOV_RR64 rt, rs`!
                        // Unlocks immediate 4a2 collapse for `*(s++)` / `*(d++)` (`mov rbx,rax; mov rax,r11; add $4,rax; mov rax,rbx`)!
                        if (o1.op == IR_MOV_RR64 && o1.r2 == rt && o1.r1 != rt && o1.r1 != rs &&
                            o1.r1 < 16u && o1.r1 != RSP && o1.r1 != RBP && !post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u)) {
                            uint8_t r2_dst = o1.r1;
                            ops[i].r1  = r2_dst;
                            ops[i].r2  = rs;
                            ops[i1].r1 = rt;
                            ops[i1].r2 = rs;
                            chg_u = 1u;
                            continue;
                        }

                        // 4a4. LEA / LEA_SIB fusion & 2-op producer-to-different-dst shuttle collapse!
                        // `MOV_RR64 rt, rs; ADD_RI64 rt, imm` (flags dead) -> `LEA rt, [rs + imm]` (or `LEA_SIB` with trailing `SHL`, or `LEA dst, [rs + imm]`!)
                        if (o1.op == IR_ADD_RI64 && o1.r1 == rt && rs != RSP &&
                            post_ra_flags_dead_at(ops, n, (uint32_t)i1 + 1u)) {
                            int32_t d32 = (int32_t)(int64_t)o1.imm;
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_MOV_RR64 && ops[i2].r2 == rt &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                (ops[i2].r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u))) {
                                ops[i1] = {IR_LEA, ops[i2].r1, rs, (uint8_t)(o1.flags & 0x30u), 0u, (uint64_t)(int64_t)d32};
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_SHL_I64 && ops[i2].r1 == rt &&
                                ops[i2].r2 >= 1u && ops[i2].r2 <= 3u && rs != RBP &&
                                post_ra_flags_dead_at(ops, n, (uint32_t)i2 + 1u)) {
                                int64_t sd = (int64_t)d32 << ops[i2].r2;
                                if (sd >= -2147483648LL && sd <= 2147483647LL) {
                                    ops[i1] = {IR_LEA_SIB, rt, 255u, (uint8_t)(o1.flags & 0x30u),
                                               ((uint32_t)ops[i2].r2 << 8) | (uint32_t)rs, (uint64_t)(int64_t)(int32_t)sd};
                                    ops[i].op  = IR_NOP;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                            ops[i1] = {IR_LEA, rt, rs, (uint8_t)(o1.flags & 0x30u), 0u, (uint64_t)(int64_t)d32};
                            ops[i].op = IR_NOP;
                            chg_u = 1u;
                            continue;
                        }
                        // `MOV_RR64 rt, rs; SHL_I64 rt, 1..3; ADD_RI32/64 rt, d2 [; MOVSXD_RR]` -> `LEA_SIB rt, [none + rs*(1<<sh) + d2]`!
                        if (o1.op == IR_SHL_I64 && o1.r1 == rt && o1.r2 >= 1u && o1.r2 <= 3u && rs != RSP && rs != RBP) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u && ops[i2].r1 == rt &&
                                (ops[i2].op == IR_ADD_RI64 || ops[i2].op == IR_ADD_RI32) &&
                                post_ra_flags_dead_at(ops, n, (uint32_t)i2 + 1u)) {
                                bool ok_shl_add = (ops[i2].op == IR_ADD_RI64);
                                if (!ok_shl_add) {
                                    int32_t i3 = post_ra_next_in_bb(ops, n, (uint32_t)i2);
                                    if (i3 >= 0 && ops[i3].op == IR_MOVSXD_RR && ops[i3].r2 == rt &&
                                        (ops[i3].r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i3 + 1u))) {
                                        ok_shl_add = true;
                                    }
                                }
                                if (ok_shl_add) {
                                    int32_t d2 = (int32_t)(int64_t)ops[i2].imm;
                                    ops[i2] = {IR_LEA_SIB, rt, 255u, (uint8_t)(o1.flags & 0x30u),
                                               ((uint32_t)o1.r2 << 8) | (uint32_t)rs, (uint64_t)(int64_t)d2};
                                    ops[i].op  = IR_NOP;
                                    ops[i1].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                        // `MOV_RR64 rt, rs; ADD_RR64 rt, r2; MOV_RR64 dst, rt` (flags dead, rt dead) -> `LEA_SIB dst, rs, r2, 0, 0`!
                        if (o1.op == IR_ADD_RR64 && o1.r1 == rt && o1.r2 != rt &&
                            rs != RSP && o1.r2 < 16u && o1.r2 != RSP &&
                            post_ra_flags_dead_at(ops, n, (uint32_t)i1 + 1u)) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_MOV_RR64 && ops[i2].r2 == rt &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                (ops[i2].r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u))) {
                                ops[i1] = {IR_LEA_SIB, ops[i2].r1, rs, (uint8_t)(o1.flags & 0x30u), (uint32_t)o1.r2, 0ULL};
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                        // `MOV_RR64 rt, rs; OP_INPLACE rt; MOV_RR64/32 dst, rt` (dst != rs, rt dead) -> `MOV_RR64 dst, rs; OP_INPLACE dst`!
                        if (o1.r1 == rt && (post_ra_is_inplace_gp64(o1.op) || post_ra_is_inplace_gp32(o1.op))) {
                            bool is32_in = post_ra_is_inplace_gp32(o1.op);
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (ops[i2].op == IR_MOV_RR64 || (is32_in && ops[i2].op == IR_MOV_RR32)) &&
                                ops[i2].r2 == rt && ops[i2].r1 != rt && ops[i2].r1 != rs &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                uint8_t dst = ops[i2].r1;
                                SelOpEff e1 = sel_op_effects(o1);
                                if (((e1.gu & (uint16_t)(1u << dst)) == 0u)) {
                                    ops[i].r1  = dst;
                                    o1.r1      = dst;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                        // `MOV_RR64 dst, src; CMP(..., src)` (src dead after CMP) -> rewrite CMP to use `dst`!
                        // Frees `src` right after `MOV_RR64` so Rule 6 collapses producer directly into `dst`!
                        if (rs != RBP && rs != RSP &&
                            ((o1.op == IR_CMP_RI64 || o1.op == IR_CMP_RI32) && o1.r1 == rs ||
                             (o1.op == IR_CMP_RR64 || o1.op == IR_CMP_RR32) && (o1.r1 == rs || o1.r2 == rs)) &&
                            post_ra_gp_dead_at(ops, n, rs, (uint32_t)i1 + 1u)) {
                            if (o1.r1 == rs) o1.r1 = rt;
                            if ((o1.op == IR_CMP_RR64 || o1.op == IR_CMP_RR32) && o1.r2 == rs) o1.r2 = rt;
                            chg_u = 1u;
                            continue;
                        }

                        // 4b. BST Address-Select pair collapse
                        if (o1.op == IR_LEA && o1.r2 == rt && o1.r1 != rt && o1.r1 != rs) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && ops[i2].op == IR_LEA && ops[i2].r1 == rt && ops[i2].r2 == rt) {
                                o1.r2 = rs;
                                ops[i2].r2 = rs;
                                ops[i].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }

                        // 4c-4f. Generalized Multi-Op Shuttle Copy-Propagation for `MOV_RR64 rt, rs` (0..4 intervening indep ops!)
                        {
                            uint16_t rt_bit = (uint16_t)(1u << rt);
                            uint16_t rs_bit = (uint16_t)(1u << rs);
                            int32_t cur_k = (int32_t)i;
                            bool folded_m64 = false;
                            for (int step = 0; step < 5; step++) {
                                cur_k = post_ra_next_in_bb(ops, n, (uint32_t)cur_k);
                                if (cur_k < 0) break;
                                IrOp& ok = ops[cur_k];
                                if ((ok.flags & 0x30u) != 0u) break;

                                // Round-trip `MOV_RR64 rt, rs; <indep>; MOV_RR64 rs, rt` -> kill `ok` (and `o0` if rt dead)!
                                if (ok.op == IR_MOV_RR64 && ok.r1 == rs && ok.r2 == rt) {
                                    ok.op = IR_NOP;
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) ops[i].op = IR_NOP;
                                    chg_u = 1u;
                                    folded_m64 = true;
                                    break;
                                }
                                uint8_t lw = 0u;
                                if (is_gp_load_op(ok.op, lw) && ok.r2 == rt) {
                                    if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOVSD_XM || ok.op == IR_MOVSS_XM) && ok.r2 == rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if (ok.op == IR_LEA && ok.r2 == rt) {
                                    if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if (ok.op == IR_LEA_SIB) {
                                    uint8_t idx_r = (uint8_t)(ok.aux & 0xFFu);
                                    bool b_hit = (ok.r2 == rt);
                                    bool i_hit = (idx_r == rt);
                                    if ((b_hit || i_hit) && (!i_hit || rs != RSP)) {
                                        if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                            if (b_hit) ok.r2 = rs;
                                            if (i_hit) ok.aux = (ok.aux & ~0xFFu) | (uint32_t)rs;
                                            ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                        }
                                        break;
                                    }
                                }
                                if ((ok.op == IR_MOV_RR64 || ok.op == IR_MOV_RR32 || ok.op == IR_MOVSXD_RR ||
                                     ok.op == IR_MOVZX_RR8 || ok.op == IR_MOVSX_RR8 ||
                                     ok.op == IR_MOVZX_RR16 || ok.op == IR_MOVSX_RR16 ||
                                     ok.op == IR_IMUL_RRI64 || ok.op == IR_IMUL_RRI32) && ok.r2 == rt) {
                                    if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_CMOVCC64 || ok.op == IR_CMOVCC32) && ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_CMP_RI64 || ok.op == IR_CMP_RI32) && ok.r1 == rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r1 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_CMP_RR64 || ok.op == IR_CMP_RR32 ||
                                     ok.op == IR_TEST_RR64 || ok.op == IR_TEST_RR32) &&
                                    (ok.r1 == rt || ok.r2 == rt)) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        if (ok.r1 == rt) ok.r1 = rs;
                                        if (ok.r2 == rt) ok.r2 = rs;
                                        ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOV_MR64 || ok.op == IR_MOV_MR32 ||
                                     ok.op == IR_MOV_MR16 || ok.op == IR_MOV_MR8) &&
                                    (ok.r1 == rt || ok.r2 == rt)) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        if (ok.r1 == rt) ok.r1 = rs;
                                        if (ok.r2 == rt) ok.r2 = rs;
                                        ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOVSD_MX || ok.op == IR_MOVSS_MX) && ok.r1 == rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r1 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((post_ra_is_comm_gp64(ok.op) || post_ra_is_comm_gp32(ok.op) ||
                                     ok.op == IR_SUB_RR64 || ok.op == IR_SUB_RR32) &&
                                    ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if (post_ra_is_ctrl_flow(ok.op)) break;
                                SelOpEff ek = sel_op_effects(ok);
                                if (((ek.gu | ek.gd) & rt_bit) != 0u || (ek.gd & rs_bit) != 0u) break;
                            }
                            if (folded_m64) continue;
                        }

                        // 4g. Post-increment/decrement load & store collapse (`*p++`, `*p++ = v`):
                        // `MOV_RR64 rt, rs; ADD/SUB_RI64 rs, imm (or LEA rs, [rs+imm]); LOAD/STORE [rt + d]`
                        // -> `LOAD/STORE [rs + d]; ADD/SUB_RI64 rs, imm` (preserves EFLAGS identically & kills MOV!)
                        if (rs != RBP && o1.r1 == rs &&
                            (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64 || (o1.op == IR_LEA && o1.r2 == rs))) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u) {
                                IrOp o2 = ops[i2];
                                uint8_t lw2 = 0u;
                                bool is_gp_ld = is_gp_load_op(o2.op, lw2);
                                bool is_fp_ld = (o2.op == IR_MOVSD_XM || o2.op == IR_MOVSS_XM);
                                if (((is_gp_ld && o2.r2 == rt && o2.r1 != rs &&
                                      (o2.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u))) ||
                                     (is_fp_ld && o2.r2 == rt &&
                                      post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)))) {
                                    IrOp new_ld = o2;
                                    new_ld.r2 = rs;
                                    new_ld.flags = (uint8_t)((o2.flags & 0x30u) | (ops[i].flags & 1u));
                                    IrOp new_inc = o1;
                                    new_inc.flags &= 0x30u;
                                    ops[i]  = new_ld;
                                    ops[i1] = new_inc;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                                bool is_gp_st = (o2.op == IR_MOV_MR64 || o2.op == IR_MOV_MR32 ||
                                                 o2.op == IR_MOV_MR16 || o2.op == IR_MOV_MR8);
                                bool is_fp_st = (o2.op == IR_MOVSD_MX || o2.op == IR_MOVSS_MX);
                                if (((is_gp_st && o2.r1 == rt && o2.r2 != rs && o2.r2 != rt) ||
                                     (is_fp_st && o2.r1 == rt)) &&
                                    post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                    IrOp new_st = o2;
                                    new_st.r1 = rs;
                                    new_st.flags = (uint8_t)((o2.flags & 0x30u) | (ops[i].flags & 1u));
                                    IrOp new_inc = o1;
                                    new_inc.flags &= 0x30u;
                                    ops[i]  = new_st;
                                    ops[i1] = new_inc;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                    }

                    // 5. Post-RA `MOV_RR32 rt, rs` folding into 32-bit consumers & 32-bit in-place shuttles!
                    if (op == IR_MOV_RR32 && o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u &&
                        o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP) {
                        uint8_t rt = o0.r1;
                        uint8_t rs = o0.r2;
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 < 0) continue;
                        IrOp& o1 = ops[i1];
                        if ((o1.flags & 0x30u) != 0u) continue;

                        // 5a. 32-bit in-place shuttle: `MOV_RR32 rt, rs; OP32 rt; MOV_RR32/64 rs, rt` (rt dead) -> `OP32 rs`!
                        if (rs != RBP && o1.r1 == rt && post_ra_is_inplace_gp32(o1.op)) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (ops[i2].op == IR_MOV_RR32 || ops[i2].op == IR_MOV_RR64) &&
                                ops[i2].r1 == rs && ops[i2].r2 == rt &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                o1.r1 = rs;
                                if ((post_ra_is_comm_gp32(o1.op) || o1.op == IR_SUB_RR32) && o1.r2 == rt) o1.r2 = rs;
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                        // 5a2. 32->64->32 in-place RI shuttle (`MOV_RR32 rt, rs; ADD/SUB/AND/OR/XOR_RI64 rt, imm; MOV_RR32 rs, rt`) -> `OP_RI32 rs, imm`!
                        if (rs != RBP && o1.r1 == rt &&
                            (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64 || o1.op == IR_AND_RI64 ||
                             o1.op == IR_OR_RI64  || o1.op == IR_XOR_RI64) &&
                            post_ra_flags_dead_at(ops, n, (uint32_t)i1 + 1u)) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_MOV_RR32 && ops[i2].r1 == rs && ops[i2].r2 == rt &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                uint8_t op32 = (o1.op == IR_ADD_RI64) ? IR_ADD_RI32 :
                                               (o1.op == IR_SUB_RI64) ? IR_SUB_RI32 :
                                               (o1.op == IR_AND_RI64) ? IR_AND_RI32 :
                                               (o1.op == IR_OR_RI64)  ? IR_OR_RI32  : IR_XOR_RI32;
                                o1.op = op32;
                                o1.r1 = rs;
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                        // 5a3. `MOV_RR32 rt, rs; OP32 rt; MOV_RR64/32 dst, rt` (dst != rs, rt dead) -> `MOV_RR32 dst, rs; OP32 dst`!
                        if (o1.r1 == rt && post_ra_is_inplace_gp32(o1.op)) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (ops[i2].op == IR_MOV_RR32 || ops[i2].op == IR_MOV_RR64) &&
                                ops[i2].r2 == rt && ops[i2].r1 != rt && ops[i2].r1 != rs &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                uint8_t dst = ops[i2].r1;
                                SelOpEff e1 = sel_op_effects(o1);
                                if ((e1.gu & (uint16_t)(1u << dst)) == 0u) {
                                    ops[i].r1  = dst;
                                    o1.r1      = dst;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                        // 5b. `MOV_RR32 rt, rs; MOV_RR64 dst, rt` (rt dead) -> `MOV_RR32 dst, rs` (zero-ext preserved!)
                        if (o1.op == IR_MOV_RR64 && o1.r2 == rt &&
                            o1.r1 < 16u && o1.r1 != RSP && o1.r1 != RBP &&
                            (o1.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u))) {
                            o1.op = IR_MOV_RR32;
                            o1.r2 = rs;
                            ops[i].op = IR_NOP;
                            chg_u = 1u;
                            continue;
                        }
                        // 5c-5d. Multi-Op Shuttle Copy-Propagation for `MOV_RR32 rt, rs` into 32-bit-only consumers (0..4 indep ops!)
                        {
                            uint16_t rt_bit = (uint16_t)(1u << rt);
                            uint16_t rs_bit = (uint16_t)(1u << rs);
                            int32_t cur_k = (int32_t)i;
                            bool folded_m32 = false;
                            for (int step = 0; step < 5; step++) {
                                cur_k = post_ra_next_in_bb(ops, n, (uint32_t)cur_k);
                                if (cur_k < 0) break;
                                IrOp& ok = ops[cur_k];
                                if ((ok.flags & 0x30u) != 0u) break;

                                if (ok.op == IR_CMOVCC32 && ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if (ok.op == IR_CMP_RI32 && ok.r1 == rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r1 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_CMP_RR32 || ok.op == IR_TEST_RR32) && (ok.r1 == rt || ok.r2 == rt)) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        if (ok.r1 == rt) ok.r1 = rs;
                                        if (ok.r2 == rt) ok.r2 = rs;
                                        ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if ((post_ra_is_comm_gp32(ok.op) || ok.op == IR_SUB_RR32) && ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOV_MR32 || ok.op == IR_MOV_MR16 || ok.op == IR_MOV_MR8) &&
                                    ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOV_RR32 || ok.op == IR_MOVSXD_RR ||
                                     ok.op == IR_MOVZX_RR8 || ok.op == IR_MOVSX_RR8 ||
                                     ok.op == IR_MOVZX_RR16 || ok.op == IR_MOVSX_RR16 || ok.op == IR_IMUL_RRI32) &&
                                    ok.r2 == rt) {
                                    if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if (post_ra_is_ctrl_flow(ok.op)) break;
                                SelOpEff ek = sel_op_effects(ok);
                                if (((ek.gu | ek.gd) & rt_bit) != 0u || (ek.gd & rs_bit) != 0u) break;
                            }
                            if (folded_m32) continue;
                        }
                    }

                    // 5e. Post-RA `LEA rt, [rs + disp]` folding into subsequent `LEA_SIB` (incl. RBP!) or load/store `[rt + d2]` (up to 3 intervening ops!)
                    if (op == IR_LEA && o0.r1 < 16u && o0.r2 < 16u &&
                        o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r1 != o0.r2) {
                        uint8_t rt = o0.r1;
                        uint8_t rs = o0.r2;
                        uint16_t rt_bit = (uint16_t)(1u << rt);
                        uint16_t rs_bit = (uint16_t)(1u << rs);
                        int64_t d0 = (int64_t)(int32_t)o0.imm;
                        int32_t cur_k = (int32_t)i;
                        bool folded_lea = false;
                        for (int step = 0; step < 4; step++) {
                            cur_k = post_ra_next_in_bb(ops, n, (uint32_t)cur_k);
                            if (cur_k < 0) break;
                            IrOp& ok = ops[cur_k];
                            if ((ok.flags & 0x30u) != 0u) break;
                            if (ok.op == IR_LEA_SIB && ok.r2 == rt && (uint8_t)(ok.aux & 0xFFu) != rt) {
                                int64_t nd = d0 + (int64_t)(int32_t)ok.imm;
                                if (nd >= -2147483648LL && nd <= 2147483647LL &&
                                    (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u))) {
                                    ok.r2 = rs;
                                    ok.imm = (uint64_t)(int64_t)(int32_t)nd;
                                    ops[i].op = IR_NOP;
                                    chg_u = 1u;
                                    folded_lea = true;
                                }
                                break;
                            }
                            if (rs != RBP) {
                                uint8_t kw = 0u; bool kxmm = false;
                                if (is_any_mem_store(ok.op, kw, kxmm) && ok.r1 == rt && (kxmm || ok.r2 != rt)) {
                                    int64_t nd = d0 + (int64_t)(int32_t)ok.imm;
                                    if (nd >= -2147483648LL && nd <= 2147483647LL &&
                                        post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r1 = rs;
                                        ok.imm = (uint64_t)(int64_t)(int32_t)nd;
                                        ops[i].op = IR_NOP;
                                        chg_u = 1u;
                                        folded_lea = true;
                                    }
                                    break;
                                }
                                if (is_any_mem_load(ok.op, kw, kxmm) && ok.r2 == rt) {
                                    int64_t nd = d0 + (int64_t)(int32_t)ok.imm;
                                    if (nd >= -2147483648LL && nd <= 2147483647LL &&
                                        ((!kxmm && ok.r1 == rt) || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u))) {
                                        ok.r2 = rs;
                                        ok.imm = (uint64_t)(int64_t)(int32_t)nd;
                                        ops[i].op = IR_NOP;
                                        chg_u = 1u;
                                        folded_lea = true;
                                    }
                                    break;
                                }
                            }
                            if (post_ra_is_ctrl_flow(ok.op)) break;
                            SelOpEff ek = sel_op_effects(ok);
                            if (((ek.gu | ek.gd) & rt_bit) != 0u || (ek.gd & rs_bit) != 0u) break;
                        }
                        if (folded_lea) continue;
                    }

                    // 5g. Fold `IR_LEA_SIB r, [... + d1]; ADD_RI64 r, d2` (or `ADD_RI32 r, d2; MOVSXD_RR dst, r`) -> `IR_LEA_SIB r, [... + d1+d2]`!
                    if (op == IR_LEA_SIB && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                        uint8_t rt = o0.r1;
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u && ops[i1].r1 == rt &&
                            (ops[i1].op == IR_ADD_RI64 || ops[i1].op == IR_ADD_RI32) &&
                            post_ra_flags_dead_at(ops, n, (uint32_t)i1 + 1u)) {
                            int64_t nd = (int64_t)(int32_t)o0.imm + (int64_t)(int32_t)ops[i1].imm;
                            if (nd >= -2147483648LL && nd <= 2147483647LL) {
                                bool ok_fold = (ops[i1].op == IR_ADD_RI64);
                                if (!ok_fold) {
                                    int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                                    if (i2 >= 0 && ops[i2].op == IR_MOVSXD_RR && ops[i2].r2 == rt &&
                                        (ops[i2].r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u))) {
                                        ok_fold = true;
                                    }
                                }
                                if (ok_fold) {
                                    ops[i].imm = (uint64_t)(int64_t)(int32_t)nd;
                                    ops[i1].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                    }

                    // 5f. Fold zero-idiom `XOR_RR32 rt, rt; MOV_RR32/64 dst, rt` (rt dead) -> `XOR_RR32 dst, dst`!
                    if (op == IR_XOR_RR32 && o0.r1 == o0.r2 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                        uint8_t rt = o0.r1;
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && (ops[i1].op == IR_MOV_RR32 || ops[i1].op == IR_MOV_RR64) &&
                            ops[i1].r2 == rt && ops[i1].r1 != rt && ops[i1].r1 < 16u &&
                            ops[i1].r1 != RSP && ops[i1].r1 != RBP &&
                            (ops[i1].flags & 0x30u) == 0u &&
                            post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u)) {
                            ops[i].r1 = ops[i1].r1;
                            ops[i].r2 = ops[i1].r1;
                            ops[i1].op = IR_NOP;
                            chg_u = 1u;
                            continue;
                        }
                    }

                    // 6. Post-RA Destination Folding (`PRODUCER rt; MOV_RR64/32 dst, rt`)
                    {
                        uint8_t lw = 0u;
                        bool is_dest_foldable64 =
                            is_gp_load_op(op, lw) ||
                            op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
                            op == IR_LEA || op == IR_LEA_SIB || op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32;
                        bool is_dest_foldable32 =
                            op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16 ||
                            op == IR_MOV_RI32 || op == IR_IMUL_RRI32;
                        if (is_dest_foldable64 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                            uint8_t rt = o0.r1;
                            int32_t i1 = post_ra_next_in_bb(ops, n, i);
                            if (i1 >= 0 && ops[i1].r2 == rt &&
                                (ops[i1].op == IR_MOV_RR64 || (is_dest_foldable32 && ops[i1].op == IR_MOV_RR32)) &&
                                ops[i1].r1 != rt && ops[i1].r1 < 16u &&
                                ops[i1].r1 != RSP && ops[i1].r1 != RBP &&
                                (ops[i1].flags & 0x30u) == 0u &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u)) {
                                ops[i].r1 = ops[i1].r1;
                                ops[i1].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                        if ((op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32) &&
                            o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                            uint8_t rt = o0.r1;
                            int32_t i1 = post_ra_next_in_bb(ops, n, i);
                            if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u && ops[i1].r1 == rt &&
                                ((op == IR_IMUL_RRI64 && (ops[i1].op == IR_ADD_RI64 || ops[i1].op == IR_SUB_RI64)) ||
                                 (op == IR_IMUL_RRI32 && (ops[i1].op == IR_ADD_RI32 || ops[i1].op == IR_SUB_RI32)))) {
                                int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                                if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u && ops[i2].r2 == rt &&
                                    (ops[i2].op == IR_MOV_RR64 || (op == IR_IMUL_RRI32 && ops[i2].op == IR_MOV_RR32)) &&
                                    ops[i2].r1 != rt && ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                    post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                    uint8_t dst = ops[i2].r1;
                                    ops[i].r1  = dst;
                                    ops[i1].r1 = dst;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                        if ((post_ra_is_comm_gp64(op) || post_ra_is_comm_gp32(op)) &&
                            o0.r1 < 16u && o0.r2 < 16u && o0.r1 != o0.r2 &&
                            o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP) {
                            bool is32_c = post_ra_is_comm_gp32(op);
                            uint8_t rt  = o0.r1;
                            uint8_t dst = o0.r2;
                            int32_t i1 = post_ra_next_in_bb(ops, n, i);
                            if (i1 >= 0 &&
                                (ops[i1].op == IR_MOV_RR64 || (is32_c && ops[i1].op == IR_MOV_RR32)) &&
                                ops[i1].r1 == dst && ops[i1].r2 == rt &&
                                (ops[i1].flags & 0x30u) == 0u &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u)) {
                                ops[i].r1 = dst;
                                ops[i].r2 = rt;
                                ops[i1].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }
        if (__shfl_sync(0xFFFFFFFFu, chg_u, 0) == 0u) break;
        any_chg = true;
    }
    return any_chg;
}

struct PostRaMemEnt {
    int32_t disp;
    uint8_t base_reg;
    uint8_t val_reg;
    uint8_t load_op;  // 0 = from store (4/8B), else exact GP load opcode
    uint8_t width;
    uint8_t valid;
};

struct PostRaCmpState {
    uint64_t imm;
    uint8_t  op;
    uint8_t  r1;
    uint8_t  r2;
    uint8_t  valid;
};

struct PostRaSibReg {
    int32_t disp;
    uint8_t base_reg; // 0..15 or 255
    uint8_t idx_reg;  // 0..15
    uint8_t sc;
    uint8_t valid;
};

struct PostRaSibMemEnt {
    int32_t disp;
    uint8_t base_reg;
    uint8_t idx_reg;
    uint8_t sc;
    uint8_t val_reg;
    uint8_t load_op; // 0 = from store (4/8B), else exact GP load opcode
    uint8_t width;
    uint8_t valid;
};

struct PostRaStateSnap {
    uint32_t       tgt;
    int8_t         copy_of[16];
    uint64_t       cval[16];
    uint16_t       cvalid_m;
    uint16_t       zext32_m;
    uint16_t       sext32_m;
    uint16_t       rbp_local_m;
    PostRaMemEnt   mem[8];
    PostRaCmpState cmp;
    uint8_t        valid;
};

// Post-RA Local + Single-Predecessor Heap/SIB Load CSE, Store-to-Load Forwarding,
// Redundant Constant-Load & Redundant CMP Elimination!
// Runs AFTER register allocation when hot pointers (`s`, `cur`, `target`, `cctx`) live in dedicated registers!
__device__ __noinline__ bool post_ra_load_cse_warp(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmem& sm,
    bool allow_non_rbp_mem_opt, bool allow_rbp_local_opt, bool allow_strict_alias, bool has_any_rbp_lea, bool has_comp_goto)
{
    if (has_comp_goto || n < 6u || n > 16384u) return false;
    const bool use_snap = (n <= MAX_POST_RA_COMPACT);

    // 32-lane parallel incoming jump count into sm.idx_map[0..n) when n <= 4096
    if (use_snap) {
        for (uint32_t i = lane; i < n; i += 32u) sm.idx_map[i] = 0u;
        __syncwarp();
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t t = (uint32_t)ops[i].imm;
                if (t < n) {
                    uint32_t* wptr = (uint32_t*)((uintptr_t)&sm.idx_map[t] & ~3ULL);
                    uint32_t shift = (uint32_t)(((uintptr_t)&sm.idx_map[t] & 2u) * 8u);
                    atomicAdd(wptr, 1u << shift);
                }
            }
        }
        __syncwarp();
    }

    uint32_t chg_u = 0u;
    if (lane == 0u) {
        int8_t copy_of[16];
        uint64_t reg_cval[16];
        uint16_t reg_cvalid_m = 0u;
        uint16_t reg_zext32_m = 0u;
        uint16_t reg_sext32_m = 0u;
        uint16_t reg_rbp_local_m = 0u;
        PostRaSibReg reg_sib[16];
        PostRaSibMemEnt sib_mem[8];
        PostRaMemEnt mem[8];
        PostRaCmpState last_cmp{};
        PostRaStateSnap snaps[4];
        uint8_t mem_rr = 0u;
        uint8_t sib_rr = 0u;
        uint8_t snap_rr = 0u;
        for (int s = 0; s < 4; s++) snaps[s].valid = 0u;

        auto reset_state = [&]() {
            for (int r = 0; r < 16; r++) { copy_of[r] = -1; reg_cval[r] = 0ULL; reg_sib[r].valid = 0u; }
            reg_cvalid_m = 0u; reg_zext32_m = 0u; reg_sext32_m = 0u; reg_rbp_local_m = 0u;
            for (int k = 0; k < 8; k++) { mem[k].valid = 0u; sib_mem[k].valid = 0u; }
            last_cmp.valid = 0u;
        };
        auto clear_mem = [&]() {
            for (int k = 0; k < 8; k++) { mem[k].valid = 0u; sib_mem[k].valid = 0u; }
        };
        auto canon = [&](uint8_t r) -> uint8_t {
            if (r < 16u && copy_of[r] >= 0) return (uint8_t)copy_of[r];
            return r;
        };
        auto clobber_reg = [&](uint8_t r) {
            if (r >= 16u) return;
            uint16_t rbit = (uint16_t)(1u << r);
            reg_cvalid_m &= (uint16_t)~rbit;
            reg_zext32_m &= (uint16_t)~rbit;
            reg_sext32_m &= (uint16_t)~rbit;
            reg_rbp_local_m &= (uint16_t)~rbit;
            reg_sib[r].valid = 0u;
            copy_of[r] = -1;
            int8_t new_root = -1;
            for (int k = 0; k < 16; k++) {
                if (copy_of[k] == (int8_t)r) {
                    if (new_root < 0) {
                        new_root = (int8_t)k;
                        copy_of[k] = -1;
                    } else {
                        copy_of[k] = new_root;
                    }
                }
            }
            for (int k = 0; k < 16; k++) {
                if (!reg_sib[k].valid) continue;
                if (reg_sib[k].base_reg == r) {
                    if (new_root >= 0) reg_sib[k].base_reg = (uint8_t)new_root;
                    else { reg_sib[k].valid = 0u; continue; }
                }
                if (reg_sib[k].idx_reg == r) {
                    if (new_root >= 0) reg_sib[k].idx_reg = (uint8_t)new_root;
                    else reg_sib[k].valid = 0u;
                }
            }
            for (int m = 0; m < 8; m++) {
                if (mem[m].valid) {
                    if (mem[m].base_reg == r) {
                        if (new_root >= 0) mem[m].base_reg = (uint8_t)new_root;
                        else { mem[m].valid = 0u; }
                    }
                    if (mem[m].valid && mem[m].val_reg == r) {
                        if (new_root >= 0) mem[m].val_reg = (uint8_t)new_root;
                        else mem[m].valid = 0u;
                    }
                }
                if (sib_mem[m].valid) {
                    if (sib_mem[m].base_reg == r) {
                        if (new_root >= 0) sib_mem[m].base_reg = (uint8_t)new_root;
                        else { sib_mem[m].valid = 0u; continue; }
                    }
                    if (sib_mem[m].idx_reg == r) {
                        if (new_root >= 0) sib_mem[m].idx_reg = (uint8_t)new_root;
                        else { sib_mem[m].valid = 0u; continue; }
                    }
                    if (sib_mem[m].val_reg == r) {
                        if (new_root >= 0) sib_mem[m].val_reg = (uint8_t)new_root;
                        else sib_mem[m].valid = 0u;
                    }
                }
            }
            if (last_cmp.valid) {
                if (last_cmp.r1 == r) {
                    if (new_root >= 0) last_cmp.r1 = (uint8_t)new_root;
                    else last_cmp.valid = 0u;
                }
                if (last_cmp.valid && (last_cmp.op == IR_CMP_RR64 || last_cmp.op == IR_CMP_RR32) && last_cmp.r2 == r) {
                    if (new_root >= 0) last_cmp.r2 = (uint8_t)new_root;
                    else last_cmp.valid = 0u;
                }
            }
        };
        auto mem_insert = [&](uint8_t base_r, int32_t disp, uint8_t val_r, uint8_t load_op, uint8_t w) {
            if (base_r >= 16u || val_r >= 16u || base_r == RSP || val_r == RSP) return;
            int empty_i = -1;
            for (int m = 0; m < 8; m++) {
                if (mem[m].valid) {
                    if (mem[m].base_reg == base_r && mem[m].disp == disp && mem[m].width == w) {
                        mem[m].val_reg = val_r;
                        mem[m].load_op = load_op;
                        return;
                    }
                } else if (empty_i < 0) {
                    empty_i = m;
                }
            }
            int slot = (empty_i >= 0) ? empty_i : (int)(mem_rr++ & 7u);
            mem[slot] = {disp, base_r, val_r, load_op, w, 1u};
        };
        auto sib_mem_insert = [&](uint8_t base_r, uint8_t idx_r, uint8_t sc, int32_t disp, uint8_t val_r, uint8_t load_op, uint8_t w) {
            if ((base_r >= 16u && base_r != 255u) || idx_r >= 16u || val_r >= 16u || base_r == RSP || val_r == RSP) return;
            int empty_i = -1;
            for (int m = 0; m < 8; m++) {
                if (sib_mem[m].valid) {
                    if (sib_mem[m].base_reg == base_r && sib_mem[m].idx_reg == idx_r &&
                        sib_mem[m].sc == sc && sib_mem[m].disp == disp && sib_mem[m].width == w) {
                        sib_mem[m].val_reg = val_r;
                        sib_mem[m].load_op = load_op;
                        return;
                    }
                } else if (empty_i < 0) {
                    empty_i = m;
                }
            }
            int slot = (empty_i >= 0) ? empty_i : (int)(sib_rr++ & 7u);
            sib_mem[slot] = {disp, base_r, idx_r, sc, val_r, load_op, w, 1u};
        };
        auto is_sole_pred_target = [&](uint32_t tgt) -> bool {
            if (!use_snap || tgt >= n || sm.idx_map[tgt] != 1u) return false;
            for (int32_t k = (int32_t)tgt - 1; k >= 3; k--) {
                uint8_t kop = ops[k].op;
                if (kop == IR_NOP) continue;
                return (kop == IR_JMP || kop == IR_RET || kop == IR_UD2);
            }
            return false;
        };
        auto save_snap = [&](uint32_t tgt) {
            int slot = -1;
            for (int s = 0; s < 4; s++) {
                if (!snaps[s].valid || snaps[s].tgt == tgt) { slot = s; break; }
            }
            if (slot < 0) slot = (int)(snap_rr++ & 3u);
            snaps[slot].tgt = tgt;
            for (int r = 0; r < 16; r++) { snaps[slot].copy_of[r] = copy_of[r]; snaps[slot].cval[r] = reg_cval[r]; }
            snaps[slot].cvalid_m = reg_cvalid_m;
            snaps[slot].zext32_m = reg_zext32_m;
            snaps[slot].sext32_m = reg_sext32_m;
            snaps[slot].rbp_local_m = reg_rbp_local_m;
            for (int m = 0; m < 8; m++)  snaps[slot].mem[m] = mem[m];
            snaps[slot].cmp = last_cmp;
            snaps[slot].valid = 1u;
        };

        reset_state();
        bool prev_uncond = false;
        for (uint32_t i = 3u; i < n; i++) {
            IrOp& o = ops[i];
            if ((o.flags & 1u) != 0u) {
                bool restored = false;
                if (use_snap && prev_uncond && sm.idx_map[i] == 1u) {
                    for (int s = 0; s < 4; s++) {
                        if (snaps[s].valid && snaps[s].tgt == i) {
                            for (int r = 0; r < 16; r++) { copy_of[r] = snaps[s].copy_of[r]; reg_cval[r] = snaps[s].cval[r]; reg_sib[r].valid = 0u; }
                            reg_cvalid_m = snaps[s].cvalid_m;
                            reg_zext32_m = snaps[s].zext32_m;
                            reg_sext32_m = snaps[s].sext32_m;
                            reg_rbp_local_m = snaps[s].rbp_local_m;
                            for (int m = 0; m < 8; m++) { mem[m] = snaps[s].mem[m]; sib_mem[m].valid = 0u; }
                            last_cmp = snaps[s].cmp;
                            snaps[s].valid = 0u;
                            restored = true;
                            break;
                        }
                    }
                }
                if (!restored) reset_state();
                prev_uncond = false;
            }
            uint8_t op = o.op;
            if (op == IR_NOP) continue;

            if (op == IR_JMP || op == IR_RET || op == IR_UD2) {
                if (op == IR_JMP) {
                    uint32_t tgt = (uint32_t)o.imm;
                    if (tgt > i && is_sole_pred_target(tgt)) save_snap(tgt);
                }
                reset_state();
                prev_uncond = true;
                continue;
            }
            if (op == IR_JCC) {
                uint32_t tgt = (uint32_t)o.imm;
                if (tgt > i && is_sole_pred_target(tgt)) save_snap(tgt);
                prev_uncond = false;
                continue;
            }
            prev_uncond = false;

            if (op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM ||
                op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR || op == IR_XCHG_MR ||
                op == IR_REP_MOVSB || op == IR_REP_STOSB || op == IR_LEA_TLS) {
                reset_state();
                continue;
            }
            if ((o.flags & 0x30u) != 0u) {
                clear_mem();
                last_cmp.valid = 0u;
                SelOpEff ef = sel_op_effects(o);
                uint16_t gd = ef.gd;
                while (gd) { int r = __ffs((uint32_t)gd) - 1; gd &= (uint16_t)(gd - 1u); clobber_reg((uint8_t)r); }
                continue;
            }

            // Multi-use canonical copy substitution for read-only GP source operands:
            // Substitutes `canon(r)` when `copy_of[r] >= 0` (so multi-use shuttle `MOV_RR64` dies in follow-up peephole!)
            {
                auto subst_ro = [&](uint8_t& reg, bool allow_rsp_no) {
                    if (reg < 16u && copy_of[reg] >= 0) {
                        uint8_t c = canon(reg);
                        if (c < 16u && c != reg && (!allow_rsp_no || c != RSP)) {
                            reg = c;
                            chg_u = 1u;
                        }
                    }
                };
                uint8_t mw_s = 0u; bool mx_s = false;
                if (op == IR_LEA && o.r2 < 16u && o.r2 != RBP) {
                    subst_ro(o.r2, true);
                } else if (op == IR_LEA_SIB) {
                    if (o.r2 < 16u && o.r2 != RBP) subst_ro(o.r2, true);
                    uint8_t ir_s = (uint8_t)(o.aux & 0xFFu);
                    if (ir_s < 16u && copy_of[ir_s] >= 0) {
                        uint8_t c = canon(ir_s);
                        if (c < 16u && c != RSP && c != ir_s) {
                            o.aux = (o.aux & ~0xFFu) | (uint32_t)c;
                            chg_u = 1u;
                        }
                    }
                } else if (is_any_mem_load(op, mw_s, mx_s) && o.r2 < 16u && o.r2 != RBP && o.r2 != RSP) {
                    subst_ro(o.r2, true);
                } else if (is_any_mem_store(op, mw_s, mx_s)) {
                    if (o.r1 < 16u && o.r1 != RBP && o.r1 != RSP) subst_ro(o.r1, true);
                    if (!mx_s && o.r2 < 16u) subst_ro(o.r2, true);
                } else if (op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_TEST_RR64 || op == IR_TEST_RR32) {
                    subst_ro(o.r1, true);
                    subst_ro(o.r2, true);
                } else if (op == IR_CMP_RI64 || op == IR_CMP_RI32) {
                    subst_ro(o.r1, true);
                } else if (op == IR_ADD_RR64 || op == IR_SUB_RR64 || op == IR_AND_RR64 || op == IR_OR_RR64 ||
                           op == IR_XOR_RR64 || op == IR_IMUL_RR64 ||
                           op == IR_ADD_RR32 || op == IR_SUB_RR32 || op == IR_AND_RR32 || op == IR_OR_RR32 ||
                           op == IR_XOR_RR32 || op == IR_IMUL_RR32 ||
                           op == IR_CMOVCC64 || op == IR_CMOVCC32 ||
                           op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32 ||
                           op == IR_MOVZX_RR8 || op == IR_MOVSX_RR8 || op == IR_MOVZX_RR16 || op == IR_MOVSX_RR16) {
                    subst_ro(o.r2, true);
                }
            }

            // Redundant constant-load elimination (kills repeated `mov $0x80078071, %edx` in unrolled adler32 / divmod!)
            if ((op == IR_MOV_RI32 || op == IR_MOV_RI64) && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint64_t cv = (op == IR_MOV_RI32) ? (uint64_t)(uint32_t)o.imm : o.imm;
                uint16_t rbit = (uint16_t)(1u << o.r1);
                if ((reg_cvalid_m & rbit) != 0u && reg_cval[o.r1] == cv &&
                    (cv != 0ULL || post_ra_flags_dead_at(ops, n, i + 1u))) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                    continue;
                }
                if (cv == 0ULL) last_cmp.valid = 0u;
                clobber_reg(o.r1);
                reg_cvalid_m |= rbit;
                reg_cval[o.r1] = cv;
                if ((cv >> 32) == 0ULL) reg_zext32_m |= rbit;
                if ((int64_t)(int32_t)(uint32_t)cv == (int64_t)cv) reg_sext32_m |= rbit;
                continue;
            }

            if (op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u &&
                o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
                uint8_t src_root = canon(o.r2);
                if (canon(o.r1) == src_root) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                    continue;
                }
                uint16_t sbit = (uint16_t)(1u << o.r2);
                uint16_t dbit = (uint16_t)(1u << o.r1);
                bool scv = (reg_cvalid_m & sbit) != 0u;
                uint64_t scval = reg_cval[o.r2];
                bool sz = (reg_zext32_m & sbit) != 0u;
                bool ss = (reg_sext32_m & sbit) != 0u;
                bool srl = (reg_rbp_local_m & sbit) != 0u;
                PostRaSibReg ssib = reg_sib[o.r2];
                clobber_reg(o.r1);
                src_root = canon(o.r2);
                if (src_root != o.r1) copy_of[o.r1] = (int8_t)src_root;
                if (scv) { reg_cvalid_m |= dbit; reg_cval[o.r1] = scval; }
                if (sz)  reg_zext32_m |= dbit;
                if (ss)  reg_sext32_m |= dbit;
                if (srl) reg_rbp_local_m |= dbit;
                if (ssib.valid && ssib.base_reg != o.r1 && ssib.idx_reg != o.r1) reg_sib[o.r1] = ssib;
                continue;
            }

            if (op == IR_MOV_RR32 && o.r1 < 16u && o.r2 < 16u &&
                o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
                uint16_t sbit = (uint16_t)(1u << o.r2);
                uint16_t dbit = (uint16_t)(1u << o.r1);
                if ((reg_zext32_m & sbit) != 0u) {
                    uint8_t src_root = canon(o.r2);
                    if (canon(o.r1) == src_root) {
                        o.op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }
                    // Source is already zext32 -> downgrade MOV_RR32 to MOV_RR64 so peephole folds it into 64-bit ops!
                    o.op = IR_MOV_RR64;
                    bool scv = (reg_cvalid_m & sbit) != 0u;
                    uint64_t scval = reg_cval[o.r2];
                    bool ss = (reg_sext32_m & sbit) != 0u;
                    clobber_reg(o.r1);
                    src_root = canon(o.r2);
                    if (src_root != o.r1) copy_of[o.r1] = (int8_t)src_root;
                    if (scv) { reg_cvalid_m |= dbit; reg_cval[o.r1] = scval; }
                    reg_zext32_m |= dbit;
                    if (ss) reg_sext32_m |= dbit;
                    chg_u = 1u;
                    continue;
                }
                bool scv = (reg_cvalid_m & sbit) != 0u;
                uint64_t scval = (uint64_t)(uint32_t)reg_cval[o.r2];
                clobber_reg(o.r1);
                reg_zext32_m |= dbit;
                if (scv) {
                    reg_cvalid_m |= dbit;
                    reg_cval[o.r1] = scval;
                    if ((scval & 0x80000000ULL) == 0ULL) reg_sext32_m |= dbit;
                }
                continue;
            }

            if (op == IR_MOVSXD_RR && o.r1 < 16u && o.r2 < 16u &&
                o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
                uint16_t sbit = (uint16_t)(1u << o.r2);
                uint16_t dbit = (uint16_t)(1u << o.r1);
                if ((reg_sext32_m & sbit) != 0u) {
                    uint8_t src_root = canon(o.r2);
                    if (canon(o.r1) == src_root) {
                        o.op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }
                    o.op = IR_MOV_RR64;
                    bool scv = (reg_cvalid_m & sbit) != 0u;
                    uint64_t scval = reg_cval[o.r2];
                    bool sz = (reg_zext32_m & sbit) != 0u;
                    clobber_reg(o.r1);
                    src_root = canon(o.r2);
                    if (src_root != o.r1) copy_of[o.r1] = (int8_t)src_root;
                    if (scv) { reg_cvalid_m |= dbit; reg_cval[o.r1] = scval; }
                    if (sz)  reg_zext32_m |= dbit;
                    reg_sext32_m |= dbit;
                    chg_u = 1u;
                    continue;
                }
                clobber_reg(o.r1);
                reg_sext32_m |= dbit;
                continue;
            }

            if (op == IR_LEA && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                bool is_rl = (o.r2 == RBP) || (o.r2 < 16u && (reg_rbp_local_m & (uint16_t)(1u << o.r2)) != 0u);
                clobber_reg(o.r1);
                if (is_rl) reg_rbp_local_m |= (uint16_t)(1u << o.r1);
                continue;
            }

            if (op == IR_LEA_SIB && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint8_t br = (o.r2 < 16u) ? canon(o.r2) : o.r2;
                uint8_t ir = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc = (uint8_t)((o.aux >> 8) & 0xFFu);
                if (ir < 16u) ir = canon(ir);
                int32_t d = (int32_t)(int64_t)o.imm;
                bool is_rl = (br == RBP) || (br < 16u && (reg_rbp_local_m & (uint16_t)(1u << br)) != 0u);
                // Find alternate live alias if clobbering br or ir in-place
                uint8_t rec_br = br, rec_ir = ir;
                if (o.r1 == br) {
                    rec_br = 254u;
                    for (int k = 0; k < 16; k++) if (k != (int)o.r1 && copy_of[k] == (int8_t)br) { rec_br = (uint8_t)k; break; }
                }
                if (o.r1 == ir) {
                    rec_ir = 254u;
                    for (int k = 0; k < 16; k++) if (k != (int)o.r1 && copy_of[k] == (int8_t)ir) { rec_ir = (uint8_t)k; break; }
                }
                clobber_reg(o.r1);
                if (is_rl) reg_rbp_local_m |= (uint16_t)(1u << o.r1);
                if ((rec_br < 16u || rec_br == 255u) && rec_ir < 16u && rec_br != o.r1 && rec_ir != o.r1) {
                    reg_sib[o.r1] = {d, (uint8_t)((rec_br < 16u) ? canon(rec_br) : 255u), canon(rec_ir), sc, 1u};
                }
                continue;
            }

            // GP Memory Load CSE / Store-to-Load Forwarding (including SIB-addressed loads like `w[i-15]` in SHA-256!)
            uint8_t lw = 0u;
            bool load_opt_ok = allow_non_rbp_mem_opt ||
                (allow_rbp_local_opt && o.r2 < 16u && (reg_rbp_local_m & (uint16_t)(1u << o.r2)) != 0u);
            if (load_opt_ok && is_gp_load_op(op, lw) && o.r2 != RBP && o.r2 != RSP &&
                o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint8_t cb = canon(o.r2);
                int32_t d  = (int32_t)(int64_t)o.imm;
                PostRaSibReg psib = (o.r2 < 16u) ? reg_sib[o.r2] : PostRaSibReg{0, 0, 0, 0, 0u};
                int hit_m = -1;
                for (int m = 0; m < 8; m++) {
                    if (!mem[m].valid || mem[m].base_reg != cb || mem[m].disp != d || mem[m].width != lw) continue;
                    if (mem[m].load_op == op ||
                        (mem[m].load_op == 0u && (op == IR_MOV_RM64 || op == IR_MOV_RM32))) {
                        hit_m = m;
                        break;
                    }
                }
                int hit_sib = -1;
                if (hit_m < 0 && psib.valid) {
                    int64_t tot_d = (int64_t)psib.disp + (int64_t)d;
                    if (tot_d >= -2147483648LL && tot_d <= 2147483647LL) {
                        int32_t sd = (int32_t)tot_d;
                        uint8_t sb = (psib.base_reg < 16u) ? canon(psib.base_reg) : psib.base_reg;
                        uint8_t si = canon(psib.idx_reg);
                        for (int m = 0; m < 8; m++) {
                            if (!sib_mem[m].valid || sib_mem[m].base_reg != sb || sib_mem[m].idx_reg != si ||
                                sib_mem[m].sc != psib.sc || sib_mem[m].disp != sd || sib_mem[m].width != lw) continue;
                            if (sib_mem[m].load_op == op ||
                                (sib_mem[m].load_op == 0u && (op == IR_MOV_RM64 || op == IR_MOV_RM32))) {
                                hit_sib = m;
                                break;
                            }
                        }
                    }
                }
                if (hit_m >= 0 || hit_sib >= 0) {
                    uint8_t vr = (hit_m >= 0) ? canon(mem[hit_m].val_reg) : canon(sib_mem[hit_sib].val_reg);
                    uint8_t src_lop = (hit_m >= 0) ? mem[hit_m].load_op : sib_mem[hit_sib].load_op;
                    bool need_zext32 = (src_lop == 0u && op == IR_MOV_RM32);
                    if (!need_zext32 && canon(o.r1) == vr) {
                        o.op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }
                    o.op  = need_zext32 ? IR_MOV_RR32 : IR_MOV_RR64;
                    o.r2  = vr;
                    o.aux = 0u;
                    o.imm = 0ULL;
                    clobber_reg(o.r1);
                    if (!need_zext32) {
                        uint8_t vr2 = canon(vr);
                        if (vr2 != o.r1) copy_of[o.r1] = (int8_t)vr2;
                    }
                    if (is_zext32_producer({op, o.r1, 0, 0, 0, 0})) reg_zext32_m |= (uint16_t)(1u << o.r1);
                    if (is_nonneg_zext32_producer({op, o.r1, 0, 0, 0, 0}) || op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16) {
                        reg_sext32_m |= (uint16_t)(1u << o.r1);
                    }
                    chg_u = 1u;
                    continue;
                }
                // Miss: record loaded value in mem[] and sib_mem[]!
                uint8_t rec_base = cb;
                if (o.r1 == cb) {
                    rec_base = 255u;
                    for (int k = 0; k < 16; k++) {
                        if (k != (int)o.r1 && copy_of[k] == (int8_t)cb) { rec_base = (uint8_t)k; break; }
                    }
                }
                uint8_t rec_sb = psib.base_reg, rec_si = psib.idx_reg;
                if (psib.valid) {
                    if (o.r1 == rec_sb) {
                        rec_sb = 254u;
                        for (int k = 0; k < 16; k++) if (k != (int)o.r1 && copy_of[k] == (int8_t)psib.base_reg) { rec_sb = (uint8_t)k; break; }
                    }
                    if (o.r1 == rec_si) {
                        rec_si = 254u;
                        for (int k = 0; k < 16; k++) if (k != (int)o.r1 && copy_of[k] == (int8_t)psib.idx_reg) { rec_si = (uint8_t)k; break; }
                    }
                }
                clobber_reg(o.r1);
                if (is_zext32_producer(o)) reg_zext32_m |= (uint16_t)(1u << o.r1);
                if (is_nonneg_zext32_producer(o) || op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16) {
                    reg_sext32_m |= (uint16_t)(1u << o.r1);
                }
                if (rec_base < 16u && rec_base != o.r1) {
                    mem_insert(canon(rec_base), d, o.r1, op, lw);
                }
                if (psib.valid && (rec_sb < 16u || rec_sb == 255u) && rec_si < 16u && rec_sb != o.r1 && rec_si != o.r1) {
                    int64_t tot_d = (int64_t)psib.disp + (int64_t)d;
                    if (tot_d >= -2147483648LL && tot_d <= 2147483647LL) {
                        sib_mem_insert((rec_sb < 16u) ? canon(rec_sb) : 255u, canon(rec_si), psib.sc, (int32_t)tot_d, o.r1, op, lw);
                    }
                }
                continue;
            }

            // Memory Store: alias-aware invalidation + store-to-load recording (mem[] and sib_mem[]!)
            uint8_t sw = 0u; bool sx = false;
            if (is_any_mem_store(op, sw, sx)) {
                if (o.r1 == RBP) {
                    if (has_any_rbp_lea) clear_mem();
                } else if (o.r1 == RSP || o.r1 >= 16u) {
                    clear_mem();
                } else {
                    uint8_t cb = canon(o.r1);
                    int64_t st_lo = (int64_t)(int32_t)o.imm;
                    int64_t st_hi = st_lo + (int64_t)sw;
                    for (int m = 0; m < 8; m++) {
                        if (!mem[m].valid) continue;
                        if (mem[m].base_reg == cb) {
                            int64_t e_lo = (int64_t)mem[m].disp;
                            int64_t e_hi = e_lo + (int64_t)mem[m].width;
                            if (e_hi <= st_lo || st_hi <= e_lo) continue;
                            mem[m].valid = 0u;
                        } else {
                            bool no_alias = allow_strict_alias &&
                                ((sw == 2u && (mem[m].width == 4u || mem[m].width == 8u)) ||
                                 ((sw == 4u || sw == 8u) && mem[m].width == 2u));
                            if (!no_alias) mem[m].valid = 0u;
                        }
                    }
                    PostRaSibReg st_sib = reg_sib[o.r1];
                    if (st_sib.valid) {
                        uint8_t sb = (st_sib.base_reg < 16u) ? canon(st_sib.base_reg) : st_sib.base_reg;
                        uint8_t si = canon(st_sib.idx_reg);
                        int64_t s_lo = (int64_t)st_sib.disp + st_lo;
                        int64_t s_hi = s_lo + (int64_t)sw;
                        for (int m = 0; m < 8; m++) {
                            if (!sib_mem[m].valid) continue;
                            if (sib_mem[m].base_reg == sb && sib_mem[m].idx_reg == si && sib_mem[m].sc == st_sib.sc) {
                                int64_t e_lo = (int64_t)sib_mem[m].disp;
                                int64_t e_hi = e_lo + (int64_t)sib_mem[m].width;
                                if (e_hi <= s_lo || s_hi <= e_lo) continue;
                                sib_mem[m].valid = 0u;
                            } else {
                                sib_mem[m].valid = 0u;
                            }
                        }
                        if (!sx && (sw == 8u || sw == 4u) && o.r2 < 16u && o.r2 != RSP &&
                            s_lo >= -2147483648LL && s_lo <= 2147483647LL) {
                            sib_mem_insert(sb, si, st_sib.sc, (int32_t)s_lo, canon(o.r2), 0u, sw);
                        }
                    } else {
                        for (int m = 0; m < 8; m++) sib_mem[m].valid = 0u;
                    }
                    if (!sx && (sw == 8u || sw == 4u) && o.r2 < 16u && o.r2 != RSP) {
                        mem_insert(cb, (int32_t)st_lo, canon(o.r2), 0u, sw);
                    }
                }
                continue;
            }

            // Redundant CMP elimination (e.g. BST `if (k == cur->key) ...; cur = (k < cur->key) ? ...`)
            if (op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) {
                uint8_t c1 = canon(o.r1);
                uint8_t c2 = (op == IR_CMP_RR64 || op == IR_CMP_RR32) ? canon(o.r2) : 0u;
                if (last_cmp.valid && last_cmp.op == op &&
                    last_cmp.r1 == c1 && last_cmp.r2 == c2 && last_cmp.imm == o.imm) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                    continue;
                }
                last_cmp = {o.imm, op, c1, c2, 1u};
                continue;
            }

            // Generic instruction: update flags, clobber defined GP regs, and propagate zext32/sext32/zero-idiom!
            SelOpEff ef = sel_op_effects(o);
            if ((ef.fl & 1u) != 0u) last_cmp.valid = 0u;
            uint16_t gd = ef.gd;
            while (gd) {
                int r = __ffs((uint32_t)gd) - 1;
                gd &= (uint16_t)(gd - 1u);
                clobber_reg((uint8_t)r);
            }
            if ((op == IR_XOR_RR32 || op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint16_t rbit = (uint16_t)(1u << o.r1);
                reg_cvalid_m |= rbit;
                reg_cval[o.r1] = 0ULL;
                reg_zext32_m |= rbit;
                reg_sext32_m |= rbit;
            } else if (o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && ef.gd == (uint16_t)(1u << o.r1)) {
                uint16_t rbit = (uint16_t)(1u << o.r1);
                if (is_zext32_producer(o)) reg_zext32_m |= rbit;
                if (is_nonneg_zext32_producer(o) || op == IR_MOVSXD_RM ||
                    op == IR_MOVSX_RR8 || op == IR_MOVSX_RM8 || op == IR_MOVSX_RR16 || op == IR_MOVSX_RM16) {
                    reg_sext32_m |= rbit;
                }
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

// Post-RA Dead Unread `[RBP - disp]` Store Elimination:
// Kills stack-frame stores left over by inlining/unrolling/SROA (e.g. `rotr32` arg slots in `sha256_blocks`)
// whose `[d, d+w)` interval does not overlap any `IR_LEA [RBP]` object span or any `[RBP - disp]` load/atomic.
__device__ __noinline__ bool post_ra_dse_rbp_stores_warp(
    IrOp* ops, uint32_t n, uint32_t lane, bool has_comp_goto)
{
    if (has_comp_goto || n < 6u || n > MAX_POST_RA_COMPACT) return false;
    uint32_t chg_u = 0u;
    if (lane == 0u) {
        int32_t lea_lo[16], lea_hi[16];
        uint32_t n_lea = 0u;
        int32_t rd_lo[64], rd_hi[64];
        uint32_t n_rd = 0u;
        bool safe = true;

        for (uint32_t i = 3u; i < n; i++) {
            const IrOp& o = ops[i];
            uint8_t op = o.op;
            if (op == IR_NOP) continue;
            if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                op == IR_REP_MOVSB || op == IR_REP_STOSB ||
                (op == IR_MOV_RR64 && o.r2 == RBP) ||
                (op == IR_LEA_SIB && (o.r2 == RBP || (uint8_t)(o.aux & 0xFFu) == RBP))) {
                safe = false; break;
            }
            if (op == IR_LEA && o.r2 == RBP) {
                if (o.aux == 0u || o.aux > 0x1000000u) { safe = false; break; }
                int32_t d = (int32_t)(int64_t)o.imm;
                int32_t h = (int32_t)((int64_t)d + (int64_t)o.aux);
                bool dup = false;
                for (uint32_t k = 0u; k < n_lea; k++) {
                    if (lea_lo[k] == d && lea_hi[k] == h) { dup = true; break; }
                }
                if (!dup) {
                    if (n_lea >= 16u) { safe = false; break; }
                    lea_lo[n_lea] = d; lea_hi[n_lea] = h; n_lea++;
                }
                continue;
            }
            if ((op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR || op == IR_XCHG_MR) && o.r1 == RBP) {
                safe = false; break;
            }
            uint8_t lw = 0u; bool lxmm = false;
            if (is_any_mem_load(op, lw, lxmm) && o.r2 == RBP) {
                int32_t d = (int32_t)(int64_t)o.imm;
                int32_t h = d + (int32_t)lw;
                if (d < 0) {
                    bool dup = false;
                    for (uint32_t k = 0u; k < n_rd; k++) {
                        if (rd_lo[k] <= d && rd_hi[k] >= h) { dup = true; break; }
                    }
                    if (!dup) {
                        if (n_rd >= 64u) { safe = false; break; }
                        rd_lo[n_rd] = d; rd_hi[n_rd] = h; n_rd++;
                    }
                }
            }
        }

        if (safe) {
            for (uint32_t i = 3u; i < n; i++) {
                IrOp& o = ops[i];
                uint8_t sw = 0u; bool sx = false;
                if ((o.flags & 0x30u) != 0u || !is_any_mem_store(o.op, sw, sx) || o.r1 != RBP) continue;
                int32_t d = (int32_t)(int64_t)o.imm;
                if (d >= 0) continue;
                int32_t h = d + (int32_t)sw;
                bool used = false;
                for (uint32_t k = 0u; k < n_lea; k++) {
                    if (d < lea_hi[k] && h > lea_lo[k]) { used = true; break; }
                }
                if (!used) {
                    for (uint32_t k = 0u; k < n_rd; k++) {
                        if (d < rd_hi[k] && h > rd_lo[k]) { used = true; break; }
                    }
                }
                if (!used) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                }
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

// Post-RA Repeated SIB-Load Scratch-Reg Hoist:
// Catches `LEA_SIB rAddr, [base+idx*sc+disp]; MOV_RM32/64 rAddr, [rAddr]; OP_UNARY rAddr; MOV_RR64 rDst, rAddr`
// followed by 1+ identical `LEA_SIB + MOV_RM32/64` in the same BB (e.g. `w[i-15]`/`w[i-2]` loaded 3x in SHA-256!).
// Loads once into a dead caller-saved scratch reg `r_free`, moves+rotates directly in `rDst`, and replaces
// subsequent redundant `(LEA_SIB, MOV_RM)` pairs with `MOV_RR64 orig_dst, r_free` + `IR_NOP` (ZERO IR growth!).
__device__ __noinline__ bool post_ra_hoist_repeated_sib_loads_warp(
    IrOp* ops, uint32_t n, uint32_t lane, bool allow_non_rbp_mem_opt, bool allow_rbp_local_opt, bool has_comp_goto)
{
    if ((!allow_non_rbp_mem_opt && !allow_rbp_local_opt) || has_comp_goto || n < 10u || n > MAX_POST_RA_COMPACT) return false;
    uint32_t chg_u = 0u;
    if (lane == 0u) {
        auto is_unary_imm_inplace = [](uint8_t op, bool is32) -> bool {
            if (is32) {
                return op == IR_ROR_I32 || op == IR_ROL_I32 || op == IR_SHR_I32 || op == IR_SHL_I32 ||
                       op == IR_SAR_I32 || op == IR_NOT32 || op == IR_NEG32 || op == IR_BSWAP32 ||
                       op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_AND_RI32 || op == IR_OR_RI32 || op == IR_XOR_RI32;
            }
            return op == IR_ROR_I64 || op == IR_ROL_I64 || op == IR_SHR_I64 || op == IR_SHL_I64 ||
                   op == IR_SAR_I64 || op == IR_NOT64 || op == IR_NEG64 || op == IR_BSWAP64 ||
                   op == IR_ADD_RI64 || op == IR_SUB_RI64 || op == IR_AND_RI64 || op == IR_OR_RI64 || op == IR_XOR_RI64;
        };
        static const uint8_t kScratchOrder[8] = {RDX, RDI, R11, R10, R9, R8, RCX, RSI};

        uint16_t rbp_local_m = 0u;
        for (uint32_t i = 3u; i < n; i++) {
            const IrOp o0 = ops[i];
            if ((o0.flags & 1u) != 0u) rbp_local_m = 0u;
            if (o0.op == IR_NOP) continue;
            if (post_ra_is_ctrl_flow(o0.op)) { rbp_local_m = 0u; continue; }

            bool base_is_rbp_local = false;
            if (o0.op == IR_LEA_SIB) {
                base_is_rbp_local = (o0.r2 == RBP) ||
                    (o0.r2 < 16u && (rbp_local_m & (uint16_t)(1u << o0.r2)) != 0u);
            }

            if ((allow_non_rbp_mem_opt || (allow_rbp_local_opt && base_is_rbp_local)) &&
                i + 5u < n &&
                o0.op == IR_LEA_SIB && (o0.flags & 0x30u) == 0u &&
                o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                uint8_t rAddr = o0.r1;
                uint8_t base  = o0.r2;
                uint8_t idx   = (uint8_t)(o0.aux & 0xFFu);
                if (!((base < 16u && base == rAddr) || idx == rAddr)) {
                    int32_t i1 = post_ra_next_in_bb(ops, n, i);
                    int32_t i2 = (i1 >= 0) ? post_ra_next_in_bb(ops, n, (uint32_t)i1) : -1;
                    int32_t i3 = (i2 >= 0) ? post_ra_next_in_bb(ops, n, (uint32_t)i2) : -1;
                    if (i3 >= 0) {
                        const IrOp o1 = ops[i1];
                        const IrOp o2 = ops[i2];
                        const IrOp o3 = ops[i3];
                        bool is32 = (o1.op == IR_MOV_RM32);
                        if ((is32 || o1.op == IR_MOV_RM64) && (o1.flags & 0x30u) == 0u &&
                            o1.r1 == rAddr && o1.r2 == rAddr && o1.imm == 0ULL &&
                            (o2.flags & 0x30u) == 0u && o2.r1 == rAddr && is_unary_imm_inplace(o2.op, is32) &&
                            (o3.flags & 0x30u) == 0u && o3.r2 == rAddr &&
                            (o3.op == IR_MOV_RR64 || (is32 && o3.op == IR_MOV_RR32)) &&
                            o3.r1 != rAddr && o3.r1 < 16u && o3.r1 != RSP && o3.r1 != RBP &&
                            o3.r1 != base && o3.r1 != idx &&
                            post_ra_gp_dead_at(ops, n, rAddr, (uint32_t)i3 + 1u)) {
                            uint16_t touched = (uint16_t)((1u << rAddr) | (1u << o3.r1) | (1u << idx));
                            if (base < 16u) touched |= (uint16_t)(1u << base);
                            uint32_t hit_j[4], hit_j1[4];
                            uint32_t nhits = 0u;
                            uint16_t touched_at_last = touched;
                            uint32_t last_j1 = (uint32_t)i3;
                            int32_t k = (int32_t)i3;
                            for (int step = 0; step < 32 && nhits < 4u; step++) {
                                k = post_ra_next_in_bb(ops, n, (uint32_t)k);
                                if (k < 0) break;
                                const IrOp& ok = ops[k];
                                uint8_t kop = ok.op;
                                if ((ok.flags & 0x30u) != 0u || post_ra_is_ctrl_flow(kop)) break;
                                uint8_t sw = 0u; bool sx = false;
                                if (is_any_mem_store(kop, sw, sx) ||
                                    kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR || kop == IR_XCHG_MR ||
                                    kop == IR_REP_MOVSB || kop == IR_REP_STOSB) break;

                                if (kop == IR_LEA_SIB && ok.r2 == base && ok.aux == o0.aux && ok.imm == o0.imm &&
                                    ok.r1 < 16u && ok.r1 != RSP && ok.r1 != RBP) {
                                    int32_t k1 = post_ra_next_in_bb(ops, n, (uint32_t)k);
                                    if (k1 >= 0 && ops[k1].op == o1.op && (ops[k1].flags & 0x30u) == 0u &&
                                        ops[k1].r2 == ok.r1 && ops[k1].imm == 0ULL &&
                                        ops[k1].r1 < 16u && ops[k1].r1 != RSP && ops[k1].r1 != RBP &&
                                        (ops[k1].r1 == ok.r1 || post_ra_gp_dead_at(ops, n, ok.r1, (uint32_t)k1 + 1u))) {
                                        SelOpEff ek = sel_op_effects(ok);
                                        SelOpEff ek1 = sel_op_effects(ops[k1]);
                                        touched |= (uint16_t)(ek.gu | ek.gd | ek1.gu | ek1.gd);
                                        hit_j[nhits] = (uint32_t)k;
                                        hit_j1[nhits] = (uint32_t)k1;
                                        nhits++;
                                        touched_at_last = touched;
                                        last_j1 = (uint32_t)k1;
                                        k = k1;
                                        continue;
                                    }
                                }
                                SelOpEff ek = sel_op_effects(ok);
                                if ((base < 16u && (ek.gd & (uint16_t)(1u << base)) != 0u) ||
                                    (ek.gd & (uint16_t)(1u << idx)) != 0u) break;
                                touched |= (uint16_t)(ek.gu | ek.gd);
                            }
                            if (nhits > 0u) {
                                uint8_t r_free = 255u;
                                for (int c = 0; c < 8; c++) {
                                    uint8_t cand_r = kScratchOrder[c];
                                    if ((touched_at_last & (uint16_t)(1u << cand_r)) != 0u) continue;
                                    if (post_ra_gp_dead_at(ops, n, cand_r, last_j1 + 1u)) {
                                        r_free = cand_r;
                                        break;
                                    }
                                }
                                if (r_free != 255u) {
                                    ops[i1].r1 = r_free;
                                    IrOp new_op = o2;
                                    new_op.r1 = o3.r1;
                                    new_op.flags &= 0x30u;
                                    ops[i2] = {IR_MOV_RR64, o3.r1, r_free, (uint8_t)(o2.flags & 1u), 0u, 0ULL};
                                    ops[i3] = new_op;
                                    for (uint32_t h = 0u; h < nhits; h++) {
                                        uint32_t j = hit_j[h], j1 = hit_j1[h];
                                        ops[j]  = {IR_MOV_RR64, ops[j1].r1, r_free, (uint8_t)(ops[j].flags & 1u), 0u, 0ULL};
                                        ops[j1].op = IR_NOP;
                                    }
                                    chg_u = 1u;
                                    rbp_local_m &= (uint16_t)~touched_at_last;
                                    if (base < 16u && base_is_rbp_local) rbp_local_m |= (uint16_t)(1u << base);
                                    i = last_j1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Update `rbp_local_m` provenance for `o0`
            if (o0.op == IR_LEA && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                bool rl = (o0.r2 == RBP) || (o0.r2 < 16u && (rbp_local_m & (uint16_t)(1u << o0.r2)) != 0u);
                if (rl) rbp_local_m |= (uint16_t)(1u << o0.r1);
                else    rbp_local_m &= (uint16_t)~(1u << o0.r1);
            } else if (o0.op == IR_LEA_SIB && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                if (base_is_rbp_local) rbp_local_m |= (uint16_t)(1u << o0.r1);
                else                   rbp_local_m &= (uint16_t)~(1u << o0.r1);
            } else if (o0.op == IR_MOV_RR64 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                if (o0.r2 < 16u && (rbp_local_m & (uint16_t)(1u << o0.r2)) != 0u) rbp_local_m |= (uint16_t)(1u << o0.r1);
                else rbp_local_m &= (uint16_t)~(1u << o0.r1);
            } else {
                SelOpEff e0 = sel_op_effects(o0);
                rbp_local_m &= (uint16_t)~e0.gd;
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

__device__ __noinline__ bool post_ra_cfg_finish_warp(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmem& sm, bool has_comp_goto)
{
    if (has_comp_goto) return false;
    const bool use_bitmap = (n <= MAX_POST_RA_COMPACT);

    bool any_chg = false;
    const uint32_t max_iters = use_bitmap ? 3u : 2u;
    for (uint32_t iter = 0u; iter < max_iters; iter++) {
        uint32_t changed_u = 0u;
        uint32_t step34_chg_u = 0u;

        // 1. 32-lane parallel jump-chain threading (JMP -> JMP and JCC -> JMP, up to 6 hops, cycle-safe)
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op != IR_JMP && op != IR_JCC) continue;
            uint32_t orig_t = (uint32_t)ops[i].imm;
            uint32_t t = post_ra_next_live(ops, n, orig_t);
            for (int hop = 0; hop < 6; hop++) {
                if (t < n && ops[t].op == IR_JMP) {
                    uint32_t t2 = post_ra_next_live(ops, n, (uint32_t)ops[t].imm);
                    if (t2 < n && t2 != t && t2 != i) {
                        t = t2;
                        continue;
                    }
                }
                break;
            }
            if (t < n && t != orig_t) {
                ops[i].imm = (uint64_t)t;
                changed_u = 1u;
            }
        }
        __syncwarp();

        // 2. Build incoming-target bitmap (O(N) 32-lane parallel for ALL function sizes!
        //    For n <= 4096 uses SMEM bitmap; for n > 4096 uses bit 1 of ops[t].flags -> O(1) lookup, ZERO O(N^2)!)
        auto mark_targets_parallel = [&]() {
            if (use_bitmap) {
                uint32_t words = (n + 31u) >> 5;
                for (uint32_t w = lane; w < words; w += 32u) sm.tgt_any[w] = 0u;
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    uint8_t op = ops[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        uint32_t t = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                        if (t < n) atomicOr(&sm.tgt_any[t >> 5], 1u << (t & 31u));
                    }
                }
            } else {
                for (uint32_t i = lane; i < n; i += 32u) ops[i].flags &= (uint8_t)~2u;
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    uint8_t op = ops[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        uint32_t t = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                        if (t < n) {
                            atomicOr((uint32_t*)((uintptr_t)&ops[t] & ~3ULL),
                                     2u << ((((uintptr_t)&ops[t].flags) & 3u) * 8u));
                        }
                    }
                }
            }
            __syncwarp();
        };

        mark_targets_parallel();

        auto is_targeted = [&](uint32_t idx) -> bool {
            if (use_bitmap) return (sm.tgt_any[idx >> 5] & (1u << (idx & 31u))) != 0u;
            return (ops[idx].flags & 2u) != 0u;
        };

        // 3 & 4 (32-lane warp-ballot filtered): Invert `JCC cc, after_j; JMP real_tgt` and kill fallthrough jumps!
        for (uint32_t base = 0u; base < n; base += 32u) {
            uint32_t idx_l = base + lane;
            uint8_t op_l = (idx_l < n) ? ops[idx_l].op : IR_NOP;
            uint32_t m_br = __ballot_sync(0xFFFFFFFFu, op_l == IR_JCC || op_l == IR_JMP);
            if (m_br == 0u) continue;
            if (lane == 0u) {
                while (m_br) {
                    int b = __ffs(m_br) - 1;
                    m_br &= (m_br - 1u);
                    uint32_t i = base + (uint32_t)b;
                    uint8_t op = ops[i].op;
                    if (op == IR_JCC) {
                        uint32_t j = post_ra_next_live(ops, n, i + 1u);
                        if (j < n && ops[j].op == IR_JMP) {
                            uint32_t after_j = post_ra_next_live(ops, n, j + 1u);
                            uint32_t over_t  = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                            if (over_t == after_j && after_j < n) {
                                uint32_t real_tgt = (uint32_t)ops[j].imm;
                                ops[i].r1  = (uint8_t)(ops[i].r1 ^ 1u);
                                ops[i].imm = (uint64_t)real_tgt;
                                if (!is_targeted(j)) {
                                    ops[j].op = IR_NOP;
                                }
                                changed_u = 1u;
                                step34_chg_u = 1u;
                            }
                        }
                    }
                    op = ops[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        uint32_t after_i  = post_ra_next_live(ops, n, i + 1u);
                        uint32_t tgt_live = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                        if (tgt_live == after_i && after_i < n) {
                            ops[i].op = IR_NOP;
                            changed_u = 1u;
                            step34_chg_u = 1u;
                        }
                    }
                }
            }
            __syncwarp();
        }

        // 5. Recompute targets ONLY if step 3/4 modified branches, then prune dead untargeted tail!
        if (__shfl_sync(0xFFFFFFFFu, step34_chg_u, 0) != 0u) {
            mark_targets_parallel();
        }
        for (uint32_t base = 3u; base < n; base += 32u) {
            uint32_t idx_l = base + lane;
            uint8_t op_l = (idx_l < n) ? ops[idx_l].op : IR_NOP;
            uint32_t m_term = __ballot_sync(0xFFFFFFFFu, op_l == IR_JMP || op_l == IR_RET || op_l == IR_UD2);
            if (m_term == 0u) continue;
            if (lane == 0u) {
                while (m_term) {
                    int b = __ffs(m_term) - 1;
                    m_term &= (m_term - 1u);
                    uint32_t i = base + (uint32_t)b;
                    uint8_t op = ops[i].op;
                    if (op == IR_JMP || op == IR_RET || op == IR_UD2) {
                        uint32_t k = i + 1u;
                        while (k < n) {
                            if (ops[k].op == IR_NOP) { k++; continue; }
                            if (is_targeted(k)) break;
                            ops[k].op = IR_NOP;
                            changed_u = 1u;
                            k++;
                        }
                    }
                }
            }
            __syncwarp();
        }

        if (__any_sync(0xFFFFFFFFu, changed_u != 0u) == 0) break;
        any_chg = true;
    }
    return any_chg;
}

__global__ void k_ir_opt_post_ra_finish(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    PostProfRec* __restrict__ d_prof = nullptr,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    __shared__ PostRaWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;
    uint32_t n_warps = gridDim.x * WARPS_PER_BLOCK;
    PostRaWarpSmem& sm = s_smem[wid_blk];
    unsigned long long warp_t0 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
    uint32_t warp_jobs = 0u;

    for (uint32_t idx = g_wid; idx < num_jobs; idx += n_warps) {
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        uint32_t cfl = env.compile_flags;
        if (cf_opt_level(cfl) < 2u || (cfl & CF_SYNTAX_ONLY) != 0u) continue;

        IrFuncMeta fm = d_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 4u || n > 65536u) continue;
        uint32_t orig_n = n;
        IrOp* ops = d_ir_arena + fm.ir_off;

        unsigned long long pt0 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (d_prof && lane == 0u) {
            warp_jobs++;
            atomicAdd(&d_prof->n_run, 1u);
            if (n > MAX_POST_RA_COMPACT) atomicAdd(&d_prof->n_gt4k, 1u);
            atomicMax(&d_prof->max_ir_len, n);
        }

        // Detect inline asm, computed goto, branches, RBP-LEAs, and existing NOPs (32-lane parallel)
        uint32_t my_asm = 0u, my_cg = 0u, my_br = 0u, my_nop = 0u, my_rlea = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) my_asm = 1u;
            else if ((op == IR_LEA && ops[i].r2 == 255u) || (op == IR_CALL_R64 && ops[i].r2 == 1u)) my_cg = 1u;
            else if (op == IR_JMP || op == IR_JCC) my_br = 1u;
            else if (op == IR_NOP) my_nop = 1u;
            else if (op == IR_LEA && ops[i].r2 == RBP) my_rlea = 1u;
        }
        if (__any_sync(0xFFFFFFFFu, my_asm != 0u) != 0) continue;
        bool has_comp_goto    = (__any_sync(0xFFFFFFFFu, my_cg != 0u) != 0);
        bool has_br           = (__any_sync(0xFFFFFFFFu, my_br != 0u) != 0);
        bool has_nop          = (__any_sync(0xFFFFFFFFu, my_nop != 0u) != 0);
        bool has_any_rbp_lea       = (__any_sync(0xFFFFFFFFu, my_rlea != 0u) != 0);
        bool allow_strict          = ((cfl & CF_NO_STRICT_ALIASING) == 0u);
        bool allow_non_rbp_mem_opt = (ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[0].aux == 0x5A01u);
        bool allow_rbp_local_opt   = allow_non_rbp_mem_opt || (ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[0].aux == 0x5A02u);
        if (lane == 0u && ops[0].op == IR_PUSH && ops[0].r1 == RBP && (ops[0].aux == 0x5A01u || ops[0].aux == 0x5A02u)) {
            ops[0].aux = 0u;
        }
        __syncwarp();

        // Refresh branch targets before peepholes (always clear stale bit 0; only scan branches if present!)
        if (has_br || has_comp_goto) {
            refresh_branch_targets(ops, n, lane);
        } else {
            for (uint32_t i = lane; i < n; i += 32u) ops[i].flags &= 0x30u;
            __syncwarp();
        }
        unsigned long long pt1 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        // Step A0a: Post-RA dead unread `[RBP - disp]` store elimination (runs BEFORE LEA [RBP] -> LEA_SIB folding!)
        bool dse_rbp_chg = post_ra_dse_rbp_stores_warp(ops, n, lane, has_comp_goto);
        unsigned long long pt2 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        // Step A0b: Canonical 32-bit index MOVSXD elimination!
        bool sext_chg = post_ra_elim_sext_index_warp(ops, n, lane, sm, has_comp_goto);
        unsigned long long pt3 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        // Step A (32-lane warp-ballot filtered): post-RA move/CMOV/LEA/shuttle cleanup
        bool peep_chg = post_ra_peephole_warp(ops, n, lane) || sext_chg || dse_rbp_chg;
        unsigned long long pt4 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        // Step A1b: Hoist repeated SIB loads (e.g. `w[i-15]`/`w[i-2]` 3x in SHA-256) into a dead caller-saved reg!
        bool sib_chg  = post_ra_hoist_repeated_sib_loads_warp(ops, n, lane, allow_non_rbp_mem_opt, allow_rbp_local_opt, has_comp_goto);
        unsigned long long pt5 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        // Step A2: Post-RA heap/SIB-load CSE, multi-use copy subst, store-to-load forwarding, const-load & redundant CMP elimination!
        bool cse_chg  = post_ra_load_cse_warp(ops, n, lane, sm, allow_non_rbp_mem_opt, allow_rbp_local_opt, allow_strict, has_any_rbp_lea, has_comp_goto);
        unsigned long long pt6 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (sib_chg || cse_chg) {
            peep_chg = post_ra_peephole_warp(ops, n, lane) || peep_chg;
        }
        unsigned long long pt7 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        peep_chg = peep_chg || sib_chg || cse_chg;
        // Step B (32-lane warp): CFG jump finish (O(N), skipped completely when function has 0 branches!)
        bool cfg_chg  = (has_br && !has_comp_goto) ? post_ra_cfg_finish_warp(ops, n, lane, sm, false) : false;
        unsigned long long pt8 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        // Step C: In-place dense IR_NOP compaction (skipped completely when unchanged and no NOPs exist!)
        bool compacted = false;
        if ((peep_chg || cfg_chg || has_nop) && n <= MAX_POST_RA_COMPACT) {
            uint32_t out_p = 0u;
            uint32_t exc_mask = (1u << lane) - 1u;
            for (uint32_t base = 0u; base < n; base += 32u) {
                uint32_t i = base + lane;
                bool live = (i < n) && (ops[i].op != IR_NOP);
                uint32_t m = __ballot_sync(0xFFFFFFFFu, live);
                if (i < n) sm.idx_map[i] = (uint16_t)(out_p + (uint32_t)__popc(m & exc_mask));
                out_p += (uint32_t)__popc(m);
            }
            if (lane == 0u) sm.idx_map[n] = (uint16_t)out_p;
            __syncwarp();
            uint32_t new_n = out_p;

            if (new_n >= 3u && new_n < n) {
                // Remap ALL branch & label-LEA targets in parallel BEFORE moving ops!
                if (has_br || has_comp_goto) {
                    for (uint32_t i = lane; i < n; i += 32u) {
                        uint8_t op = ops[i].op;
                        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && ops[i].r2 == 255u)) {
                            uint32_t old_t = (uint32_t)ops[i].imm;
                            uint32_t nt = (old_t <= n) ? (uint32_t)sm.idx_map[old_t] : new_n;
                            if (nt >= new_n) nt = new_n - 1u;
                            ops[i].imm = (uint64_t)nt;
                        }
                    }
                    __syncwarp();
                }

                // Left-to-right in-place compaction (`w <= i` always!)
                if (lane == 0u) {
                    uint32_t w = 0u;
                    for (uint32_t i = 0u; i < n; i++) {
                        if (ops[i].op != IR_NOP) {
                            if (w != i) ops[w] = ops[i];
                            w++;
                        }
                    }
                    d_meta[jid].ir_len = new_n;
                }
                __syncwarp();
                if (d_ir_loc) {
                    arch_d::ir_loc_compact_inplace(d_ir_loc + fm.ir_off, n, new_n, sm.idx_map, lane);
                }
                n = new_n;
                compacted = true;
            }
        }

        // Final exact `flags & 1u` refresh ONLY if CFG/compaction moved or retargeted branches!
        if ((cfg_chg || compacted) && (has_br || has_comp_goto)) {
            refresh_branch_targets(ops, n, lane);
        }
        if (d_prof && lane == 0u) {
            unsigned long long pt9 = (unsigned long long)clock64();
            unsigned long long d[9] = {pt1-pt0, pt2-pt1, pt3-pt2, pt4-pt3, pt5-pt4, pt6-pt5, pt7-pt6, pt8-pt7, pt9-pt8};
            for (int k = 0; k < 9; k++) atomicAdd(&d_prof->sum_clk[k], d[k]);
            unsigned long long tot = pt9 - pt0;
            atomicAdd(&d_prof->sum_clk[9], tot);
            unsigned long long prev = atomicMax(&d_prof->max_func_clk, tot);
            if (tot > prev) {
                d_prof->max_func_ir_len = orig_n;
                for (int k = 0; k < 9; k++) d_prof->max_sub_clk[k] = d[k];
            }
        }
    }
    if (d_prof && lane == 0u) {
        unsigned long long wt = (unsigned long long)clock64() - warp_t0;
        unsigned long long prev = atomicMax(&d_prof->max_warp_clk, wt);
        if (wt > prev) d_prof->max_warp_jobs = warp_jobs;
    }
}

// ============================================================
// FAST POST-RA FINISHER PIPELINE (Default; opt-out via GPUCC_NO_O3_FAST=1)
// ============================================================

static constexpr uint32_t MAX_SMEM_POST_BBS   = 96u;
static constexpr uint32_t MAX_LARGE_POST_BBS  = 4096u;
static constexpr uint32_t NUM_LARGE_CFG_SLOTS = 256u;
static constexpr uint32_t CFG_MASK_WORDS      = NUM_LARGE_CFG_SLOTS / 32u;
static constexpr uint16_t POST_RET_LIVE_GP    =
    (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
               (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
static constexpr uint64_t POST_RET_LIVE_ALL   =
    (uint64_t)POST_RET_LIVE_GP | ((uint64_t)POST_RET_LIVE_GP << 16);
static constexpr uint64_t POST_ALL_LIVE       = 0x1FFFFFFFFULL;

struct PostCfgLargeSlot {
    uint32_t   bb_start[MAX_LARGE_POST_BBS + 1u];
    uint32_t   succ_pack[MAX_LARGE_POST_BBS]; // bits 0..13: s0 (0x3FFF=none), 14..27: s1, 28..29: exit_fl
    ulonglong2 ud_all[MAX_LARGE_POST_BBS];    // .x = use_all, .y = def_all (single 128b LDG!)
    uint64_t   in_all[MAX_LARGE_POST_BBS];
    uint64_t   out_all[MAX_LARGE_POST_BBS];
    uint64_t   prev_out[MAX_LARGE_POST_BBS];
    uint8_t    bb_dirty[MAX_LARGE_POST_BBS];
    uint16_t   active_bbs[MAX_LARGE_POST_BBS];
};

struct PostCfgSmem {
    uint32_t   bb_start[MAX_SMEM_POST_BBS + 1u]; // 388B
    uint32_t   succ_pack[MAX_SMEM_POST_BBS];     // 384B
    ulonglong2 ud_all[MAX_SMEM_POST_BBS];        // 1536B
    uint64_t   in_all[MAX_SMEM_POST_BBS];        // 768B
    uint64_t   out_all[MAX_SMEM_POST_BBS];       // 768B
    uint64_t   prev_out[MAX_SMEM_POST_BBS];      // 768B
    uint8_t    bb_dirty[MAX_SMEM_POST_BBS];      // 96B
    uint16_t   active_bbs[MAX_SMEM_POST_BBS];    // 192B
    // Transposed 32-lane ZERO-bank-conflict 8-slot RING BUFFER (O(1) push, 3328B!)
    uint32_t w_idx[8][32];                       // 1024B
    uint32_t w_hdr[8][32];                       // 1024B (op|r1<<8|r2<<16|flags<<24)
    uint32_t w_lv_lo[8][32];                     // 1024B
    uint8_t  w_lv_fl[8][32];                     // 256B
    uint32_t bb_cursor;                          // 4B
    uint32_t num_active;                         // 4B
}; // 8240B <= 9508B

struct PostCfgView {
    uint32_t*   bb_start;
    uint32_t*   succ_pack;
    ulonglong2* ud_all;
    uint64_t*   in_all;
    uint64_t*   out_all;
    uint64_t*   prev_out;
    uint8_t*    bb_dirty;
    uint16_t*   active_bbs;
};

__device__ __noinline__ bool post_ra_flags_dead_at_fast(
    const IrOp* ops, uint32_t n, uint32_t start_idx)
{
    uint32_t k = start_idx;
    int jmp_hops = 0;
    int live_steps = 0;
    for (int tot = 0; tot < 32 && live_steps < 18 && k < n; tot++) {
        const IrOp o = ops[k];
        uint8_t op = o.op;
        if (op == IR_NOP) { k++; continue; }
        if (op == IR_JMP) {
            uint32_t tgt = (uint32_t)o.imm;
            if (jmp_hops < 2 && tgt < n) { jmp_hops++; k = tgt; continue; }
            return false;
        }
        if (op == IR_JCC) return false;
        live_steps++;
        if (op == IR_LEAVE || op == IR_RET) return true;
        SelOpEff ef = sel_op_effects_fast(o);
        if ((ef.fl & 2u) != 0u) return false;
        if ((ef.fl & 1u) != 0u) return true;
        if (is_ctrl_flow_fast(op)) return false;
        k++;
    }
    return false;
}

// Single-op backward transfer for packed 33-bit liveness (b0..15=gp, b16..31=hi32, b32=eflags)
__device__ __forceinline__ uint64_t post_op_live_back(const IrOp& o, uint64_t live_after) {
    uint8_t op = o.op;
    if (op == IR_NOP || op == IR_JMP) return live_after;
    if (op == IR_JCC) return live_after | (1ULL << 32);
    if (op == IR_LEAVE || op == IR_RET) return POST_RET_LIVE_ALL;

    SelOpEff ef = sel_op_effects_fast(o);
    uint64_t cur = is_ctrl_flow_fast(op) ? POST_ALL_LIVE : live_after;
    uint16_t gu = ef.gu;
    uint16_t gd = ef.gd;
    uint16_t hu = 0u;
    if (gu != 0u && (c_sel_props.t[op] & SP_READS_LO32) == 0u) {
        if (op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
            op == IR_SHL_CL64 || op == IR_SHR_CL64 || op == IR_SAR_CL64 ||
            op == IR_ROL_CL64 || op == IR_ROR_CL64) {
            hu = (o.r1 < 16u) ? (uint16_t)(1u << o.r1) : 0u;
        } else {
            hu = gu;
        }
    }
    uint16_t hd = (op == IR_SETCC) ? 0u : gd;
    uint64_t kill_m = (uint64_t)gd | ((uint64_t)hd << 16) | ((uint64_t)(ef.fl & 1u) << 32);
    uint64_t use_m  = (uint64_t)gu | ((uint64_t)hu << 16) | ((uint64_t)((ef.fl >> 1) & 1u) << 32);
    return (cur & ~kill_m) | use_m;
}

// Packed SMEM structures for zero-stack Post-RA CSE (both small-with-snaps & 16-lane EBB-parallel!)
struct PostRaMemEntP {
    int32_t disp;
    uint8_t base_reg;
    uint8_t val_reg;
    uint8_t load_op;
    uint8_t width;
};

struct PostRaSibRegP {
    int32_t disp;
    uint8_t base_reg;
    uint8_t idx_reg;
    uint8_t sc;
    uint8_t pad;
};

struct PostRaSibMemEntP {
    int32_t  disp;
    uint32_t meta; // b0..4=base(0..15,16=255), b5..8=idx, b9..12=val, b13..14=sc, b15..16=wcode, b24..31=load_op
};

__device__ __forceinline__ uint32_t pack_sib_mem_meta(uint8_t br, uint8_t ir, uint8_t vr, uint8_t sc, uint8_t w, uint8_t lop) {
    uint32_t bc = (br < 16u) ? (uint32_t)br : 16u;
    uint32_t wc = (w == 8u) ? 3u : (w == 4u) ? 2u : (w == 2u) ? 1u : 0u;
    return bc | ((uint32_t)(ir & 15u) << 5) | ((uint32_t)(vr & 15u) << 9) |
           ((uint32_t)(sc & 3u) << 13) | (wc << 15) | ((uint32_t)lop << 24);
}
__device__ __forceinline__ uint8_t sib_meta_base(uint32_t m) { uint32_t b = m & 31u; return (b < 16u) ? (uint8_t)b : 255u; }
__device__ __forceinline__ uint8_t sib_meta_idx(uint32_t m)  { return (uint8_t)((m >> 5) & 15u); }
__device__ __forceinline__ uint8_t sib_meta_val(uint32_t m)  { return (uint8_t)((m >> 9) & 15u); }
__device__ __forceinline__ uint8_t sib_meta_sc(uint32_t m)   { return (uint8_t)((m >> 13) & 3u); }
__device__ __forceinline__ uint8_t sib_meta_w(uint32_t m)    { return (uint8_t)(1u << ((m >> 15) & 3u)); }
__device__ __forceinline__ uint8_t sib_meta_lop(uint32_t m)  { return (uint8_t)(m >> 24); }

struct CseLaneSmem {
    uint64_t         reg_cval[16];  // 128B
    PostRaSibRegP    reg_sib[16];   // 128B
    PostRaMemEntP    mem[8];        // 64B
    PostRaSibMemEntP sib_mem[8];    // 64B
}; // 384B

struct PostRaSnapP {
    uint64_t       copy_of_packed;
    uint64_t       cval[16];
    PostRaMemEntP  mem[8];
    PostRaCmpState cmp;
    uint32_t       tgt;
    uint16_t       copy_valid_m;
    uint16_t       cvalid_m;
    uint16_t       zext32_m;
    uint16_t       sext32_m;
    uint16_t       rbp_local_m;
    uint8_t        mem_valid_m;
    uint8_t        valid;
}; // 232B

struct PostRaWarpSmemFast {
    union {
        struct {
            uint16_t idx_map[MAX_POST_RA_COMPACT + 1u]; // 8194B
            uint16_t pad0;
            union {
                uint32_t tgt_any[MAX_POST_RA_COMPACT / 32u]; // 512B
                struct {
                    CseLaneSmem lane0_cse; // 384B
                    PostRaSnapP snaps[4];  // 928B
                } cse_small;               // 1312B
            };
        } small; // 9508B
        struct {
            CseLaneSmem workers[28]; // 10752B (28-lane parallel CSE!)
            uint16_t    ebb_lo[256]; // 512B
            uint16_t    ebb_hi[256]; // 512B
            uint32_t    ebb_count;
            uint32_t    ebb_cursor;
        } cse_par; // 11784B (47136B/block <= 48KB static SMEM!)
        uint32_t cfg_tgt_any[2048]; // 8192B (65536-bit SMEM target bitmap for ALL functions!)
        PostCfgSmem cfg; // 8240B
        struct {
            int32_t lea_lo[16];
            int32_t lea_hi[16];
            int32_t rd_lo[64];
            int32_t rd_hi[64];
        } dse; // 640B
    };
};

// Compact 32-bit header pack & effects (ld_irop defined earlier for both cmov & post)
__device__ __forceinline__ uint32_t pack_irop_hdr(const IrOp& o) {
    return (uint32_t)o.op | ((uint32_t)o.r1 << 8) | ((uint32_t)o.r2 << 16) | ((uint32_t)o.flags << 24);
}

__device__ __forceinline__ void sel_op_gp_eff_hdr(
    uint32_t hdr, const IrOp* ops, uint32_t idx, uint16_t& gu, uint16_t& gd)
{
    uint8_t op = (uint8_t)(hdr & 0xFFu);
    uint8_t r1 = (uint8_t)((hdr >> 8) & 0xFFu);
    uint8_t r2 = (uint8_t)((hdr >> 16) & 0xFFu);
    uint16_t d = c_sel_eff.t[op];
    uint16_t g1 = (r1 < 16u) ? (uint16_t)(1u << r1) : 0u;
    if (__builtin_expect((d & (SL_ALL | SL_SPEC)) != 0u, 0)) {
        SelOpEff ef = sel_op_effects_special(ld_irop(ops + idx), d, g1);
        gu = ef.gu; gd = ef.gd;
        return;
    }
    uint16_t g2 = (r2 < 16u) ? (uint16_t)(1u << r2) : 0u;
    gu = ((d & SL_GU1) ? g1 : 0u) | ((d & SL_GU2) ? g2 : 0u);
    gd = ((d & SL_GD1) ? g1 : 0u) | ((d & SL_GD2) ? g2 : 0u);
    if (__builtin_expect((d & (SL_CL | SL_SIB | SL_XGP)) != 0u, 0)) {
        if (d & SL_CL)  gu |= (uint16_t)(1u << RCX);
        if (d & SL_SIB) { uint8_t ix = (uint8_t)(ops[idx].aux & 0xFFu); if (ix < 16u) gu |= (uint16_t)(1u << ix); }
        if ((d & SL_XGP) && r1 != r2) gu |= (uint16_t)(g1 | g2);
    }
}

// Compact SMEM-cached NON-unrolled Rule 4 (`MOV_RR64 rt, rs`) handler (ZERO global loads on non-match!)
__device__ __noinline__ bool post_ra_peep_mov64_fast(
    IrOp* ops, uint32_t i, uint32_t o0_hdr,
    PostCfgSmem& cfg_sm, uint32_t lane, int w_head, int w_cnt)
{
    uint8_t rt = (uint8_t)((o0_hdr >> 8) & 0xFFu);
    uint8_t rs = (uint8_t)((o0_hdr >> 16) & 0xFFu);
    uint8_t o0_fl = (uint8_t)((o0_hdr >> 24) & 0xFFu);
    auto slot = [&](int s) -> int { return (w_head + s) & 7; };
    int s0 = slot(0);
    uint32_t i1 = cfg_sm.w_idx[s0][lane];
    uint32_t h1 = cfg_sm.w_hdr[s0][lane];
    if ((h1 & 0x30000000u) != 0u) return false;

    auto gp_dead_s = [&](int s, uint8_t r) -> bool { return ((cfg_sm.w_lv_lo[slot(s)][lane] >> r) & 1u) == 0u; };
    auto fl_dead_s = [&](int s) -> bool            { return cfg_sm.w_lv_fl[slot(s)][lane] == 0u; };

    uint8_t op1 = (uint8_t)(h1 & 0xFFu);
    uint8_t r1_1 = (uint8_t)((h1 >> 8) & 0xFFu);
    uint8_t r2_1 = (uint8_t)((h1 >> 16) & 0xFFu);
    uint8_t fl1  = (uint8_t)((h1 >> 24) & 0xFFu);
    uint16_t p1 = c_sel_props.t[op1];

    // Fast path: 2-op and 3-op rules touching o1 (ALL header checks from 1-cycle SMEM!)
    if (r1_1 == rt || r2_1 == rt || r1_1 == rs || r2_1 == rs) {
        if (w_cnt >= 2) {
            int s1 = slot(1);
            uint32_t i2 = cfg_sm.w_idx[s1][lane];
            uint32_t h2 = cfg_sm.w_hdr[s1][lane];
            if ((h2 & 0x30000000u) == 0u) {
                uint8_t op2  = (uint8_t)(h2 & 0xFFu);
                uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
                uint8_t r2_2 = (uint8_t)((h2 >> 16) & 0xFFu);
                if (op1 == IR_CMOVCC64 && r1_1 == rt && r2_1 != rt && r2_1 != rs &&
                    op2 == IR_MOV_RR64 && r1_2 == rs && r2_2 == rt && gp_dead_s(1, rt)) {
                    ops[i1].r1 = rs; ops[i].op = IR_NOP; ops[i2].op = IR_NOP; return true;
                }
                if (rs != RBP && r1_1 == rt && (p1 & (SP_INPL64 | SP_INPL32)) != 0u &&
                    r1_2 == rs && r2_2 == rt &&
                    (op2 == IR_MOV_RR64 || ((p1 & SP_INPL32) != 0u && op2 == IR_MOV_RR32)) &&
                    gp_dead_s(1, rt)) {
                    ops[i1].r1 = rs;
                    if (((p1 & (SP_COMM64 | SP_COMM32)) != 0u || op1 == IR_SUB_RR64 || op1 == IR_SUB_RR32) && r2_1 == rt) {
                        ops[i1].r2 = rs;
                    }
                    ops[i].op = IR_NOP; ops[i2].op = IR_NOP; return true;
                }
            }
        }
        if (op1 == IR_MOV_RR64 && r2_1 == rt && r1_1 != rt && r1_1 != rs &&
            r1_1 < 16u && r1_1 != RSP && r1_1 != RBP && !gp_dead_s(0, rt)) {
            ops[i].r1 = r1_1; ops[i].r2 = rs;
            ops[i1].r1 = rt;  ops[i1].r2 = rs;
            return true;
        }
        if (op1 == IR_ADD_RI64 && r1_1 == rt && rs != RSP && fl_dead_s(0)) {
            int32_t d32 = (int32_t)(int64_t)ops[i1].imm;
            if (w_cnt >= 2) {
                int s1 = slot(1);
                uint32_t i2 = cfg_sm.w_idx[s1][lane];
                uint32_t h2 = cfg_sm.w_hdr[s1][lane];
                if ((h2 & 0x30000000u) == 0u) {
                    uint8_t op2  = (uint8_t)(h2 & 0xFFu);
                    uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
                    uint8_t r2_2 = (uint8_t)((h2 >> 16) & 0xFFu);
                    if (op2 == IR_MOV_RR64 && r2_2 == rt &&
                        r1_2 < 16u && r1_2 != RSP && r1_2 != RBP &&
                        (r1_2 == rt || gp_dead_s(1, rt))) {
                        ops[i1] = {IR_LEA, r1_2, rs, (uint8_t)(fl1 & 0x30u), 0u, (uint64_t)(int64_t)d32};
                        ops[i].op = IR_NOP; ops[i2].op = IR_NOP; return true;
                    }
                    if (op2 == IR_SHL_I64 && r1_2 == rt &&
                        r2_2 >= 1u && r2_2 <= 3u && rs != RBP && fl_dead_s(1)) {
                        int64_t sd = (int64_t)d32 << r2_2;
                        if (sd >= -2147483648LL && sd <= 2147483647LL) {
                            ops[i1] = {IR_LEA_SIB, rt, 255u, (uint8_t)(fl1 & 0x30u),
                                       ((uint32_t)r2_2 << 8) | (uint32_t)rs, (uint64_t)(int64_t)(int32_t)sd};
                            ops[i].op = IR_NOP; ops[i2].op = IR_NOP; return true;
                        }
                    }
                }
            }
            ops[i1] = {IR_LEA, rt, rs, (uint8_t)(fl1 & 0x30u), 0u, (uint64_t)(int64_t)d32};
            ops[i].op = IR_NOP; return true;
        }
        if (op1 == IR_SHL_I64 && r1_1 == rt && r2_1 >= 1u && r2_1 <= 3u && rs != RSP && rs != RBP && w_cnt >= 2) {
            int s1 = slot(1);
            uint32_t i2 = cfg_sm.w_idx[s1][lane];
            uint32_t h2 = cfg_sm.w_hdr[s1][lane];
            uint8_t op2  = (uint8_t)(h2 & 0xFFu);
            uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
            if ((h2 & 0x30000000u) == 0u && r1_2 == rt &&
                (op2 == IR_ADD_RI64 || op2 == IR_ADD_RI32) && fl_dead_s(1)) {
                bool ok_sa = (op2 == IR_ADD_RI64);
                if (!ok_sa && w_cnt >= 3) {
                    uint32_t h3 = cfg_sm.w_hdr[slot(2)][lane];
                    uint8_t op3  = (uint8_t)(h3 & 0xFFu);
                    uint8_t r1_3 = (uint8_t)((h3 >> 8) & 0xFFu);
                    uint8_t r2_3 = (uint8_t)((h3 >> 16) & 0xFFu);
                    if (op3 == IR_MOVSXD_RR && r2_3 == rt && (r1_3 == rt || gp_dead_s(2, rt))) ok_sa = true;
                }
                if (ok_sa) {
                    int32_t d2 = (int32_t)(int64_t)ops[i2].imm;
                    ops[i2] = {IR_LEA_SIB, rt, 255u, (uint8_t)(fl1 & 0x30u),
                               ((uint32_t)r2_1 << 8) | (uint32_t)rs, (uint64_t)(int64_t)d2};
                    ops[i].op = IR_NOP; ops[i1].op = IR_NOP; return true;
                }
            }
        }
        if (op1 == IR_ADD_RR64 && r1_1 == rt && r2_1 != rt &&
            rs != RSP && r2_1 < 16u && r2_1 != RSP && fl_dead_s(0) && w_cnt >= 2) {
            int s1 = slot(1);
            uint32_t i2 = cfg_sm.w_idx[s1][lane];
            uint32_t h2 = cfg_sm.w_hdr[s1][lane];
            uint8_t op2  = (uint8_t)(h2 & 0xFFu);
            uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
            uint8_t r2_2 = (uint8_t)((h2 >> 16) & 0xFFu);
            if ((h2 & 0x30000000u) == 0u && op2 == IR_MOV_RR64 && r2_2 == rt &&
                r1_2 < 16u && r1_2 != RSP && r1_2 != RBP && (r1_2 == rt || gp_dead_s(1, rt))) {
                ops[i1] = {IR_LEA_SIB, r1_2, rs, (uint8_t)(fl1 & 0x30u), (uint32_t)r2_1, 0ULL};
                ops[i].op = IR_NOP; ops[i2].op = IR_NOP; return true;
            }
        }
        if (r1_1 == rt && (p1 & (SP_INPL64 | SP_INPL32)) != 0u && w_cnt >= 2) {
            int s1 = slot(1);
            uint32_t i2 = cfg_sm.w_idx[s1][lane];
            uint32_t h2 = cfg_sm.w_hdr[s1][lane];
            uint8_t op2  = (uint8_t)(h2 & 0xFFu);
            uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
            uint8_t r2_2 = (uint8_t)((h2 >> 16) & 0xFFu);
            if ((h2 & 0x30000000u) == 0u &&
                (op2 == IR_MOV_RR64 || ((p1 & SP_INPL32) != 0u && op2 == IR_MOV_RR32)) &&
                r2_2 == rt && r1_2 != rt && r1_2 != rs &&
                r1_2 < 16u && r1_2 != RSP && r1_2 != RBP && gp_dead_s(1, rt)) {
                uint16_t gu1 = 0u, gd1 = 0u;
                sel_op_gp_eff_hdr(h1, ops, i1, gu1, gd1);
                if ((gu1 & (uint16_t)(1u << r1_2)) == 0u) {
                    ops[i].r1 = r1_2; ops[i1].r1 = r1_2;
                    if (((p1 & (SP_COMM64 | SP_COMM32)) != 0u || op1 == IR_SUB_RR64 || op1 == IR_SUB_RR32) && r2_1 == rt) {
                        ops[i1].r2 = r1_2;
                    }
                    ops[i2].op = IR_NOP; return true;
                }
            }
        }
        if (rs != RBP && rs != RSP &&
            (((op1 == IR_CMP_RI64 || op1 == IR_CMP_RI32) && r1_1 == rs) ||
             ((op1 == IR_CMP_RR64 || op1 == IR_CMP_RR32) && (r1_1 == rs || r2_1 == rs))) &&
            gp_dead_s(0, rs)) {
            if (r1_1 == rs) ops[i1].r1 = rt;
            if ((op1 == IR_CMP_RR64 || op1 == IR_CMP_RR32) && r2_1 == rs) ops[i1].r2 = rt;
            return true;
        }
        if (op1 == IR_LEA && r2_1 == rt && r1_1 != rt && r1_1 != rs && w_cnt >= 2) {
            int s1 = slot(1);
            uint32_t i2 = cfg_sm.w_idx[s1][lane];
            uint32_t h2 = cfg_sm.w_hdr[s1][lane];
            if ((uint8_t)(h2 & 0xFFu) == IR_LEA &&
                (uint8_t)((h2 >> 8) & 0xFFu) == rt && (uint8_t)((h2 >> 16) & 0xFFu) == rt) {
                ops[i1].r2 = rs; ops[i2].r2 = rs; ops[i].op = IR_NOP; return true;
            }
        }
    }

    // 4c-4f: SMEM-cached NON-UNROLLED 5-step shuttle loop (ZERO global loads unless match or LEA_SIB!)
    uint16_t rt_bit = (uint16_t)(1u << rt);
    uint16_t rs_bit = (uint16_t)(1u << rs);
    int lim = (w_cnt < 5) ? w_cnt : 5;
    #pragma unroll 1
    for (int step = 0; step < lim; step++) {
        int ss = slot(step);
        uint32_t hk = cfg_sm.w_hdr[ss][lane];
        if ((hk & 0x30000000u) != 0u) break;
        uint8_t kop  = (uint8_t)(hk & 0xFFu);
        uint8_t kr1  = (uint8_t)((hk >> 8) & 0xFFu);
        uint8_t kr2  = (uint8_t)((hk >> 16) & 0xFFu);
        uint16_t pk  = c_sel_props.t[kop];

        if (kop == IR_MOV_RR64 && kr1 == rs && kr2 == rt) {
            ops[cfg_sm.w_idx[ss][lane]].op = IR_NOP;
            if (gp_dead_s(step, rt)) ops[i].op = IR_NOP;
            return true;
        }
        if (((pk & SP_GP_LOAD) != 0u || kop == IR_LEA ||
             kop == IR_MOV_RR64 || kop == IR_MOV_RR32 || kop == IR_MOVSXD_RR ||
             kop == IR_MOVZX_RR8 || kop == IR_MOVSX_RR8 ||
             kop == IR_MOVZX_RR16 || kop == IR_MOVSX_RR16 ||
             kop == IR_IMUL_RRI64 || kop == IR_IMUL_RRI32) && kr2 == rt) {
            if (kr1 == rt || gp_dead_s(step, rt)) { ops[cfg_sm.w_idx[ss][lane]].r2 = rs; ops[i].op = IR_NOP; return true; }
            break;
        }
        if ((kop == IR_MOVSD_XM || kop == IR_MOVSS_XM) && kr2 == rt) {
            if (gp_dead_s(step, rt)) { ops[cfg_sm.w_idx[ss][lane]].r2 = rs; ops[i].op = IR_NOP; return true; }
            break;
        }
        if (kop == IR_LEA_SIB) {
            uint32_t k = cfg_sm.w_idx[ss][lane];
            uint32_t kaux = ops[k].aux;
            uint8_t idx_r = (uint8_t)(kaux & 0xFFu);
            bool b_hit = (kr2 == rt), i_hit = (idx_r == rt);
            if ((b_hit || i_hit) && (!i_hit || rs != RSP)) {
                if (kr1 == rt || gp_dead_s(step, rt)) {
                    if (b_hit) ops[k].r2 = rs;
                    if (i_hit) ops[k].aux = (kaux & ~0xFFu) | (uint32_t)rs;
                    ops[i].op = IR_NOP; return true;
                }
                break;
            }
        }
        if ((kop == IR_CMOVCC64 || kop == IR_CMOVCC32 ||
             (pk & (SP_COMM64 | SP_COMM32)) != 0u || kop == IR_SUB_RR64 || kop == IR_SUB_RR32) &&
            kr2 == rt && kr1 != rt) {
            if (gp_dead_s(step, rt)) { ops[cfg_sm.w_idx[ss][lane]].r2 = rs; ops[i].op = IR_NOP; return true; }
            break;
        }
        if ((kop == IR_CMP_RI64 || kop == IR_CMP_RI32 || kop == IR_MOVSD_MX || kop == IR_MOVSS_MX) && kr1 == rt) {
            if (gp_dead_s(step, rt)) { ops[cfg_sm.w_idx[ss][lane]].r1 = rs; ops[i].op = IR_NOP; return true; }
            break;
        }
        if ((kop == IR_CMP_RR64 || kop == IR_CMP_RR32 || kop == IR_TEST_RR64 || kop == IR_TEST_RR32 ||
             (pk & SP_GP_STORE) != 0u) && (kr1 == rt || kr2 == rt)) {
            if (gp_dead_s(step, rt)) {
                uint32_t k = cfg_sm.w_idx[ss][lane];
                if (kr1 == rt) ops[k].r1 = rs;
                if (kr2 == rt) ops[k].r2 = rs;
                ops[i].op = IR_NOP; return true;
            }
            break;
        }
        if ((pk & SP_CTRL_FLOW) != 0u) break;
        uint16_t kgu = 0u, kgd = 0u;
        sel_op_gp_eff_hdr(hk, ops, cfg_sm.w_idx[ss][lane], kgu, kgd);
        if (((kgu | kgd) & rt_bit) != 0u || (kgd & rs_bit) != 0u) break;
    }

    // 4g: Post-inc/dec load & store collapse (checked from SMEM headers!)
    if (rs != RBP && r1_1 == rs &&
        (op1 == IR_ADD_RI64 || op1 == IR_SUB_RI64 || (op1 == IR_LEA && r2_1 == rs)) && w_cnt >= 2) {
        int s1 = slot(1);
        uint32_t h2 = cfg_sm.w_hdr[s1][lane];
        if ((h2 & 0x30000000u) == 0u) {
            uint8_t op2  = (uint8_t)(h2 & 0xFFu);
            uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
            uint8_t r2_2 = (uint8_t)((h2 >> 16) & 0xFFu);
            uint16_t p2 = c_sel_props.t[op2];
            bool is_gp_ld = (p2 & SP_GP_LOAD) != 0u, is_fp_ld = (p2 & SP_XMM_LOAD) != 0u;
            if (((is_gp_ld && r2_2 == rt && r1_2 != rs && (r1_2 == rt || gp_dead_s(1, rt))) ||
                 (is_fp_ld && r2_2 == rt && gp_dead_s(1, rt)))) {
                uint32_t i2 = cfg_sm.w_idx[s1][lane];
                IrOp o1 = ld_irop(ops + i1), o2 = ld_irop(ops + i2);
                IrOp new_ld = o2; new_ld.r2 = rs; new_ld.flags = (uint8_t)((o2.flags & 0x30u) | (o0_fl & 1u));
                IrOp new_inc = o1; new_inc.flags &= 0x30u;
                ops[i] = new_ld; ops[i1] = new_inc; ops[i2].op = IR_NOP; return true;
            }
            bool is_gp_st = (p2 & SP_GP_STORE) != 0u, is_fp_st = (p2 & SP_XMM_STORE) != 0u;
            if (((is_gp_st && r1_2 == rt && r2_2 != rs && r2_2 != rt) ||
                 (is_fp_st && r1_2 == rt)) && gp_dead_s(1, rt)) {
                uint32_t i2 = cfg_sm.w_idx[s1][lane];
                IrOp o1 = ld_irop(ops + i1), o2 = ld_irop(ops + i2);
                IrOp new_st = o2; new_st.r1 = rs; new_st.flags = (uint8_t)((o2.flags & 0x30u) | (o0_fl & 1u));
                IrOp new_inc = o1; new_inc.flags &= 0x30u;
                ops[i] = new_st; ops[i1] = new_inc; ops[i2].op = IR_NOP; return true;
            }
        }
    }
    return false;
}

// Compact SMEM-cached NON-unrolled Rule 5 (`MOV_RR32 rt, rs`) handler
__device__ __noinline__ bool post_ra_peep_mov32_fast(
    IrOp* ops, uint32_t i, uint32_t o0_hdr,
    PostCfgSmem& cfg_sm, uint32_t lane, int w_head, int w_cnt)
{
    uint8_t rt = (uint8_t)((o0_hdr >> 8) & 0xFFu);
    uint8_t rs = (uint8_t)((o0_hdr >> 16) & 0xFFu);
    auto slot = [&](int s) -> int { return (w_head + s) & 7; };
    int s0 = slot(0);
    uint32_t i1 = cfg_sm.w_idx[s0][lane];
    uint32_t h1 = cfg_sm.w_hdr[s0][lane];
    if ((h1 & 0x30000000u) != 0u) return false;

    auto gp_dead_s = [&](int s, uint8_t r) -> bool { return ((cfg_sm.w_lv_lo[slot(s)][lane] >> r) & 1u) == 0u; };
    auto fl_dead_s = [&](int s) -> bool            { return cfg_sm.w_lv_fl[slot(s)][lane] == 0u; };

    uint8_t op1  = (uint8_t)(h1 & 0xFFu);
    uint8_t r1_1 = (uint8_t)((h1 >> 8) & 0xFFu);
    uint8_t r2_1 = (uint8_t)((h1 >> 16) & 0xFFu);
    uint16_t p1 = c_sel_props.t[op1];

    if (r1_1 == rt || r2_1 == rt) {
        if (w_cnt >= 2) {
            int s1 = slot(1);
            uint32_t i2 = cfg_sm.w_idx[s1][lane];
            uint32_t h2 = cfg_sm.w_hdr[s1][lane];
            uint8_t op2  = (uint8_t)(h2 & 0xFFu);
            uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
            uint8_t r2_2 = (uint8_t)((h2 >> 16) & 0xFFu);
            if ((h2 & 0x30000000u) == 0u && r2_2 == rt &&
                (op2 == IR_MOV_RR32 || op2 == IR_MOV_RR64) && gp_dead_s(1, rt)) {
                if (rs != RBP && r1_1 == rt && (p1 & SP_INPL32) != 0u && r1_2 == rs) {
                    ops[i1].r1 = rs;
                    if (((p1 & SP_COMM32) != 0u || op1 == IR_SUB_RR32) && r2_1 == rt) ops[i1].r2 = rs;
                    ops[i].op = IR_NOP; ops[i2].op = IR_NOP; return true;
                }
                if (rs != RBP && r1_1 == rt && op2 == IR_MOV_RR32 && r1_2 == rs &&
                    (op1 == IR_ADD_RI64 || op1 == IR_SUB_RI64 || op1 == IR_AND_RI64 ||
                     op1 == IR_OR_RI64  || op1 == IR_XOR_RI64) && fl_dead_s(0)) {
                    uint8_t op32 = (op1 == IR_ADD_RI64) ? IR_ADD_RI32 :
                                   (op1 == IR_SUB_RI64) ? IR_SUB_RI32 :
                                   (op1 == IR_AND_RI64) ? IR_AND_RI32 :
                                   (op1 == IR_OR_RI64)  ? IR_OR_RI32  : IR_XOR_RI32;
                    ops[i1].op = op32; ops[i1].r1 = rs; ops[i].op = IR_NOP; ops[i2].op = IR_NOP; return true;
                }
                if (r1_1 == rt && (p1 & SP_INPL32) != 0u &&
                    r1_2 != rt && r1_2 != rs && r1_2 < 16u && r1_2 != RSP && r1_2 != RBP) {
                    uint16_t gu1 = 0u, gd1 = 0u;
                    sel_op_gp_eff_hdr(h1, ops, i1, gu1, gd1);
                    if ((gu1 & (uint16_t)(1u << r1_2)) == 0u) {
                        ops[i].r1 = r1_2; ops[i1].r1 = r1_2;
                        if (((p1 & SP_COMM32) != 0u || op1 == IR_SUB_RR32) && r2_1 == rt) ops[i1].r2 = r1_2;
                        ops[i2].op = IR_NOP; return true;
                    }
                }
            }
        }
        if (op1 == IR_MOV_RR64 && r2_1 == rt &&
            r1_1 < 16u && r1_1 != RSP && r1_1 != RBP && (r1_1 == rt || gp_dead_s(0, rt))) {
            ops[i1].op = IR_MOV_RR32; ops[i1].r2 = rs; ops[i].op = IR_NOP; return true;
        }
    }

    uint16_t rt_bit = (uint16_t)(1u << rt);
    uint16_t rs_bit = (uint16_t)(1u << rs);
    int lim = (w_cnt < 5) ? w_cnt : 5;
    #pragma unroll 1
    for (int step = 0; step < lim; step++) {
        int ss = slot(step);
        uint32_t hk = cfg_sm.w_hdr[ss][lane];
        if ((hk & 0x30000000u) != 0u) break;
        uint8_t kop = (uint8_t)(hk & 0xFFu);
        uint8_t kr1 = (uint8_t)((hk >> 8) & 0xFFu);
        uint8_t kr2 = (uint8_t)((hk >> 16) & 0xFFu);
        uint16_t pk = c_sel_props.t[kop];

        if ((kop == IR_CMOVCC32 || (pk & SP_COMM32) != 0u || kop == IR_SUB_RR32 ||
             kop == IR_MOV_MR32 || kop == IR_MOV_MR16 || kop == IR_MOV_MR8) &&
            kr2 == rt && kr1 != rt) {
            if (gp_dead_s(step, rt)) { ops[cfg_sm.w_idx[ss][lane]].r2 = rs; ops[i].op = IR_NOP; return true; }
            break;
        }
        if (kop == IR_CMP_RI32 && kr1 == rt) {
            if (gp_dead_s(step, rt)) { ops[cfg_sm.w_idx[ss][lane]].r1 = rs; ops[i].op = IR_NOP; return true; }
            break;
        }
        if ((kop == IR_CMP_RR32 || kop == IR_TEST_RR32) && (kr1 == rt || kr2 == rt)) {
            if (gp_dead_s(step, rt)) {
                uint32_t k = cfg_sm.w_idx[ss][lane];
                if (kr1 == rt) ops[k].r1 = rs;
                if (kr2 == rt) ops[k].r2 = rs;
                ops[i].op = IR_NOP; return true;
            }
            break;
        }
        if ((kop == IR_MOV_RR32 || kop == IR_MOVSXD_RR ||
             kop == IR_MOVZX_RR8 || kop == IR_MOVSX_RR8 ||
             kop == IR_MOVZX_RR16 || kop == IR_MOVSX_RR16 || kop == IR_IMUL_RRI32) && kr2 == rt) {
            if (kr1 == rt || gp_dead_s(step, rt)) { ops[cfg_sm.w_idx[ss][lane]].r2 = rs; ops[i].op = IR_NOP; return true; }
            break;
        }
        if ((pk & SP_CTRL_FLOW) != 0u) break;
        uint16_t kgu = 0u, kgd = 0u;
        sel_op_gp_eff_hdr(hk, ops, cfg_sm.w_idx[ss][lane], kgu, kgd);
        if (((kgu | kgd) & rt_bit) != 0u || (kgd & rs_bit) != 0u) break;
    }
    return false;
}

// Compact SMEM-cached NON-unrolled Rule 5e (`LEA rt, [rs + disp]`) handler
__device__ __noinline__ bool post_ra_peep_lea_fast(
    IrOp* ops, uint32_t i, uint32_t o0_hdr, int32_t d0_32,
    PostCfgSmem& cfg_sm, uint32_t lane, int w_head, int w_cnt)
{
    uint8_t rt = (uint8_t)((o0_hdr >> 8) & 0xFFu);
    uint8_t rs = (uint8_t)((o0_hdr >> 16) & 0xFFu);
    auto slot = [&](int s) -> int { return (w_head + s) & 7; };
    uint16_t rt_bit = (uint16_t)(1u << rt), rs_bit = (uint16_t)(1u << rs);
    int64_t d0 = (int64_t)d0_32;
    auto gp_dead_s = [&](int s, uint8_t r) -> bool { return ((cfg_sm.w_lv_lo[slot(s)][lane] >> r) & 1u) == 0u; };
    int lim = (w_cnt < 4) ? w_cnt : 4;
    #pragma unroll 1
    for (int step = 0; step < lim; step++) {
        int ss = slot(step);
        uint32_t hk = cfg_sm.w_hdr[ss][lane];
        if ((hk & 0x30000000u) != 0u) break;
        uint8_t kop = (uint8_t)(hk & 0xFFu);
        uint8_t kr1 = (uint8_t)((hk >> 8) & 0xFFu);
        uint8_t kr2 = (uint8_t)((hk >> 16) & 0xFFu);
        if (kop == IR_LEA_SIB && kr2 == rt) {
            uint32_t k = cfg_sm.w_idx[ss][lane];
            IrOp ok = ld_irop(ops + k);
            if ((uint8_t)(ok.aux & 0xFFu) != rt) {
                int64_t nd = d0 + (int64_t)(int32_t)ok.imm;
                if (nd >= -2147483648LL && nd <= 2147483647LL && (kr1 == rt || gp_dead_s(step, rt))) {
                    ops[k].r2 = rs; ops[k].imm = (uint64_t)(int64_t)(int32_t)nd;
                    ops[i].op = IR_NOP; return true;
                }
                break;
            }
        }
        if (rs != RBP) {
            uint8_t kw = 0u; bool kxmm = false;
            if (is_any_store_fast(kop, kw, kxmm) && kr1 == rt && (kxmm || kr2 != rt)) {
                uint32_t k = cfg_sm.w_idx[ss][lane];
                int64_t nd = d0 + (int64_t)(int32_t)ops[k].imm;
                if (nd >= -2147483648LL && nd <= 2147483647LL && gp_dead_s(step, rt)) {
                    ops[k].r1 = rs; ops[k].imm = (uint64_t)(int64_t)(int32_t)nd;
                    ops[i].op = IR_NOP; return true;
                }
                break;
            }
            if (is_any_load_fast(kop, kw, kxmm) && kr2 == rt) {
                uint32_t k = cfg_sm.w_idx[ss][lane];
                int64_t nd = d0 + (int64_t)(int32_t)ops[k].imm;
                if (nd >= -2147483648LL && nd <= 2147483647LL && ((!kxmm && kr1 == rt) || gp_dead_s(step, rt))) {
                    ops[k].r2 = rs; ops[k].imm = (uint64_t)(int64_t)(int32_t)nd;
                    ops[i].op = IR_NOP; return true;
                }
                break;
            }
        }
        if (is_ctrl_flow_fast(kop)) break;
        uint16_t kgu = 0u, kgd = 0u;
        sel_op_gp_eff_hdr(hk, ops, cfg_sm.w_idx[ss][lane], kgu, kgd);
        if (((kgu | kgd) & rt_bit) != 0u || (kgd & rs_bit) != 0u) break;
    }
    return false;
}

// Compact SMEM-cached single-op backward step inside flattened 32-lane BB-parallel loop!
__device__ __forceinline__ bool post_ra_peep_step_fast(
    IrOp* ops, uint32_t i, const IrOp& o0, uint32_t o0_hdr, uint64_t live_after_i,
    PostCfgSmem& cfg_sm, uint32_t lane, int w_head, int w_cnt, bool& out_called_m64)
{
    uint8_t op = o0.op;
    if ((o0.flags & 0x30u) != 0u) return false;
    uint16_t p0 = c_sel_props.t[op];
    if (!(op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSD_RR || op == IR_MOVSS_RR ||
          op == IR_MOVSXD_RR || op == IR_MOVSXD_RM ||
          op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
          op == IR_LEA || op == IR_LEA_SIB || op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32 ||
          (p0 & (SP_COMM64 | SP_COMM32 | SP_ZEXT32 | SP_GP_LOAD)) != 0u)) {
        return false;
    }

    auto slot = [&](int s) -> int { return (w_head + s) & 7; };
    auto gp_dead = [](uint64_t lv, uint8_t r) -> bool { return ((lv >> r) & 1ULL) == 0ULL; };
    auto hi_dead = [](uint64_t lv, uint8_t r) -> bool { return ((lv >> (16u + r)) & 1ULL) == 0ULL; };
    auto fl_dead = [](uint64_t lv) -> bool            { return ((lv >> 32) & 1ULL) == 0ULL; };
    auto gp_dead_s = [&](int s, uint8_t r) -> bool    { return ((cfg_sm.w_lv_lo[slot(s)][lane] >> r) & 1u) == 0u; };
    auto fl_dead_s = [&](int s) -> bool               { return cfg_sm.w_lv_fl[slot(s)][lane] == 0u; };

    if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == o0.r2) {
        ops[i].op = IR_NOP; return true;
    }
    if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
         op == IR_MOV_RI64 || op == IR_MOV_RI32 || op == IR_LEA || op == IR_LEA_SIB) &&
        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
        !(op == IR_LEA && o0.r2 == 255u) &&
        !((op == IR_MOV_RI64 || op == IR_MOV_RI32) && o0.imm == 0ULL && !fl_dead(live_after_i)) &&
        gp_dead(live_after_i, o0.r1)) {
        ops[i].op = IR_NOP; return true;
    }
    if ((op == IR_MOVSXD_RR || op == IR_MOV_RR32) &&
        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
        hi_dead(live_after_i, o0.r1) && (o0.r1 == o0.r2 || op == IR_MOVSXD_RR)) {
        ops[i].op = (o0.r1 == o0.r2) ? IR_NOP : IR_MOV_RR32;
        return true;
    }
    if (w_cnt < 1) return false;

    int s0 = slot(0);
    uint32_t i1 = cfg_sm.w_idx[s0][lane];
    uint32_t h1 = cfg_sm.w_hdr[s0][lane];
    uint8_t op1  = (uint8_t)(h1 & 0xFFu);
    uint8_t r1_1 = (uint8_t)((h1 >> 8) & 0xFFu);
    uint8_t r2_1 = (uint8_t)((h1 >> 16) & 0xFFu);
    if ((h1 & 0x30000000u) != 0u || (c_sel_props.t[op1] & SP_CTRL_FLOW) != 0u) return false;

    if (op == IR_MOV_RR64) {
        if (o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u && o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP) {
            out_called_m64 = true;
            return post_ra_peep_mov64_fast(ops, i, o0_hdr, cfg_sm, lane, w_head, w_cnt);
        }
        return false;
    }

    if (op == IR_MOV_RR32) {
        if (op1 == IR_MOV_RR32 && r1_1 == o0.r1 && r2_1 == o0.r1) {
            ops[i1].op = IR_NOP; return true;
        }
        if (o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u && o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP) {
            return post_ra_peep_mov32_fast(ops, i, o0_hdr, cfg_sm, lane, w_head, w_cnt);
        }
        return false;
    }
    if (op == IR_LEA && o0.r1 < 16u && o0.r2 < 16u &&
        o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r1 != o0.r2) {
        if (post_ra_peep_lea_fast(ops, i, o0_hdr, (int32_t)o0.imm, cfg_sm, lane, w_head, w_cnt)) return true;
    }

    if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) &&
        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP && r2_1 == o0.r1 &&
        r1_1 < 16u && r1_1 != RSP && r1_1 != RBP) {
        bool match8  = (op == IR_MOVSX_RM8  || op == IR_MOVZX_RM8)  && op1 == IR_MOVZX_RR8;
        bool match16 = (op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) && op1 == IR_MOVZX_RR16;
        if ((match8 || match16) && (r1_1 == o0.r1 || gp_dead_s(0, o0.r1))) {
            ops[i].op = match8 ? IR_MOVZX_RM8 : IR_MOVZX_RM16;
            ops[i].r1 = r1_1; ops[i1].op = IR_NOP; return true;
        }
    }
    if ((op == IR_MOVSXD_RR || op == IR_MOVSXD_RM) && op1 == IR_MOVSXD_RR && r1_1 == o0.r1 && r2_1 == o0.r1) {
        ops[i1].op = IR_NOP; return true;
    }
    if (is_zext32_fast(o0) && o0.r1 < 16u) {
        if (op1 == IR_MOV_RR32 && r1_1 == o0.r1 && r2_1 == o0.r1) {
            ops[i1].op = IR_NOP; return true;
        }
        if (is_nonneg_zext32_producer(o0) && op1 == IR_MOVSXD_RR && r2_1 == o0.r1) {
            ops[i1].op = (r1_1 == o0.r1) ? IR_NOP : IR_MOV_RR64; return true;
        }
    }
    if (op == IR_LEA_SIB && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
        r1_1 == o0.r1 && (op1 == IR_ADD_RI64 || op1 == IR_ADD_RI32) && fl_dead_s(0)) {
        int64_t nd = (int64_t)(int32_t)o0.imm + (int64_t)(int32_t)ops[i1].imm;
        if (nd >= -2147483648LL && nd <= 2147483647LL) {
            bool ok_f = (op1 == IR_ADD_RI64);
            if (!ok_f && w_cnt >= 2) {
                uint32_t h2 = cfg_sm.w_hdr[slot(1)][lane];
                uint8_t op2  = (uint8_t)(h2 & 0xFFu);
                uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
                uint8_t r2_2 = (uint8_t)((h2 >> 16) & 0xFFu);
                if (op2 == IR_MOVSXD_RR && r2_2 == o0.r1 && (r1_2 == o0.r1 || gp_dead_s(1, o0.r1))) ok_f = true;
            }
            if (ok_f) { ops[i].imm = (uint64_t)(int64_t)(int32_t)nd; ops[i1].op = IR_NOP; return true; }
        }
    }
    if (op == IR_XOR_RR32 && o0.r1 == o0.r2 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
        (op1 == IR_MOV_RR32 || op1 == IR_MOV_RR64) && r2_1 == o0.r1 &&
        r1_1 != o0.r1 && r1_1 < 16u && r1_1 != RSP && r1_1 != RBP && gp_dead_s(0, o0.r1)) {
        ops[i].r1 = r1_1; ops[i].r2 = r1_1; ops[i1].op = IR_NOP; return true;
    }
    bool is_df64 = (p0 & SP_GP_LOAD) != 0u || op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
                   op == IR_LEA || op == IR_LEA_SIB || op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32;
    bool is_df32 = op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16 ||
                   op == IR_MOV_RI32 || op == IR_IMUL_RRI32;
    if (is_df64 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
        r2_1 == o0.r1 && (op1 == IR_MOV_RR64 || (is_df32 && op1 == IR_MOV_RR32)) &&
        r1_1 != o0.r1 && r1_1 < 16u && r1_1 != RSP && r1_1 != RBP && gp_dead_s(0, o0.r1)) {
        ops[i].r1 = r1_1; ops[i1].op = IR_NOP; return true;
    }
    if ((op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32) && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
        r1_1 == o0.r1 && w_cnt >= 2 &&
        ((op == IR_IMUL_RRI64 && (op1 == IR_ADD_RI64 || op1 == IR_SUB_RI64)) ||
         (op == IR_IMUL_RRI32 && (op1 == IR_ADD_RI32 || op1 == IR_SUB_RI32)))) {
        int s1 = slot(1);
        uint32_t h2 = cfg_sm.w_hdr[s1][lane];
        uint8_t op2  = (uint8_t)(h2 & 0xFFu);
        uint8_t r1_2 = (uint8_t)((h2 >> 8) & 0xFFu);
        uint8_t r2_2 = (uint8_t)((h2 >> 16) & 0xFFu);
        if ((h2 & 0x30000000u) == 0u && r2_2 == o0.r1 &&
            (op2 == IR_MOV_RR64 || (op == IR_IMUL_RRI32 && op2 == IR_MOV_RR32)) &&
            r1_2 != o0.r1 && r1_2 < 16u && r1_2 != RSP && r1_2 != RBP && gp_dead_s(1, o0.r1)) {
            ops[i].r1 = r1_2; ops[i1].r1 = r1_2; ops[cfg_sm.w_idx[s1][lane]].op = IR_NOP; return true;
        }
    }
    if ((p0 & (SP_COMM64 | SP_COMM32)) != 0u &&
        o0.r1 < 16u && o0.r2 < 16u && o0.r1 != o0.r2 &&
        o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP &&
        (op1 == IR_MOV_RR64 || ((p0 & SP_COMM32) != 0u && op1 == IR_MOV_RR32)) &&
        r1_1 == o0.r2 && r2_1 == o0.r1 && gp_dead_s(0, o0.r1)) {
        ops[i].r1 = o0.r2; ops[i].r2 = o0.r1; ops[i1].op = IR_NOP; return true;
    }
    return false;
}

// Zero-stack value-returning ring-buffer rebuild after mutation (packs w_head/w_cnt into upper bits!)
__device__ __noinline__ uint64_t post_ra_ring_rebuild(
    const IrOp* ops, uint32_t i, PostCfgSmem& cfg_sm, uint32_t lane,
    int w_head, int w_cnt, uint64_t live_after_i)
{
    uint64_t cur_l = live_after_i;
    if (w_cnt > 0) {
        int last_s = (w_head + w_cnt - 1) & 7;
        cur_l = (uint64_t)cfg_sm.w_lv_lo[last_s][lane] | ((uint64_t)cfg_sm.w_lv_fl[last_s][lane] << 32);
        int dst_off = w_cnt - 1;
        #pragma unroll 1
        for (int s = w_cnt - 1; s >= 0; s--) {
            int src_slot = (w_head + s) & 7;
            uint32_t idx_s = cfg_sm.w_idx[src_slot][lane];
            IrOp os = ld_irop(ops + idx_s);
            if (os.op != IR_NOP) {
                int dst_slot = (w_head + dst_off) & 7;
                cfg_sm.w_idx[dst_slot][lane]   = idx_s;
                cfg_sm.w_hdr[dst_slot][lane]   = pack_irop_hdr(os);
                cfg_sm.w_lv_lo[dst_slot][lane] = (uint32_t)cur_l;
                cfg_sm.w_lv_fl[dst_slot][lane] = (uint8_t)(cur_l >> 32);
                dst_off--;
                cur_l = post_op_live_back(os, cur_l);
            }
        }
        int dropped = dst_off + 1;
        w_head = (w_head + dropped) & 7;
        w_cnt -= dropped;
    }
    IrOp oi_new = ld_irop(ops + i);
    if (oi_new.op != IR_NOP) {
        uint64_t lb = post_op_live_back(oi_new, cur_l);
        w_head = (w_head - 1) & 7;
        cfg_sm.w_idx[w_head][lane]   = i;
        cfg_sm.w_hdr[w_head][lane]   = pack_irop_hdr(oi_new);
        cfg_sm.w_lv_lo[w_head][lane] = (uint32_t)cur_l;
        cfg_sm.w_lv_fl[w_head][lane] = (uint8_t)(cur_l >> 32);
        if (w_cnt < 8) w_cnt++;
        live_after_i = lb;
    } else {
        live_after_i = cur_l;
    }
    return (live_after_i & 0x1FFFFFFFFULL) | ((uint64_t)(w_head & 7) << 40) | ((uint64_t)(w_cnt & 15) << 48);
}

__device__ __forceinline__ int16_t post_find_bb_bsearch(const uint32_t* bb_start, uint32_t num_bbs, uint32_t tgt) {
    uint32_t lo = 0u, hi = num_bbs;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (bb_start[mid] <= tgt) lo = mid;
        else hi = mid;
    }
    return (int16_t)lo;
}

__device__ __noinline__ bool post_ra_peephole_warp_fast(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmemFast& sm,
    PostCfgLargeSlot* d_cfg_pool, uint32_t* d_cfg_masks,
    int& io_pool_slot, uint32_t& io_num_bbs, bool keep_slot, int max_passes_override = 0, PostProfRec* d_prof = nullptr)
{
    unsigned long long t_c0 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
    const bool reuse_existing = (io_pool_slot >= 0 && io_num_bbs > 0u);
    uint32_t exc_mask = (1u << lane) - 1u;
    uint32_t num_bbs = io_num_bbs;
    int pool_slot = io_pool_slot;
    PostCfgView v{};

    if (reuse_existing) {
        PostCfgLargeSlot& ls = d_cfg_pool[pool_slot];
        v.bb_start = ls.bb_start;
        v.succ_pack = ls.succ_pack;
        v.ud_all = ls.ud_all;
        v.in_all = ls.in_all;   v.out_all = ls.out_all;
        v.prev_out = ls.prev_out;
        v.bb_dirty = ls.bb_dirty;
        v.active_bbs = ls.active_bbs;
    } else {
        auto is_bb_term = [&](uint32_t idx) -> bool {
            const IrOp o = ops[idx];
            return o.op == IR_JMP || o.op == IR_JCC || o.op == IR_RET || o.op == IR_UD2 ||
                   (o.op == IR_CALL_R64 && o.r2 == 1u);
        };
        num_bbs = 0u;
        for (uint32_t base = 3u; base < n; base += 32u) {
            uint32_t i = base + lane;
            bool ldr = false;
            if (i < n) {
                ldr = (i == 3u) || ((ops[i].flags & 1u) != 0u) || is_bb_term(i - 1u);
            }
            uint32_t m = __ballot_sync(0xFFFFFFFFu, ldr);
            num_bbs += (uint32_t)__popc(m);
        }
        if (d_prof && lane == 0u) atomicMax(&d_prof->max_bbs, num_bbs);
        if (num_bbs == 0u || num_bbs > MAX_LARGE_POST_BBS) {
            if (d_prof && lane == 0u) atomicAdd(&d_prof->n_peep_fb, 1u);
            return false;
        }

        if (num_bbs <= MAX_SMEM_POST_BBS) {
            v.bb_start = sm.cfg.bb_start;
            v.succ_pack = sm.cfg.succ_pack;
            v.ud_all = sm.cfg.ud_all;
            v.in_all = sm.cfg.in_all;   v.out_all = sm.cfg.out_all;
            v.prev_out = sm.cfg.prev_out;
            v.bb_dirty = sm.cfg.bb_dirty;
            v.active_bbs = sm.cfg.active_bbs;
        } else {
            if (lane == 0u && d_cfg_pool && d_cfg_masks) {
                for (uint32_t w = 0u; w < CFG_MASK_WORDS && pool_slot < 0; w++) {
                    uint32_t cur = d_cfg_masks[w];
                    while (cur != 0xFFFFFFFFu) {
                        int bit = __ffs(~cur) - 1;
                        uint32_t desired = cur | (1u << bit);
                        uint32_t prev = atomicCAS(&d_cfg_masks[w], cur, desired);
                        if (prev == cur) { pool_slot = (int)(w * 32u) + bit; break; }
                        cur = prev;
                    }
                }
            }
            pool_slot = __shfl_sync(0xFFFFFFFFu, pool_slot, 0);
            if (pool_slot < 0) {
                if (d_prof && lane == 0u) atomicAdd(&d_prof->n_peep_fb, 1u);
                return false;
            }
            PostCfgLargeSlot& ls = d_cfg_pool[pool_slot];
            v.bb_start = ls.bb_start;
            v.succ_pack = ls.succ_pack;
            v.ud_all = ls.ud_all;
            v.in_all = ls.in_all;   v.out_all = ls.out_all;
            v.prev_out = ls.prev_out;
            v.bb_dirty = ls.bb_dirty;
            v.active_bbs = ls.active_bbs;
        }

        // 2. Populate bb_start[0..num_bbs] in 32-lane parallel!
        uint32_t cur_bb = 0u;
        for (uint32_t base = 3u; base < n; base += 32u) {
            uint32_t i = base + lane;
            bool ldr = false;
            if (i < n) {
                ldr = (i == 3u) || ((ops[i].flags & 1u) != 0u) || is_bb_term(i - 1u);
            }
            uint32_t m = __ballot_sync(0xFFFFFFFFu, ldr);
            if (ldr) {
                uint32_t bid = cur_bb + (uint32_t)__popc(m & exc_mask);
                v.bb_start[bid] = i;
            }
            cur_bb += (uint32_t)__popc(m);
        }
        if (lane == 0u) v.bb_start[num_bbs] = n;
        __syncwarp();

        // 2b. Split giant BBs (> 128 ops) in large functions so 31 lanes never stall on a 1000-op BB!
        //     100% sound for backward liveness (synthetic fallthrough sub-BBs); prefers splitting after CALL/store!
        if (pool_slot >= 0 && num_bbs + 64u < MAX_LARGE_POST_BBS) {
            uint32_t has_giant = 0u;
            for (uint32_t b = lane; b < num_bbs; b += 32u) {
                if (v.bb_start[b + 1u] - v.bb_start[b] > 128u) has_giant = 1u;
            }
            if (__any_sync(0xFFFFFFFFu, has_giant != 0u) != 0) {
                uint32_t new_num_bbs = num_bbs;
                if (lane == 0u) {
                    // Use active_bbs (unused yet) to store extra split count per BB, or expand in-place via tmp!
                    // Count total new BBs first (in-place backward expansion needs exact total!)
                    uint32_t tot = 0u;
                    for (uint32_t b = 0u; b < num_bbs; b++) {
                        uint32_t len = v.bb_start[b + 1u] - v.bb_start[b];
                        uint32_t pieces = (len > 128u) ? ((len + 127u) >> 7) : 1u;
                        if (tot + pieces + (num_bbs - b) > MAX_LARGE_POST_BBS) pieces = 1u;
                        v.active_bbs[b] = (uint16_t)pieces;
                        tot += pieces;
                    }
                    if (tot > num_bbs && tot <= MAX_LARGE_POST_BBS) {
                        uint32_t w = tot;
                        v.bb_start[w] = n;
                        for (int32_t b = (int32_t)num_bbs - 1; b >= 0; b--) {
                            uint32_t bs = v.bb_start[b], be = v.bb_start[b + 1u];
                            uint32_t pieces = (uint32_t)v.active_bbs[b];
                            if (pieces <= 1u) {
                                v.bb_start[--w] = bs;
                            } else {
                                uint32_t step = (be - bs + pieces - 1u) / pieces;
                                for (int32_t p = (int32_t)pieces - 1; p >= 1; p--) {
                                    uint32_t sp = bs + (uint32_t)p * step;
                                    // Prefer splitting right after a CALL or store within [sp - 16 .. sp]
                                    uint32_t best = sp;
                                    uint32_t lo_s = (sp > bs + 16u) ? (sp - 16u) : (bs + 1u);
                                    for (uint32_t k = sp; k > lo_s; k--) {
                                        uint8_t kop = ops[k - 1u].op;
                                        if (kop == IR_CALL_SYM || kop == IR_CALL_R64 ||
                                            (c_sel_props.t[kop] & (SP_GP_STORE | SP_XMM_STORE)) != 0u) {
                                            best = k;
                                            break;
                                        }
                                    }
                                    v.bb_start[--w] = best;
                                }
                                v.bb_start[--w] = bs;
                            }
                        }
                        new_num_bbs = tot;
                    }
                }
                num_bbs = __shfl_sync(0xFFFFFFFFu, new_num_bbs, 0);
                __syncwarp();
            }
        }

        // 3. Build packed CFG edges (succ_pack: s0|s1|exit_fl) in 32-lane parallel (ONCE!)
        uint32_t my_max_bl = 0u;
        for (uint32_t b = lane; b < num_bbs; b += 32u) {
            uint32_t bs = v.bb_start[b], be = v.bb_start[b + 1u];
            if (be - bs > my_max_bl) my_max_bl = be - bs;
            v.bb_dirty[b] = 1u;
            v.prev_out[b] = ~0ULL;
            int32_t last_i = -1;
            for (int32_t k = (int32_t)be - 1; k >= (int32_t)bs; k--) {
                if (ops[k].op != IR_NOP) { last_i = k; break; }
            }
            uint32_t s0 = 0x3FFFu, s1 = 0x3FFFu;
            uint32_t ef = 0u;
            if (last_i < 0) {
                if (b + 1u < num_bbs) s0 = b + 1u;
                else ef = 1u;
            } else {
                const IrOp lo = ld_irop(ops + last_i);
                uint8_t lop = lo.op;
                if (lop == IR_RET || lop == IR_UD2) {
                    ef = 1u;
                } else if (lop == IR_CALL_R64 && lo.r2 == 1u) {
                    ef = 2u;
                } else if (lop == IR_JMP) {
                    uint32_t tgt = (uint32_t)lo.imm;
                    if (tgt >= 3u && tgt < n) {
                        int16_t ts = post_find_bb_bsearch(v.bb_start, num_bbs, tgt);
                        if (ts >= 0) s0 = (uint32_t)ts;
                    } else {
                        ef = 1u;
                    }
                } else if (lop == IR_JCC) {
                    if (b + 1u < num_bbs) s0 = b + 1u;
                    else ef = 1u;
                    uint32_t tgt = (uint32_t)lo.imm;
                    if (tgt >= 3u && tgt < n) {
                        int16_t ts = post_find_bb_bsearch(v.bb_start, num_bbs, tgt);
                        if (ts >= 0 && (uint32_t)ts != s0) s1 = (uint32_t)ts;
                    } else {
                        ef = 1u;
                    }
                } else {
                    if (b + 1u < num_bbs) s0 = b + 1u;
                    else ef = 1u;
                }
            }
            v.succ_pack[b] = s0 | (s1 << 14) | (ef << 28);
        }
        __syncwarp();
        if (d_prof) {
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, my_max_bl, off);
                if (o > my_max_bl) my_max_bl = o;
            }
            if (lane == 0u) {
                atomicMax(&d_prof->max_bblen, my_max_bl);
                unsigned long long dt = (unsigned long long)clock64() - t_c0;
                atomicAdd(&d_prof->peep_sub[0], dt);
                if (n >= 9000u) atomicAdd(&d_prof->max_peep_sub[0], dt);
            }
        }
    }

    const int max_passes = (max_passes_override > 0) ? max_passes_override : ((n > 2048u) ? 2 : 3);
    bool any_chg = false;
    for (int pass = 0; pass < max_passes; pass++) {
        unsigned long long tp0 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        // 4a. Build long-first dirty BB list and run work-stealing 32-lane gen/kill!
        uint32_t num_dirty = 0u;
        for (uint32_t base = 0u; base < num_bbs; base += 32u) {
            uint32_t b = base + lane;
            bool d_long = false;
            if (b < num_bbs) {
                if (v.bb_dirty[b] != 0u) d_long = (v.bb_start[b + 1u] - v.bb_start[b] > 32u);
                else { v.in_all[b] = v.ud_all[b].x; }
            }
            uint32_t m = __ballot_sync(0xFFFFFFFFu, d_long);
            if (d_long) v.active_bbs[num_dirty + (uint32_t)__popc(m & exc_mask)] = (uint16_t)b;
            num_dirty += (uint32_t)__popc(m);
        }
        for (uint32_t base = 0u; base < num_bbs; base += 32u) {
            uint32_t b = base + lane;
            bool d_short = (b < num_bbs) && (v.bb_dirty[b] != 0u) && (v.bb_start[b + 1u] - v.bb_start[b] <= 32u);
            uint32_t m = __ballot_sync(0xFFFFFFFFu, d_short);
            if (d_short) v.active_bbs[num_dirty + (uint32_t)__popc(m & exc_mask)] = (uint16_t)b;
            num_dirty += (uint32_t)__popc(m);
        }
        if (lane == 0u) sm.cfg.bb_cursor = 0u;
        __syncwarp();
        while (true) {
            uint32_t slot = atomicAdd(&sm.cfg.bb_cursor, 1u);
            if (slot >= num_dirty) break;
            uint32_t b = (uint32_t)v.active_bbs[slot];
            uint32_t bs = v.bb_start[b], be = v.bb_start[b + 1u];
            uint64_t uall = 0ULL, dall = 0ULL;
            for (uint32_t i = bs; i < be; i++) {
                const IrOp o = ld_irop(ops + i);
                uint8_t op = o.op;
                if (op == IR_NOP) continue;
                if (op == IR_LEAVE || op == IR_RET) {
                    uall |= (POST_RET_LIVE_ALL & ~dall);
                    dall |= (POST_ALL_LIVE & ~POST_RET_LIVE_ALL);
                    break;
                }
                SelOpEff ef = sel_op_effects_fast(o);
                uint16_t gu = ef.gu, gd = ef.gd;
                uint16_t hu = 0u;
                if (gu != 0u && (c_sel_props.t[op] & SP_READS_LO32) == 0u) {
                    if (op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
                        op == IR_SHL_CL64 || op == IR_SHR_CL64 || op == IR_SAR_CL64 ||
                        op == IR_ROL_CL64 || op == IR_ROR_CL64) {
                        hu = (o.r1 < 16u) ? (uint16_t)(1u << o.r1) : 0u;
                    } else {
                        hu = gu;
                    }
                }
                uint16_t hd = (op == IR_SETCC) ? 0u : gd;
                uint64_t um = (uint64_t)gu | ((uint64_t)hu << 16) | ((uint64_t)((ef.fl >> 1) & 1u) << 32);
                uint64_t dm = (uint64_t)gd | ((uint64_t)hd << 16) | ((uint64_t)(ef.fl & 1u) << 32);
                uall |= (um & ~dall);
                dall |= dm;
                if (is_ctrl_flow_fast(op) && op != IR_JMP && op != IR_JCC) {
                    uall |= (POST_ALL_LIVE & ~dall);
                }
            }
            v.ud_all[b] = make_ulonglong2(uall, dall);
            v.in_all[b] = uall;
        }
        __syncwarp();
        unsigned long long tp1 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (d_prof && lane == 0u) {
            atomicAdd(&d_prof->peep_sub[1], tp1 - tp0);
            if (n >= 9000u) atomicAdd(&d_prof->max_peep_sub[1], tp1 - tp0);
        }

        // 4b. 32-lane parallel reverse-chunk packed-64b backward fixed-point iteration
        //     (1x 32b succ_pack + 1x 128b ud_all load, ZERO out_all writes during iterations!)
        bool converged = false;
        uint32_t iters_used = 0u;
        int32_t top_base = (int32_t)(((num_bbs - 1u) >> 5) << 5);
        for (uint32_t iter = 0u; iter < 48u; iter++) {
            iters_used = iter + 1u;
            uint32_t chg_it = 0u;
            for (int32_t base = top_base; base >= 0; base -= 32) {
                uint32_t b = (uint32_t)base + lane;
                if (b < num_bbs) {
                    uint32_t sp = v.succ_pack[b];
                    uint32_t ef = sp >> 28;
                    uint64_t oall = (ef & 2u) ? POST_ALL_LIVE : ((ef & 1u) ? POST_RET_LIVE_ALL : 0ULL);
                    uint32_t s0 = sp & 0x3FFFu;
                    uint32_t s1 = (sp >> 14) & 0x3FFFu;
                    if (s0 != 0x3FFFu) oall |= v.in_all[s0];
                    if (s1 != 0x3FFFu) oall |= v.in_all[s1];
                    ulonglong2 ud = v.ud_all[b];
                    uint64_t iall = ud.x | (oall & ~ud.y);
                    if (iall != v.in_all[b]) {
                        v.in_all[b] = iall;
                        chg_it = 1u;
                    }
                }
                __syncwarp();
            }
            if (__any_sync(0xFFFFFFFFu, chg_it != 0u) == 0) { converged = true; break; }
        }
        // Compute final out_all[b] ONCE after convergence!
        for (uint32_t b = lane; b < num_bbs; b += 32u) {
            if (!converged) {
                v.out_all[b] = POST_ALL_LIVE;
            } else {
                uint32_t sp = v.succ_pack[b];
                uint32_t ef = sp >> 28;
                uint64_t oall = (ef & 2u) ? POST_ALL_LIVE : ((ef & 1u) ? POST_RET_LIVE_ALL : 0ULL);
                uint32_t s0 = sp & 0x3FFFu;
                uint32_t s1 = (sp >> 14) & 0x3FFFu;
                if (s0 != 0x3FFFu) oall |= v.in_all[s0];
                if (s1 != 0x3FFFu) oall |= v.in_all[s1];
                v.out_all[b] = oall;
            }
        }
        __syncwarp();
        unsigned long long tp2 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (d_prof && lane == 0u) {
            atomicMax(&d_prof->max_fp_iters, iters_used);
            atomicAdd(&d_prof->peep_sub[2], tp2 - tp1);
            if (n >= 9000u) atomicAdd(&d_prof->max_peep_sub[2], tp2 - tp1);
        }

        // Build LONG-FIRST compact list of active BBs (dirty OR out_all changed!)
        uint32_t num_act = 0u;
        for (uint32_t base = 0u; base < num_bbs; base += 32u) {
            uint32_t b = base + lane;
            bool act_long = false;
            if (b < num_bbs) {
                uint64_t oa = v.out_all[b];
                bool act = (v.bb_dirty[b] != 0u) || (oa != v.prev_out[b]);
                v.prev_out[b] = oa;
                v.bb_dirty[b] = act ? 2u : 0u; // tag=2: active
                act_long = act && (v.bb_start[b + 1u] - v.bb_start[b] > 32u);
            }
            uint32_t m = __ballot_sync(0xFFFFFFFFu, act_long);
            if (act_long) v.active_bbs[num_act + (uint32_t)__popc(m & exc_mask)] = (uint16_t)b;
            num_act += (uint32_t)__popc(m);
        }
        for (uint32_t base = 0u; base < num_bbs; base += 32u) {
            uint32_t b = base + lane;
            bool act_short = false;
            if (b < num_bbs) {
                bool act = (v.bb_dirty[b] == 2u);
                v.bb_dirty[b] = 0u;
                act_short = act && (v.bb_start[b + 1u] - v.bb_start[b] <= 32u);
            }
            uint32_t m = __ballot_sync(0xFFFFFFFFu, act_short);
            if (act_short) v.active_bbs[num_act + (uint32_t)__popc(m & exc_mask)] = (uint16_t)b;
            num_act += (uint32_t)__popc(m);
        }
        if (num_act == 0u) break;

        // 4c. Flattened 32-lane BB-parallel backward-walk peephole with SMEM w_hdr Ring Buffer!
        if (lane == 0u) sm.cfg.bb_cursor = 0u;
        __syncwarp();
        uint32_t my_chg = 0u;
        uint32_t my_steps = 0u, my_m64 = 0u, my_rb = 0u;

        bool has_bb = false;
        uint32_t cur_b = 0u, bs = 0u;
        int32_t ii = -1;
        int w_head = 0, w_cnt = 0;
        uint64_t live_after_i = 0ULL;
        bool cur_bb_chg = false;

        while (true) {
            if (!has_bb) {
                uint32_t slot = atomicAdd(&sm.cfg.bb_cursor, 1u);
                if (slot >= num_act) break;
                cur_b = (uint32_t)v.active_bbs[slot];
                bs = v.bb_start[cur_b];
                uint32_t be = v.bb_start[cur_b + 1u];
                ii = (int32_t)be - 1;
                w_head = 0;
                w_cnt = 0;
                live_after_i = v.out_all[cur_b];
                cur_bb_chg = false;
                has_bb = (ii >= (int32_t)bs);
                if (!has_bb) continue;
            }

            if (d_prof && n >= 9000u) my_steps++;
            uint32_t i = (uint32_t)ii;
            IrOp o0 = ld_irop(ops + i);
            if (o0.op != IR_NOP) {
                uint32_t o0_hdr = pack_irop_hdr(o0);
                bool called_m64 = false;
                bool mutated = post_ra_peep_step_fast(ops, i, o0, o0_hdr, live_after_i, sm.cfg, lane, w_head, w_cnt, called_m64);
                if (d_prof && n >= 9000u && called_m64) my_m64++;
                if (!mutated) {
                    uint64_t lb = post_op_live_back(o0, live_after_i);
                    w_head = (w_head - 1) & 7;
                    sm.cfg.w_idx[w_head][lane]   = i;
                    sm.cfg.w_hdr[w_head][lane]   = o0_hdr;
                    sm.cfg.w_lv_lo[w_head][lane] = (uint32_t)live_after_i;
                    sm.cfg.w_lv_fl[w_head][lane] = (uint8_t)(live_after_i >> 32);
                    if (w_cnt < 8) w_cnt++;
                    live_after_i = lb;
                } else {
                    cur_bb_chg = true;
                    my_chg = 1u;
                    if (d_prof && n >= 9000u) my_rb++;
                    uint64_t pk = post_ra_ring_rebuild(ops, i, sm.cfg, lane, w_head, w_cnt, live_after_i);
                    live_after_i = pk & 0x1FFFFFFFFULL;
                    w_head = (int)((pk >> 40) & 7u);
                    w_cnt  = (int)((pk >> 48) & 15u);
                }
            }
            ii--;
            if (ii < (int32_t)bs) {
                if (cur_bb_chg) v.bb_dirty[cur_b] = 1u;
                has_bb = false;
            }
        }
        __syncwarp();
        if (d_prof && n >= 9000u) {
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t s = __shfl_xor_sync(0xFFFFFFFFu, my_steps, off); if (s > my_steps) my_steps = s;
                my_m64 += __shfl_xor_sync(0xFFFFFFFFu, my_m64, off);
                my_rb  += __shfl_xor_sync(0xFFFFFFFFu, my_rb, off);
            }
        }
        if (d_prof && lane == 0u) {
            unsigned long long dt = (unsigned long long)clock64() - tp2;
            atomicAdd(&d_prof->peep_sub[3], dt);
            if (n >= 9000u) {
                atomicAdd(&d_prof->max_peep_sub[3], dt);
                atomicAdd(&d_prof->max_peep_steps, my_steps);
                atomicAdd(&d_prof->max_peep_m64, my_m64);
                atomicAdd(&d_prof->max_peep_rb, my_rb);
            }
        }
        if (__any_sync(0xFFFFFFFFu, my_chg != 0u) == 0) break;
        any_chg = true;
    }

    if (keep_slot && pool_slot >= 0) {
        io_pool_slot = pool_slot;
        io_num_bbs = num_bbs;
    } else if (pool_slot >= 0) {
        __syncwarp();
        if (lane == 0u) {
            atomicAnd(&d_cfg_masks[pool_slot >> 5], ~(1u << (pool_slot & 31)));
        }
        __syncwarp();
        io_pool_slot = -1;
        io_num_bbs = 0u;
    }
    return any_chg;
}

// Single-EBB (or full-function with snaps) zero-stack SMEM + bitmask CSE runner!
template <bool USE_SNAP>
__device__ __noinline__ bool post_ra_cse_run_range_fast(
    IrOp* ops, uint32_t n, uint32_t lo, uint32_t hi,
    CseLaneSmem& st, PostRaSnapP* snaps, const uint16_t* idx_map,
    bool allow_non_rbp_mem_opt, bool allow_rbp_local_opt,
    bool allow_strict_alias, bool has_any_rbp_lea)
{
    const bool track_mem = allow_non_rbp_mem_opt || allow_rbp_local_opt;
    uint64_t copy_of_packed = 0ULL;
    uint16_t copy_valid_m   = 0u;
    uint16_t reg_cvalid_m   = 0u;
    uint16_t reg_zext32_m   = 0u;
    uint16_t reg_sext32_m   = 0u;
    uint16_t reg_rbp_local_m = 0u;
    uint16_t sib_valid_m    = 0u;
    uint8_t  mem_valid_m    = 0u;
    uint8_t  sib_mem_valid_m = 0u;
    uint8_t  mem_rr         = 0u;
    uint8_t  sib_rr         = 0u;
    uint8_t  snap_rr        = 0u;
    uint8_t  snap_valid_m   = 0u;
    PostRaCmpState last_cmp{};
    last_cmp.valid = 0u;
    bool chg = false;

    if constexpr (USE_SNAP) {
        for (int s = 0; s < 4; s++) snaps[s].valid = 0u;
    }

    auto has_copy = [&](uint8_t r) -> bool { return (copy_valid_m & (uint16_t)(1u << r)) != 0u; };
    auto get_copy = [&](uint8_t r) -> uint8_t { return (uint8_t)((copy_of_packed >> ((uint32_t)r * 4u)) & 0xFu); };
    auto set_copy = [&](uint8_t r, uint8_t v) {
        uint32_t sh = (uint32_t)r * 4u;
        copy_of_packed = (copy_of_packed & ~(0xFULL << sh)) | ((uint64_t)(v & 0xFu) << sh);
        copy_valid_m |= (uint16_t)(1u << r);
    };
    auto clr_copy = [&](uint8_t r) { copy_valid_m &= (uint16_t)~(1u << r); };
    auto canon = [&](uint8_t r) -> uint8_t { return (r < 16u && has_copy(r)) ? get_copy(r) : r; };

    auto reset_state = [&]() {
        copy_valid_m = 0u; reg_cvalid_m = 0u; reg_zext32_m = 0u; reg_sext32_m = 0u;
        reg_rbp_local_m = 0u; sib_valid_m = 0u; mem_valid_m = 0u; sib_mem_valid_m = 0u;
        last_cmp.valid = 0u;
    };
    auto clear_mem = [&]() { mem_valid_m = 0u; sib_mem_valid_m = 0u; };

    auto clobber_reg = [&](uint8_t r) {
        if (r >= 16u) return;
        uint16_t rbit = (uint16_t)(1u << r);
        reg_cvalid_m    &= (uint16_t)~rbit;
        reg_zext32_m    &= (uint16_t)~rbit;
        reg_sext32_m    &= (uint16_t)~rbit;
        reg_rbp_local_m &= (uint16_t)~rbit;
        sib_valid_m     &= (uint16_t)~rbit;
        copy_valid_m    &= (uint16_t)~rbit;

        int8_t new_root = -1;
        if (copy_valid_m != 0u) {
            uint16_t cm = copy_valid_m;
            while (cm) {
                int k = __ffs((uint32_t)cm) - 1;
                cm &= (uint16_t)(cm - 1u);
                if (get_copy((uint8_t)k) == r) {
                    if (new_root < 0) {
                        new_root = (int8_t)k;
                        clr_copy((uint8_t)k);
                    } else {
                        set_copy((uint8_t)k, (uint8_t)new_root);
                    }
                }
            }
        }
        if (sib_valid_m != 0u) {
            uint16_t smask = sib_valid_m;
            while (smask) {
                int k = __ffs((uint32_t)smask) - 1;
                smask &= (uint16_t)(smask - 1u);
                PostRaSibRegP sr = st.reg_sib[k];
                bool mod = false;
                if (sr.base_reg == r) {
                    if (new_root >= 0) { sr.base_reg = (uint8_t)new_root; mod = true; }
                    else { sib_valid_m &= (uint16_t)~(1u << k); continue; }
                }
                if (sr.idx_reg == r) {
                    if (new_root >= 0) { sr.idx_reg = (uint8_t)new_root; mod = true; }
                    else { sib_valid_m &= (uint16_t)~(1u << k); continue; }
                }
                if (mod) st.reg_sib[k] = sr;
            }
        }
        if (mem_valid_m != 0u) {
            uint32_t mm = mem_valid_m;
            while (mm) {
                int m = __ffs(mm) - 1;
                mm &= (mm - 1u);
                PostRaMemEntP me = st.mem[m];
                bool mod = false;
                if (me.base_reg == r) {
                    if (new_root >= 0) { me.base_reg = (uint8_t)new_root; mod = true; }
                    else { mem_valid_m &= (uint8_t)~(1u << m); continue; }
                }
                if (me.val_reg == r) {
                    if (new_root >= 0) { me.val_reg = (uint8_t)new_root; mod = true; }
                    else { mem_valid_m &= (uint8_t)~(1u << m); continue; }
                }
                if (mod) st.mem[m] = me;
            }
        }
        if (sib_mem_valid_m != 0u) {
            uint32_t mm = sib_mem_valid_m;
            while (mm) {
                int m = __ffs(mm) - 1;
                mm &= (mm - 1u);
                uint32_t meta = st.sib_mem[m].meta;
                uint8_t br = sib_meta_base(meta);
                uint8_t ir = sib_meta_idx(meta);
                uint8_t vr = sib_meta_val(meta);
                bool mod = false;
                if (br == r) {
                    if (new_root >= 0) { br = (uint8_t)new_root; mod = true; }
                    else { sib_mem_valid_m &= (uint8_t)~(1u << m); continue; }
                }
                if (ir == r) {
                    if (new_root >= 0) { ir = (uint8_t)new_root; mod = true; }
                    else { sib_mem_valid_m &= (uint8_t)~(1u << m); continue; }
                }
                if (vr == r) {
                    if (new_root >= 0) { vr = (uint8_t)new_root; mod = true; }
                    else { sib_mem_valid_m &= (uint8_t)~(1u << m); continue; }
                }
                if (mod) {
                    st.sib_mem[m].meta = pack_sib_mem_meta(br, ir, vr, sib_meta_sc(meta), sib_meta_w(meta), sib_meta_lop(meta));
                }
            }
        }
        if (last_cmp.valid) {
            if (last_cmp.r1 == r) {
                if (new_root >= 0) last_cmp.r1 = (uint8_t)new_root;
                else last_cmp.valid = 0u;
            }
            if (last_cmp.valid && (last_cmp.op == IR_CMP_RR64 || last_cmp.op == IR_CMP_RR32) && last_cmp.r2 == r) {
                if (new_root >= 0) last_cmp.r2 = (uint8_t)new_root;
                else last_cmp.valid = 0u;
            }
        }
    };

    auto mem_insert = [&](uint8_t base_r, int32_t disp, uint8_t val_r, uint8_t load_op, uint8_t w) {
        if (base_r >= 16u || val_r >= 16u || base_r == RSP || val_r == RSP) return;
        uint32_t mm = mem_valid_m;
        while (mm) {
            int m = __ffs(mm) - 1;
            mm &= (mm - 1u);
            PostRaMemEntP me = st.mem[m];
            if (me.base_reg == base_r && me.disp == disp && me.width == w) {
                me.val_reg = val_r; me.load_op = load_op;
                st.mem[m] = me;
                return;
            }
        }
        int slot = (mem_valid_m != 0xFFu) ? (__ffs((uint32_t)(uint8_t)~mem_valid_m) - 1) : (int)(mem_rr++ & 7u);
        st.mem[slot] = {disp, base_r, val_r, load_op, w};
        mem_valid_m |= (uint8_t)(1u << slot);
    };

    auto sib_mem_insert = [&](uint8_t base_r, uint8_t idx_r, uint8_t sc, int32_t disp, uint8_t val_r, uint8_t load_op, uint8_t w) {
        if ((base_r >= 16u && base_r != 255u) || idx_r >= 16u || val_r >= 16u || base_r == RSP || val_r == RSP) return;
        uint32_t mm = sib_mem_valid_m;
        while (mm) {
            int m = __ffs(mm) - 1;
            mm &= (mm - 1u);
            PostRaSibMemEntP me = st.sib_mem[m];
            if (me.disp == disp && sib_meta_base(me.meta) == base_r && sib_meta_idx(me.meta) == idx_r &&
                sib_meta_sc(me.meta) == sc && sib_meta_w(me.meta) == w) {
                st.sib_mem[m].meta = pack_sib_mem_meta(base_r, idx_r, val_r, sc, w, load_op);
                return;
            }
        }
        int slot = (sib_mem_valid_m != 0xFFu) ? (__ffs((uint32_t)(uint8_t)~sib_mem_valid_m) - 1) : (int)(sib_rr++ & 7u);
        st.sib_mem[slot] = {disp, pack_sib_mem_meta(base_r, idx_r, val_r, sc, w, load_op)};
        sib_mem_valid_m |= (uint8_t)(1u << slot);
    };

    auto is_sole_pred_target = [&](uint32_t tgt) -> bool {
        if constexpr (!USE_SNAP) return false;
        if (tgt >= n || idx_map[tgt] != 1u) return false;
        for (int32_t k = (int32_t)tgt - 1; k >= 3; k--) {
            uint8_t kop = ops[k].op;
            if (kop == IR_NOP) continue;
            return (kop == IR_JMP || kop == IR_RET || kop == IR_UD2);
        }
        return false;
    };

    auto save_snap = [&](uint32_t tgt) {
        if constexpr (!USE_SNAP) return;
        int slot = -1;
        for (int s = 0; s < 4; s++) {
            if (!snaps[s].valid || snaps[s].tgt == tgt) { slot = s; break; }
        }
        if (slot < 0) slot = (int)(snap_rr++ & 3u);
        PostRaSnapP& sn = snaps[slot];
        sn.tgt            = tgt;
        sn.copy_of_packed = copy_of_packed;
        sn.copy_valid_m   = copy_valid_m;
        sn.cvalid_m       = reg_cvalid_m;
        sn.zext32_m       = reg_zext32_m;
        sn.sext32_m       = reg_sext32_m;
        sn.rbp_local_m    = reg_rbp_local_m;
        sn.mem_valid_m    = mem_valid_m;
        uint16_t cv = reg_cvalid_m;
        while (cv) { int r = __ffs((uint32_t)cv) - 1; cv &= (uint16_t)(cv - 1u); sn.cval[r] = st.reg_cval[r]; }
        uint32_t mm = mem_valid_m;
        while (mm) { int m = __ffs(mm) - 1; mm &= (mm - 1u); sn.mem[m] = st.mem[m]; }
        sn.cmp   = last_cmp;
        sn.valid = 1u;
        snap_valid_m |= (uint8_t)(1u << slot);
    };

    bool prev_uncond = false;
    for (uint32_t i = lo; i < hi; i++) {
        IrOp o = ops[i];
        bool o_dirty = false;

        if constexpr (USE_SNAP) {
            if ((o.flags & 1u) != 0u) {
                bool restored = false;
                if (prev_uncond && snap_valid_m != 0u && idx_map[i] == 1u) {
                    uint32_t sm = snap_valid_m;
                    while (sm) {
                        int s = __ffs(sm) - 1;
                        sm &= (sm - 1u);
                        if (snaps[s].tgt == i) {
                            const PostRaSnapP& sn = snaps[s];
                            copy_of_packed  = sn.copy_of_packed;
                            copy_valid_m    = sn.copy_valid_m;
                            reg_cvalid_m    = sn.cvalid_m;
                            reg_zext32_m    = sn.zext32_m;
                            reg_sext32_m    = sn.sext32_m;
                            reg_rbp_local_m = sn.rbp_local_m;
                            mem_valid_m     = sn.mem_valid_m;
                            sib_valid_m     = 0u;
                            sib_mem_valid_m = 0u;
                            uint16_t cv = reg_cvalid_m;
                            while (cv) { int r = __ffs((uint32_t)cv) - 1; cv &= (uint16_t)(cv - 1u); st.reg_cval[r] = sn.cval[r]; }
                            uint32_t mm = mem_valid_m;
                            while (mm) { int m = __ffs(mm) - 1; mm &= (mm - 1u); st.mem[m] = sn.mem[m]; }
                            last_cmp = sn.cmp;
                            snaps[s].valid = 0u;
                            snap_valid_m &= (uint8_t)~(1u << s);
                            restored = true;
                            break;
                        }
                    }
                }
                if (!restored) reset_state();
                prev_uncond = false;
            }
        }
        uint8_t op = o.op;
        if (op == IR_NOP) continue;

        if constexpr (USE_SNAP) {
            if (op == IR_JMP || op == IR_RET || op == IR_UD2) {
                if (op == IR_JMP) {
                    uint32_t tgt = (uint32_t)o.imm;
                    if (tgt > i && is_sole_pred_target(tgt)) save_snap(tgt);
                }
                reset_state();
                prev_uncond = true;
                continue;
            }
            if (op == IR_JCC) {
                uint32_t tgt = (uint32_t)o.imm;
                if (tgt > i && is_sole_pred_target(tgt)) save_snap(tgt);
                prev_uncond = false;
                continue;
            }
            prev_uncond = false;
            if ((c_sel_props.t[op] & SP_CSE_RESET) != 0u) {
                reset_state();
                continue;
            }
        } else {
            if (op == IR_JCC) continue;
        }

        if ((o.flags & 0x30u) != 0u) {
            clear_mem();
            last_cmp.valid = 0u;
            SelOpEff ef = sel_op_effects_fast(o);
            uint16_t gd = ef.gd;
            while (gd) { int r = __ffs((uint32_t)gd) - 1; gd &= (uint16_t)(gd - 1u); clobber_reg((uint8_t)r); }
            continue;
        }

        uint16_t p_op = c_sel_props.t[op];

        // Multi-use canonical copy substitution for read-only GP source operands (only if copy_valid_m != 0!)
        if (copy_valid_m != 0u) {
            auto subst_ro = [&](uint8_t& reg, bool allow_rsp_no) {
                if (reg < 16u && has_copy(reg)) {
                    uint8_t c = get_copy(reg);
                    if (c < 16u && c != reg && (!allow_rsp_no || c != RSP)) {
                        reg = c;
                        o_dirty = true;
                        chg = true;
                    }
                }
            };
            if (op == IR_LEA && o.r2 < 16u && o.r2 != RBP) {
                subst_ro(o.r2, true);
            } else if (op == IR_LEA_SIB) {
                if (o.r2 < 16u && o.r2 != RBP) subst_ro(o.r2, true);
                uint8_t ir_s = (uint8_t)(o.aux & 0xFFu);
                if (ir_s < 16u && has_copy(ir_s)) {
                    uint8_t c = get_copy(ir_s);
                    if (c < 16u && c != RSP && c != ir_s) {
                        o.aux = (o.aux & ~0xFFu) | (uint32_t)c;
                        o_dirty = true;
                        chg = true;
                    }
                }
            } else if ((p_op & (SP_GP_LOAD | SP_XMM_LOAD)) != 0u && o.r2 < 16u && o.r2 != RBP && o.r2 != RSP) {
                subst_ro(o.r2, true);
            } else if ((p_op & (SP_GP_STORE | SP_XMM_STORE)) != 0u) {
                if (o.r1 < 16u && o.r1 != RBP && o.r1 != RSP) subst_ro(o.r1, true);
                if ((p_op & SP_GP_STORE) != 0u && o.r2 < 16u) subst_ro(o.r2, true);
            } else if (op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_TEST_RR64 || op == IR_TEST_RR32) {
                subst_ro(o.r1, true);
                subst_ro(o.r2, true);
            } else if (op == IR_CMP_RI64 || op == IR_CMP_RI32) {
                subst_ro(o.r1, true);
            } else if ((p_op & (SP_COMM64 | SP_COMM32)) != 0u ||
                       op == IR_SUB_RR64 || op == IR_SUB_RR32 ||
                       op == IR_CMOVCC64 || op == IR_CMOVCC32 ||
                       op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32 ||
                       op == IR_MOVZX_RR8 || op == IR_MOVSX_RR8 || op == IR_MOVZX_RR16 || op == IR_MOVSX_RR16) {
                subst_ro(o.r2, true);
            }
        }

        // Redundant constant-load elimination
        if ((op == IR_MOV_RI32 || op == IR_MOV_RI64) && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
            uint64_t cv = (op == IR_MOV_RI32) ? (uint64_t)(uint32_t)o.imm : o.imm;
            uint16_t rbit = (uint16_t)(1u << o.r1);
            if ((reg_cvalid_m & rbit) != 0u && st.reg_cval[o.r1] == cv &&
                (cv != 0ULL || post_ra_flags_dead_at_fast(ops, n, i + 1u))) {
                ops[i].op = IR_NOP;
                chg = true;
                continue;
            }
            if (cv == 0ULL) last_cmp.valid = 0u;
            clobber_reg(o.r1);
            reg_cvalid_m |= rbit;
            st.reg_cval[o.r1] = cv;
            if ((cv >> 32) == 0ULL) reg_zext32_m |= rbit;
            if ((int64_t)(int32_t)(uint32_t)cv == (int64_t)cv) reg_sext32_m |= rbit;
            continue;
        }

        if (op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u &&
            o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
            uint8_t src_root = canon(o.r2);
            if (canon(o.r1) == src_root) {
                ops[i].op = IR_NOP;
                chg = true;
                continue;
            }
            uint16_t sbit = (uint16_t)(1u << o.r2);
            uint16_t dbit = (uint16_t)(1u << o.r1);
            bool scv = (reg_cvalid_m & sbit) != 0u;
            uint64_t scval = scv ? st.reg_cval[o.r2] : 0ULL;
            bool sz  = (reg_zext32_m & sbit) != 0u;
            bool ss  = (reg_sext32_m & sbit) != 0u;
            bool srl = (reg_rbp_local_m & sbit) != 0u;
            bool has_ssib = (sib_valid_m & sbit) != 0u;
            PostRaSibRegP ssib = has_ssib ? st.reg_sib[o.r2] : PostRaSibRegP{0, 0, 0, 0, 0};
            clobber_reg(o.r1);
            src_root = canon(o.r2);
            if (src_root != o.r1) set_copy(o.r1, src_root);
            if (scv) { reg_cvalid_m |= dbit; st.reg_cval[o.r1] = scval; }
            if (sz)  reg_zext32_m |= dbit;
            if (ss)  reg_sext32_m |= dbit;
            if (srl) reg_rbp_local_m |= dbit;
            if (has_ssib && ssib.base_reg != o.r1 && ssib.idx_reg != o.r1) {
                st.reg_sib[o.r1] = ssib;
                sib_valid_m |= dbit;
            }
            continue;
        }

        if (op == IR_MOV_RR32 && o.r1 < 16u && o.r2 < 16u &&
            o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
            uint16_t sbit = (uint16_t)(1u << o.r2);
            uint16_t dbit = (uint16_t)(1u << o.r1);
            if ((reg_zext32_m & sbit) != 0u) {
                uint8_t src_root = canon(o.r2);
                if (canon(o.r1) == src_root) {
                    ops[i].op = IR_NOP;
                    chg = true;
                    continue;
                }
                o.op = IR_MOV_RR64;
                ops[i] = o;
                bool scv = (reg_cvalid_m & sbit) != 0u;
                uint64_t scval = scv ? st.reg_cval[o.r2] : 0ULL;
                bool ss = (reg_sext32_m & sbit) != 0u;
                clobber_reg(o.r1);
                src_root = canon(o.r2);
                if (src_root != o.r1) set_copy(o.r1, src_root);
                if (scv) { reg_cvalid_m |= dbit; st.reg_cval[o.r1] = scval; }
                reg_zext32_m |= dbit;
                if (ss) reg_sext32_m |= dbit;
                chg = true;
                continue;
            }
            bool scv = (reg_cvalid_m & sbit) != 0u;
            uint64_t scval = scv ? (uint64_t)(uint32_t)st.reg_cval[o.r2] : 0ULL;
            clobber_reg(o.r1);
            reg_zext32_m |= dbit;
            if (scv) {
                reg_cvalid_m |= dbit;
                st.reg_cval[o.r1] = scval;
                if ((scval & 0x80000000ULL) == 0ULL) reg_sext32_m |= dbit;
            }
            continue;
        }

        if (op == IR_MOVSXD_RR && o.r1 < 16u && o.r2 < 16u &&
            o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
            uint16_t sbit = (uint16_t)(1u << o.r2);
            uint16_t dbit = (uint16_t)(1u << o.r1);
            if ((reg_sext32_m & sbit) != 0u) {
                uint8_t src_root = canon(o.r2);
                if (canon(o.r1) == src_root) {
                    ops[i].op = IR_NOP;
                    chg = true;
                    continue;
                }
                o.op = IR_MOV_RR64;
                ops[i] = o;
                bool scv = (reg_cvalid_m & sbit) != 0u;
                uint64_t scval = scv ? st.reg_cval[o.r2] : 0ULL;
                bool sz = (reg_zext32_m & sbit) != 0u;
                clobber_reg(o.r1);
                src_root = canon(o.r2);
                if (src_root != o.r1) set_copy(o.r1, src_root);
                if (scv) { reg_cvalid_m |= dbit; st.reg_cval[o.r1] = scval; }
                if (sz)  reg_zext32_m |= dbit;
                reg_sext32_m |= dbit;
                chg = true;
                continue;
            }
            clobber_reg(o.r1);
            reg_sext32_m |= dbit;
            continue;
        }

        if (op == IR_LEA && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
            if (o_dirty) ops[i] = o;
            bool is_rl = allow_rbp_local_opt && ((o.r2 == RBP) || (o.r2 < 16u && (reg_rbp_local_m & (uint16_t)(1u << o.r2)) != 0u));
            clobber_reg(o.r1);
            if (is_rl) reg_rbp_local_m |= (uint16_t)(1u << o.r1);
            continue;
        }

        if (op == IR_LEA_SIB && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
            if (o_dirty) ops[i] = o;
            if (!track_mem) {
                clobber_reg(o.r1);
                continue;
            }
            uint8_t br = (o.r2 < 16u) ? canon(o.r2) : o.r2;
            uint8_t ir = (uint8_t)(o.aux & 0xFFu);
            uint8_t sc = (uint8_t)((o.aux >> 8) & 0xFFu);
            if (ir < 16u) ir = canon(ir);
            int32_t d = (int32_t)(int64_t)o.imm;
            bool is_rl = allow_rbp_local_opt && ((br == RBP) || (br < 16u && (reg_rbp_local_m & (uint16_t)(1u << br)) != 0u));
            uint8_t rec_br = br, rec_ir = ir;
            if (o.r1 == br) {
                rec_br = 254u;
                uint16_t cm = copy_valid_m & (uint16_t)~(1u << o.r1);
                while (cm) { int k = __ffs((uint32_t)cm) - 1; cm &= (uint16_t)(cm - 1u); if (get_copy((uint8_t)k) == br) { rec_br = (uint8_t)k; break; } }
            }
            if (o.r1 == ir) {
                rec_ir = 254u;
                uint16_t cm = copy_valid_m & (uint16_t)~(1u << o.r1);
                while (cm) { int k = __ffs((uint32_t)cm) - 1; cm &= (uint16_t)(cm - 1u); if (get_copy((uint8_t)k) == ir) { rec_ir = (uint8_t)k; break; } }
            }
            clobber_reg(o.r1);
            if (is_rl) reg_rbp_local_m |= (uint16_t)(1u << o.r1);
            if ((rec_br < 16u || rec_br == 255u) && rec_ir < 16u && rec_br != o.r1 && rec_ir != o.r1) {
                PostRaSibRegP tmp;
                tmp.disp = d;
                tmp.base_reg = (uint8_t)((rec_br < 16u) ? canon(rec_br) : 255u);
                tmp.idx_reg = canon(rec_ir);
                tmp.sc = sc;
                tmp.pad = 0u;
                st.reg_sib[o.r1] = tmp;
                sib_valid_m |= (uint16_t)(1u << o.r1);
            }
            continue;
        }

        // GP Memory Load CSE / Store-to-Load Forwarding
        if (track_mem && (p_op & SP_GP_LOAD) != 0u && o.r2 != RBP && o.r2 != RSP &&
            o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
            bool load_opt_ok = allow_non_rbp_mem_opt ||
                (allow_rbp_local_opt && o.r2 < 16u && (reg_rbp_local_m & (uint16_t)(1u << o.r2)) != 0u);
            if (load_opt_ok) {
                uint8_t lw = (uint8_t)((p_op >> SP_W_SHIFT) & 0xFu);
                uint8_t cb = canon(o.r2);
                int32_t d  = (int32_t)(int64_t)o.imm;
                bool has_psib = (o.r2 < 16u) && ((sib_valid_m & (uint16_t)(1u << o.r2)) != 0u);
                PostRaSibRegP psib = has_psib ? st.reg_sib[o.r2] : PostRaSibRegP{0, 0, 0, 0, 0};

                int hit_m = -1;
                if (mem_valid_m != 0u) {
                    uint32_t mm = mem_valid_m;
                    while (mm) {
                        int m = __ffs(mm) - 1;
                        mm &= (mm - 1u);
                        PostRaMemEntP me = st.mem[m];
                        if (me.base_reg != cb || me.disp != d || me.width != lw) continue;
                        if (me.load_op == op || (me.load_op == 0u && (op == IR_MOV_RM64 || op == IR_MOV_RM32))) {
                            hit_m = m;
                            break;
                        }
                    }
                }
                int hit_sib = -1;
                if (hit_m < 0 && has_psib && sib_mem_valid_m != 0u) {
                    int64_t tot_d = (int64_t)psib.disp + (int64_t)d;
                    if (tot_d >= -2147483648LL && tot_d <= 2147483647LL) {
                        int32_t sd = (int32_t)tot_d;
                        uint8_t sb = (psib.base_reg < 16u) ? canon(psib.base_reg) : psib.base_reg;
                        uint8_t si = canon(psib.idx_reg);
                        uint32_t mm = sib_mem_valid_m;
                        while (mm) {
                            int m = __ffs(mm) - 1;
                            mm &= (mm - 1u);
                            PostRaSibMemEntP me = st.sib_mem[m];
                            if (me.disp != sd) continue;
                            uint32_t meta = me.meta;
                            if (sib_meta_base(meta) != sb || sib_meta_idx(meta) != si ||
                                sib_meta_sc(meta) != psib.sc || sib_meta_w(meta) != lw) continue;
                            uint8_t lop = sib_meta_lop(meta);
                            if (lop == op || (lop == 0u && (op == IR_MOV_RM64 || op == IR_MOV_RM32))) {
                                hit_sib = m;
                                break;
                            }
                        }
                    }
                }
                if (hit_m >= 0 || hit_sib >= 0) {
                    uint8_t vr = (hit_m >= 0) ? canon(st.mem[hit_m].val_reg) : canon(sib_meta_val(st.sib_mem[hit_sib].meta));
                    uint8_t src_lop = (hit_m >= 0) ? st.mem[hit_m].load_op : sib_meta_lop(st.sib_mem[hit_sib].meta);
                    bool need_zext32 = (src_lop == 0u && op == IR_MOV_RM32);
                    if (!need_zext32 && canon(o.r1) == vr) {
                        ops[i].op = IR_NOP;
                        chg = true;
                        continue;
                    }
                    o.op  = need_zext32 ? IR_MOV_RR32 : IR_MOV_RR64;
                    o.r2  = vr;
                    o.aux = 0u;
                    o.imm = 0ULL;
                    ops[i] = o;
                    clobber_reg(o.r1);
                    if (!need_zext32) {
                        uint8_t vr2 = canon(vr);
                        if (vr2 != o.r1) set_copy(o.r1, vr2);
                    }
                    if ((p_op & SP_ZEXT32) != 0u) reg_zext32_m |= (uint16_t)(1u << o.r1);
                    if (op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16 ||
                        op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16) {
                        reg_sext32_m |= (uint16_t)(1u << o.r1);
                    }
                    chg = true;
                    continue;
                }
                if (o_dirty) ops[i] = o;
                uint8_t rec_base = cb;
                if (o.r1 == cb) {
                    rec_base = 255u;
                    uint16_t cm = copy_valid_m & (uint16_t)~(1u << o.r1);
                    while (cm) { int k = __ffs((uint32_t)cm) - 1; cm &= (uint16_t)(cm - 1u); if (get_copy((uint8_t)k) == cb) { rec_base = (uint8_t)k; break; } }
                }
                uint8_t rec_sb = psib.base_reg, rec_si = psib.idx_reg;
                if (has_psib) {
                    if (o.r1 == rec_sb) {
                        rec_sb = 254u;
                        uint16_t cm = copy_valid_m & (uint16_t)~(1u << o.r1);
                        while (cm) { int k = __ffs((uint32_t)cm) - 1; cm &= (uint16_t)(cm - 1u); if (get_copy((uint8_t)k) == psib.base_reg) { rec_sb = (uint8_t)k; break; } }
                    }
                    if (o.r1 == rec_si) {
                        rec_si = 254u;
                        uint16_t cm = copy_valid_m & (uint16_t)~(1u << o.r1);
                        while (cm) { int k = __ffs((uint32_t)cm) - 1; cm &= (uint16_t)(cm - 1u); if (get_copy((uint8_t)k) == psib.idx_reg) { rec_si = (uint8_t)k; break; } }
                    }
                }
                clobber_reg(o.r1);
                if ((p_op & SP_ZEXT32) != 0u) reg_zext32_m |= (uint16_t)(1u << o.r1);
                if (op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16 ||
                    op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16) {
                    reg_sext32_m |= (uint16_t)(1u << o.r1);
                }
                if (rec_base < 16u && rec_base != o.r1) {
                    mem_insert(canon(rec_base), d, o.r1, op, lw);
                }
                if (has_psib && (rec_sb < 16u || rec_sb == 255u) && rec_si < 16u && rec_sb != o.r1 && rec_si != o.r1) {
                    int64_t tot_d = (int64_t)psib.disp + (int64_t)d;
                    if (tot_d >= -2147483648LL && tot_d <= 2147483647LL) {
                        sib_mem_insert((rec_sb < 16u) ? canon(rec_sb) : 255u, canon(rec_si), psib.sc, (int32_t)tot_d, o.r1, op, lw);
                    }
                }
                continue;
            }
        }

        // Memory Store
        if ((p_op & (SP_GP_STORE | SP_XMM_STORE)) != 0u) {
            if (o_dirty) ops[i] = o;
            if (!track_mem) continue;
            uint8_t sw = (uint8_t)((p_op >> SP_W_SHIFT) & 0xFu);
            bool sx = (p_op & SP_XMM_STORE) != 0u;
            if (o.r1 == RBP) {
                if (has_any_rbp_lea) clear_mem();
            } else if (o.r1 == RSP || o.r1 >= 16u) {
                clear_mem();
            } else {
                uint8_t cb = canon(o.r1);
                int64_t st_lo = (int64_t)(int32_t)o.imm;
                int64_t st_hi = st_lo + (int64_t)sw;
                if (mem_valid_m != 0u) {
                    uint32_t mm = mem_valid_m;
                    while (mm) {
                        int m = __ffs(mm) - 1;
                        mm &= (mm - 1u);
                        PostRaMemEntP me = st.mem[m];
                        if (me.base_reg == cb) {
                            int64_t e_lo = (int64_t)me.disp;
                            int64_t e_hi = e_lo + (int64_t)me.width;
                            if (e_hi <= st_lo || st_hi <= e_lo) continue;
                            mem_valid_m &= (uint8_t)~(1u << m);
                        } else {
                            bool no_alias = allow_strict_alias &&
                                ((sw == 2u && (me.width == 4u || me.width == 8u)) ||
                                 ((sw == 4u || sw == 8u) && me.width == 2u));
                            if (!no_alias) mem_valid_m &= (uint8_t)~(1u << m);
                        }
                    }
                }
                bool has_st_sib = (sib_valid_m & (uint16_t)(1u << o.r1)) != 0u;
                if (has_st_sib) {
                    PostRaSibRegP st_sib = st.reg_sib[o.r1];
                    uint8_t sb = (st_sib.base_reg < 16u) ? canon(st_sib.base_reg) : st_sib.base_reg;
                    uint8_t si = canon(st_sib.idx_reg);
                    int64_t s_lo = (int64_t)st_sib.disp + st_lo;
                    int64_t s_hi = s_lo + (int64_t)sw;
                    if (sib_mem_valid_m != 0u) {
                        uint32_t mm = sib_mem_valid_m;
                        while (mm) {
                            int m = __ffs(mm) - 1;
                            mm &= (mm - 1u);
                            PostRaSibMemEntP me = st.sib_mem[m];
                            uint32_t meta = me.meta;
                            if (sib_meta_base(meta) == sb && sib_meta_idx(meta) == si && sib_meta_sc(meta) == st_sib.sc) {
                                int64_t e_lo = (int64_t)me.disp;
                                int64_t e_hi = e_lo + (int64_t)sib_meta_w(meta);
                                if (e_hi <= s_lo || s_hi <= e_lo) continue;
                                sib_mem_valid_m &= (uint8_t)~(1u << m);
                            } else {
                                sib_mem_valid_m &= (uint8_t)~(1u << m);
                            }
                        }
                    }
                    if (!sx && (sw == 8u || sw == 4u) && o.r2 < 16u && o.r2 != RSP &&
                        s_lo >= -2147483648LL && s_lo <= 2147483647LL) {
                        sib_mem_insert(sb, si, st_sib.sc, (int32_t)s_lo, canon(o.r2), 0u, sw);
                    }
                } else {
                    sib_mem_valid_m = 0u;
                }
                if (!sx && (sw == 8u || sw == 4u) && o.r2 < 16u && o.r2 != RSP) {
                    mem_insert(cb, (int32_t)st_lo, canon(o.r2), 0u, sw);
                }
            }
            continue;
        }

        // Redundant CMP elimination
        if (op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) {
            uint8_t c1 = canon(o.r1);
            uint8_t c2 = (op == IR_CMP_RR64 || op == IR_CMP_RR32) ? canon(o.r2) : 0u;
            if (last_cmp.valid && last_cmp.op == op &&
                last_cmp.r1 == c1 && last_cmp.r2 == c2 && last_cmp.imm == o.imm) {
                ops[i].op = IR_NOP;
                chg = true;
                continue;
            }
            if (o_dirty) ops[i] = o;
            last_cmp = {o.imm, op, c1, c2, 1u};
            continue;
        }

        if (o_dirty) ops[i] = o;

        // Generic instruction
        SelOpEff ef = sel_op_effects_fast(o);
        if ((ef.fl & 1u) != 0u) last_cmp.valid = 0u;
        uint16_t gd = ef.gd;
        while (gd) {
            int r = __ffs((uint32_t)gd) - 1;
            gd &= (uint16_t)(gd - 1u);
            clobber_reg((uint8_t)r);
        }
        if ((op == IR_XOR_RR32 || op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
            uint16_t rbit = (uint16_t)(1u << o.r1);
            reg_cvalid_m |= rbit;
            st.reg_cval[o.r1] = 0ULL;
            reg_zext32_m |= rbit;
            reg_sext32_m |= rbit;
        } else if (o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && ef.gd == (uint16_t)(1u << o.r1)) {
            uint16_t rbit = (uint16_t)(1u << o.r1);
            if (is_zext32_fast(o)) reg_zext32_m |= rbit;
            if (is_nonneg_zext32_producer(o) || op == IR_MOVSXD_RM ||
                op == IR_MOVSX_RR8 || op == IR_MOVSX_RM8 || op == IR_MOVSX_RR16 || op == IR_MOVSX_RM16) {
                reg_sext32_m |= rbit;
            }
        }
    }
    return chg;
}

__device__ __noinline__ bool post_ra_load_cse_warp_fast(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmemFast& sm,
    bool allow_non_rbp_mem_opt, bool allow_rbp_local_opt, bool allow_strict_alias, bool has_any_rbp_lea, bool has_comp_goto,
    PostCfgLargeSlot* cfg_slot = nullptr, uint32_t cfg_num_bbs = 0u)
{
    if (has_comp_goto || n < 6u || n > 16384u) return false;

    if (n <= MAX_POST_RA_COMPACT) {
        for (uint32_t i = lane; i < n; i += 32u) sm.small.idx_map[i] = 0u;
        __syncwarp();
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t t = (uint32_t)ops[i].imm;
                if (t < n) {
                    uint32_t* wptr = (uint32_t*)((uintptr_t)&sm.small.idx_map[t] & ~3ULL);
                    uint32_t shift = (uint32_t)(((uintptr_t)&sm.small.idx_map[t] & 2u) * 8u);
                    atomicAdd(wptr, 1u << shift);
                }
            }
        }
        __syncwarp();
        uint32_t chg_u = 0u;
        if (lane == 0u) {
            if (post_ra_cse_run_range_fast<true>(
                    ops, n, 3u, n, sm.small.cse_small.lane0_cse, sm.small.cse_small.snaps,
                    sm.small.idx_map, allow_non_rbp_mem_opt, allow_rbp_local_opt, allow_strict_alias, has_any_rbp_lea)) {
                chg_u = 1u;
            }
        }
        bool res = (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
        if (res && cfg_slot && cfg_num_bbs > 0u) {
            for (uint32_t b = lane; b < cfg_num_bbs; b += 32u) cfg_slot->bb_dirty[b] = 1u;
            __syncwarp();
        }
        return res;
    }

    // Large path (n > 4096, use_snap == false): 16-lane EBB-parallel with streaming SMEM work-stealing!
    uint32_t scan_pos = 3u;
    uint32_t my_chg = 0u;
    while (scan_pos < n) {
        if (lane == 0u) {
            sm.cse_par.ebb_count = 0u;
            sm.cse_par.ebb_cursor = 0u;
        }
        __syncwarp();

        uint32_t open_lo = scan_pos;
        uint32_t next_scan = n;
        bool batch_full = false;
        for (uint32_t base = scan_pos; base < n; base += 32u) {
            uint32_t idx_l = base + lane;
            bool is_rst = false, is_tgt = false;
            if (idx_l < n) {
                const IrOp oi = ld_irop(ops + idx_l);
                is_rst = (c_sel_props.t[oi.op] & SP_CSE_RESET) != 0u;
                is_tgt = (oi.flags & 1u) != 0u;
            }
            uint32_t m_bnd = __ballot_sync(0xFFFFFFFFu, is_rst || is_tgt);
            uint32_t m_rst = __ballot_sync(0xFFFFFFFFu, is_rst);
            if (m_bnd == 0u) continue;
            uint32_t stop_flag = 0u;
            if (lane == 0u) {
                uint32_t cnt = sm.cse_par.ebb_count;
                while (m_bnd != 0u) {
                    int b = __ffs(m_bnd) - 1;
                    m_bnd &= (m_bnd - 1u);
                    uint32_t i = base + (uint32_t)b;
                    bool r_b = ((m_rst >> b) & 1u) != 0u;
                    if (open_lo < i) {
                        sm.cse_par.ebb_lo[cnt] = (uint16_t)open_lo;
                        sm.cse_par.ebb_hi[cnt] = (uint16_t)i;
                        cnt++;
                        if (cnt == 256u) {
                            next_scan = r_b ? (i + 1u) : i;
                            batch_full = true;
                            stop_flag = 1u;
                            break;
                        }
                    }
                    open_lo = r_b ? (i + 1u) : i;
                }
                sm.cse_par.ebb_count = cnt;
            }
            if (__shfl_sync(0xFFFFFFFFu, stop_flag, 0) != 0u) break;
        }
        if (lane == 0u && !batch_full) {
            uint32_t cnt = sm.cse_par.ebb_count;
            if (open_lo < n && cnt < 256u) {
                sm.cse_par.ebb_lo[cnt] = (uint16_t)open_lo;
                sm.cse_par.ebb_hi[cnt] = (uint16_t)n;
                sm.cse_par.ebb_count = cnt + 1u;
            }
            next_scan = n;
        }
        scan_pos = __shfl_sync(0xFFFFFFFFu, next_scan, 0);
        __syncwarp();

        uint32_t n_ebbs = sm.cse_par.ebb_count;
        // Put long EBBs (> 32 ops) at front of batch so 27 CSE workers never stall on a giant EBB at tail!
        if (lane == 0u && n_ebbs > 28u) {
            uint32_t front = 0u;
            for (uint32_t e = 0u; e < n_ebbs; e++) {
                if ((uint32_t)sm.cse_par.ebb_hi[e] - (uint32_t)sm.cse_par.ebb_lo[e] > 32u) {
                    if (e != front) {
                        uint16_t tl = sm.cse_par.ebb_lo[front], th = sm.cse_par.ebb_hi[front];
                        sm.cse_par.ebb_lo[front] = sm.cse_par.ebb_lo[e];
                        sm.cse_par.ebb_hi[front] = sm.cse_par.ebb_hi[e];
                        sm.cse_par.ebb_lo[e] = tl;
                        sm.cse_par.ebb_hi[e] = th;
                    }
                    front++;
                }
            }
        }
        __syncwarp();
        if (lane < 28u && n_ebbs > 0u) {
            while (true) {
                uint32_t e = atomicAdd(&sm.cse_par.ebb_cursor, 1u);
                if (e >= n_ebbs) break;
                uint32_t elo = (uint32_t)sm.cse_par.ebb_lo[e];
                uint32_t ehi = (uint32_t)sm.cse_par.ebb_hi[e];
                if (post_ra_cse_run_range_fast<false>(
                        ops, n, elo, ehi,
                        sm.cse_par.workers[lane], nullptr, nullptr,
                        allow_non_rbp_mem_opt, allow_rbp_local_opt, allow_strict_alias, has_any_rbp_lea)) {
                    my_chg = 1u;
                    if (cfg_slot && cfg_num_bbs > 0u) {
                        uint32_t bb = (uint32_t)post_find_bb_bsearch(cfg_slot->bb_start, cfg_num_bbs, elo);
                        while (bb < cfg_num_bbs && cfg_slot->bb_start[bb] < ehi) {
                            cfg_slot->bb_dirty[bb] = 1u;
                            bb++;
                        }
                    }
                }
            }
        }
        __syncwarp();
    }
    return (__any_sync(0xFFFFFFFFu, my_chg != 0u) != 0);
}

__device__ __noinline__ bool post_ra_dse_rbp_stores_warp_fast(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmemFast& sm, bool has_comp_goto)
{
    if (has_comp_goto || n < 6u || n > MAX_POST_RA_COMPACT) return false;
    int32_t* lea_lo = sm.dse.lea_lo;
    int32_t* lea_hi = sm.dse.lea_hi;
    uint32_t n_lea = 0u;
    int32_t* rd_lo = sm.dse.rd_lo;
    int32_t* rd_hi = sm.dse.rd_hi;
    uint32_t n_rd = 0u;
    uint32_t safe_u = 1u;

    // 32-lane ballot-filtered scan (only touches ops involving RBP or asm/rep!)
    for (uint32_t base = 3u; base < n; base += 32u) {
        uint32_t idx_l = base + lane;
        bool interesting = false;
        if (idx_l < n) {
            const IrOp o = ops[idx_l];
            uint8_t op = o.op;
            if (op != IR_NOP) {
                uint16_t p = c_sel_props.t[op];
                if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                    op == IR_REP_MOVSB || op == IR_REP_STOSB ||
                    (op == IR_MOV_RR64 && o.r2 == RBP) ||
                    (op == IR_LEA && o.r2 == RBP) ||
                    (op == IR_LEA_SIB && (o.r2 == RBP || (uint8_t)(o.aux & 0xFFu) == RBP)) ||
                    ((op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR || op == IR_XCHG_MR) && o.r1 == RBP) ||
                    ((p & (SP_GP_LOAD | SP_XMM_LOAD)) != 0u && o.r2 == RBP)) {
                    interesting = true;
                }
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, interesting);
        if (m == 0u) continue;
        if (lane == 0u) {
            while (m != 0u) {
                int b = __ffs(m) - 1;
                m &= (m - 1u);
                const IrOp o = ops[base + (uint32_t)b];
                uint8_t op = o.op;
                if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                    op == IR_REP_MOVSB || op == IR_REP_STOSB ||
                    (op == IR_MOV_RR64 && o.r2 == RBP) ||
                    (op == IR_LEA_SIB && (o.r2 == RBP || (uint8_t)(o.aux & 0xFFu) == RBP)) ||
                    ((op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR || op == IR_XCHG_MR) && o.r1 == RBP)) {
                    safe_u = 0u; break;
                }
                if (op == IR_LEA && o.r2 == RBP) {
                    if (o.aux == 0u || o.aux > 0x1000000u) { safe_u = 0u; break; }
                    int32_t d = (int32_t)(int64_t)o.imm;
                    int32_t h = (int32_t)((int64_t)d + (int64_t)o.aux);
                    bool dup = false;
                    for (uint32_t k = 0u; k < n_lea; k++) {
                        if (lea_lo[k] == d && lea_hi[k] == h) { dup = true; break; }
                    }
                    if (!dup) {
                        if (n_lea >= 16u) { safe_u = 0u; break; }
                        lea_lo[n_lea] = d; lea_hi[n_lea] = h; n_lea++;
                    }
                    continue;
                }
                uint16_t p = c_sel_props.t[op];
                if ((p & (SP_GP_LOAD | SP_XMM_LOAD)) != 0u && o.r2 == RBP) {
                    uint8_t lw = (uint8_t)((p >> SP_W_SHIFT) & 0xFu);
                    int32_t d = (int32_t)(int64_t)o.imm;
                    int32_t h = d + (int32_t)lw;
                    if (d < 0) {
                        bool dup = false;
                        for (uint32_t k = 0u; k < n_rd; k++) {
                            if (rd_lo[k] <= d && rd_hi[k] >= h) { dup = true; break; }
                        }
                        if (!dup) {
                            if (n_rd >= 64u) { safe_u = 0u; break; }
                            rd_lo[n_rd] = d; rd_hi[n_rd] = h; n_rd++;
                        }
                    }
                }
            }
        }
        if (__shfl_sync(0xFFFFFFFFu, safe_u, 0) == 0u) return false;
    }

    // Second pass: 32-lane ballot-filtered RBP store elimination
    uint32_t chg_u = 0u;
    for (uint32_t base = 3u; base < n; base += 32u) {
        uint32_t idx_l = base + lane;
        bool is_st = false;
        if (idx_l < n) {
            const IrOp o = ops[idx_l];
            uint16_t p = c_sel_props.t[o.op];
            if ((o.flags & 0x30u) == 0u && (p & (SP_GP_STORE | SP_XMM_STORE)) != 0u &&
                o.r1 == RBP && (int32_t)(int64_t)o.imm < 0) {
                is_st = true;
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, is_st);
        if (m == 0u) continue;
        if (lane == 0u) {
            while (m != 0u) {
                int b = __ffs(m) - 1;
                m &= (m - 1u);
                uint32_t i = base + (uint32_t)b;
                IrOp& o = ops[i];
                uint8_t sw = (uint8_t)((c_sel_props.t[o.op] >> SP_W_SHIFT) & 0xFu);
                int32_t d = (int32_t)(int64_t)o.imm;
                int32_t h = d + (int32_t)sw;
                bool used = false;
                for (uint32_t k = 0u; k < n_lea; k++) {
                    if (d < lea_hi[k] && h > lea_lo[k]) { used = true; break; }
                }
                if (!used) {
                    for (uint32_t k = 0u; k < n_rd; k++) {
                        if (d < rd_hi[k] && h > rd_lo[k]) { used = true; break; }
                    }
                }
                if (!used) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                }
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

__device__ __noinline__ bool post_ra_elim_sext_index_warp_fast(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmemFast& sm, bool has_comp_goto)
{
    if (has_comp_goto || n < 8u || n > MAX_POST_RA_COMPACT) return false;
    // Find bb0_end (32-lane parallel!)
    uint32_t bb0_end = n;
    for (uint32_t base = 3u; base < n; base += 32u) {
        uint32_t idx_l = base + lane;
        bool is_end = false;
        if (idx_l < n) {
            const IrOp o = ops[idx_l];
            is_end = (o.flags & 1u) != 0u || o.op == IR_JMP || o.op == IR_JCC ||
                     o.op == IR_RET || o.op == IR_LEAVE || o.op == IR_CALL_SYM || o.op == IR_CALL_R64;
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, is_end);
        if (m != 0u) {
            bb0_end = base + (uint32_t)(__ffs(m) - 1);
            break;
        }
    }

    // Parallel scan of [bb0_end, n) for bad_use, bad_def, sext_uses!
    uint16_t my_bad_use = (uint16_t)((1u << RSP) | (1u << RBP) | (1u << RAX) | (1u << RDX));
    uint16_t my_bad_def = 0u;
    uint16_t my_sext1 = 0u; // seen >= 1
    uint16_t my_sext2 = 0u; // seen >= 2
    for (uint32_t i = bb0_end + lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        SelOpEff ef = sel_op_effects_fast(o);
        uint16_t gu = ef.gu & (uint16_t)~my_bad_use;
        while (gu) {
            int r = __ffs((uint32_t)gu) - 1;
            gu &= (uint16_t)(gu - 1u);
            if (!op_reads_lo32_only_fast(o, (uint8_t)r)) my_bad_use |= (uint16_t)(1u << r);
        }
        if (o.op == IR_MOVSXD_RR && o.r2 < 16u && (o.flags & 0x30u) == 0u) {
            uint16_t rbit = (uint16_t)(1u << o.r2);
            if (my_sext1 & rbit) my_sext2 |= rbit;
            else my_sext1 |= rbit;
        }
        uint16_t gd = ef.gd & (uint16_t)~(my_bad_def | my_bad_use);
        while (gd) {
            int r = __ffs((uint32_t)gd) - 1;
            gd &= (uint16_t)(gd - 1u);
            bool ok_def = ((o.flags & 0x30u) == 0u) && (
                is_nonneg_zext32_producer(o) ||
                o.op == IR_MOVSXD_RR || o.op == IR_MOVSXD_RM ||
                o.op == IR_MOVSX_RR8 || o.op == IR_MOVSX_RM8 ||
                o.op == IR_MOVSX_RR16 || o.op == IR_MOVSX_RM16 ||
                (o.op == IR_MOV_RI64 && (int64_t)(int32_t)(uint32_t)o.imm == (int64_t)o.imm) ||
                (o.op == IR_MOV_RR32 && o.r1 == (uint8_t)r) ||
                (o.op == IR_MOV_RM32 && o.r1 == (uint8_t)r));
            if (!ok_def) my_bad_def |= (uint16_t)(1u << r);
        }
    }
    // Warp-reduce bad_use, bad_def, and >=2 sext_uses
    uint32_t bu = my_bad_use, bd = my_bad_def, s1 = my_sext1, s2 = my_sext2;
    for (int off = 16; off > 0; off >>= 1) {
        bu |= __shfl_xor_sync(0xFFFFFFFFu, bu, off);
        bd |= __shfl_xor_sync(0xFFFFFFFFu, bd, off);
        uint32_t o_s1 = __shfl_xor_sync(0xFFFFFFFFu, s1, off);
        uint32_t o_s2 = __shfl_xor_sync(0xFFFFFFFFu, s2, off);
        s2 |= o_s2 | (s1 & o_s1);
        s1 |= o_s1;
    }

    // Small serial scan of [3, bb0_end) + BFS on lane 0
    uint32_t ok_mask_u = 0u;
    if (lane == 0u) {
        uint16_t bad_use_m = (uint16_t)bu;
        uint16_t bad_def_m = (uint16_t)bd;
        uint16_t seen_def_m = 0u;
        uint16_t s1_m = (uint16_t)s1;
        uint16_t s2_m = (uint16_t)s2;

        for (uint32_t i = 3u; i < bb0_end; i++) {
            const IrOp o = ops[i];
            if (o.op == IR_NOP) continue;
            SelOpEff ef = sel_op_effects_fast(o);
            uint16_t gu = ef.gu & (uint16_t)~bad_use_m;
            while (gu) {
                int r = __ffs((uint32_t)gu) - 1;
                gu &= (uint16_t)(gu - 1u);
                if (!op_reads_lo32_only_fast(o, (uint8_t)r)) {
                    if ((seen_def_m & (uint16_t)(1u << r)) != 0u) bad_use_m |= (uint16_t)(1u << r);
                }
            }
            if (o.op == IR_MOVSXD_RR && o.r2 < 16u && (o.flags & 0x30u) == 0u) {
                uint16_t rbit = (uint16_t)(1u << o.r2);
                if ((bad_use_m & rbit) == 0u) {
                    if ((seen_def_m & rbit) == 0u) bad_use_m |= rbit;
                    else {
                        if (s1_m & rbit) s2_m |= rbit;
                        else s1_m |= rbit;
                    }
                }
            }
            uint16_t gd = ef.gd;
            while (gd) {
                int r = __ffs((uint32_t)gd) - 1;
                gd &= (uint16_t)(gd - 1u);
                uint16_t rbit = (uint16_t)(1u << r);
                seen_def_m |= rbit;
                if ((bad_def_m | bad_use_m) & rbit) continue;
                bool ok_def = ((o.flags & 0x30u) == 0u) && (
                    is_nonneg_zext32_producer(o) ||
                    o.op == IR_MOVSXD_RR || o.op == IR_MOVSXD_RM ||
                    o.op == IR_MOVSX_RR8 || o.op == IR_MOVSX_RM8 ||
                    o.op == IR_MOVSX_RR16 || o.op == IR_MOVSX_RM16 ||
                    (o.op == IR_MOV_RI64 && (int64_t)(int32_t)(uint32_t)o.imm == (int64_t)o.imm) ||
                    (o.op == IR_MOV_RR32 && o.r1 == (uint8_t)r) ||
                    (o.op == IR_MOV_RM32 && o.r1 == (uint8_t)r));
                if (!ok_def) bad_def_m |= rbit;
            }
        }

        uint16_t cand_mask = s2_m & (uint16_t)~(bad_use_m | bad_def_m);
        if (cand_mask != 0u) {
            uint16_t ok_mask = 0u;
            uint16_t cm = cand_mask;
            while (cm) {
                int r = __ffs((uint32_t)cm) - 1;
                cm &= (uint16_t)(cm - 1u);
                uint16_t rbit = (uint16_t)(1u << r);
                for (uint32_t k = 0u; k < n; k++) sm.small.idx_map[k] = 0u;
                uint16_t q[128];
                uint32_t qh = 0u, qt = 0u;
                bool safe = true;
                q[qt++] = 3u;
                sm.small.idx_map[3u] = 1u;
                while (qh < qt && safe) {
                    uint32_t k = q[qh++];
                    while (k < n) {
                        const IrOp o = ops[k];
                        if (o.op == IR_NOP) { k++; continue; }
                        if (o.op == IR_MOVSXD_RR && o.r2 == (uint8_t)r) { safe = false; break; }
                        SelOpEff ef = sel_op_effects_fast(o);
                        if ((ef.gd & rbit) != 0u) break;
                        if (o.op == IR_RET || o.op == IR_LEAVE || o.op == IR_UD2) break;
                        if (o.op == IR_JMP) {
                            uint32_t t = (uint32_t)o.imm;
                            if (t < n && !sm.small.idx_map[t]) {
                                if (qt >= 128u) { safe = false; break; }
                                sm.small.idx_map[t] = 1u; q[qt++] = (uint16_t)t;
                            }
                            break;
                        }
                        if (o.op == IR_JCC) {
                            uint32_t t = (uint32_t)o.imm;
                            if (t < n && !sm.small.idx_map[t]) {
                                if (qt >= 128u) { safe = false; break; }
                                sm.small.idx_map[t] = 1u; q[qt++] = (uint16_t)t;
                            }
                        }
                        k++;
                        if (k < n && sm.small.idx_map[k]) break;
                        if (k < n) sm.small.idx_map[k] = 1u;
                    }
                }
                if (safe) ok_mask |= rbit;
            }
            ok_mask_u = ok_mask;
        }
    }
    ok_mask_u = __shfl_sync(0xFFFFFFFFu, ok_mask_u, 0);
    if (ok_mask_u == 0u) return false;

    // 32-lane parallel rewrite!
    uint32_t my_chg = 0u;
    for (uint32_t i = 3u + lane; i < n; i += 32u) {
        IrOp& o = ops[i];
        if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
        if (o.op == IR_MOV_RR32 && o.r1 < 16u && (ok_mask_u & (1u << o.r1)) != 0u) {
            o.op = IR_MOVSXD_RR;
            my_chg = 1u;
        } else if (o.op == IR_MOV_RM32 && o.r1 < 16u && (ok_mask_u & (1u << o.r1)) != 0u) {
            o.op = IR_MOVSXD_RM;
            my_chg = 1u;
        } else if (o.op == IR_MOVSXD_RR && o.r2 < 16u && (ok_mask_u & (1u << o.r2)) != 0u) {
            if (o.r1 == o.r2) o.op = IR_NOP;
            else o.op = IR_MOV_RR64;
            my_chg = 1u;
        }
    }
    return (__any_sync(0xFFFFFFFFu, my_chg != 0u) != 0);
}

__device__ __noinline__ bool post_ra_cfg_finish_warp_fast(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmemFast& sm, bool has_comp_goto)
{
    if (has_comp_goto) return false;
    // 65536-bit SMEM target bitmap covers ALL functions up to n <= 65536 with ZERO global atomics!
    const bool use_bitmap = (n <= 65536u);

    bool any_chg = false;
    const uint32_t max_iters = (n <= MAX_POST_RA_COMPACT) ? 3u : 2u;
    for (uint32_t iter = 0u; iter < max_iters; iter++) {
        uint32_t changed_u = 0u;
        uint32_t step34_chg_u = 0u;

        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp oi = ld_irop(ops + i);
            uint8_t op = oi.op;
            if (op != IR_JMP && op != IR_JCC) continue;
            uint32_t orig_t = (uint32_t)oi.imm;
            uint32_t t = post_ra_next_live(ops, n, orig_t);
            for (int hop = 0; hop < 6; hop++) {
                if (t < n && ops[t].op == IR_JMP) {
                    uint32_t t2 = post_ra_next_live(ops, n, (uint32_t)ops[t].imm);
                    if (t2 < n && t2 != t && t2 != i) { t = t2; continue; }
                }
                break;
            }
            if (t < n && t != orig_t) {
                ops[i].imm = (uint64_t)t;
                changed_u = 1u;
            }
        }
        __syncwarp();

        auto mark_targets_parallel = [&]() {
            if (use_bitmap) {
                uint32_t words = (n + 31u) >> 5;
                for (uint32_t w = lane; w < words; w += 32u) sm.cfg_tgt_any[w] = 0u;
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    const IrOp oi = ld_irop(ops + i);
                    if (oi.op == IR_JMP || oi.op == IR_JCC) {
                        uint32_t t = post_ra_next_live(ops, n, (uint32_t)oi.imm);
                        if (t < n) atomicOr(&sm.cfg_tgt_any[t >> 5], 1u << (t & 31u));
                    }
                }
            }
            __syncwarp();
        };

        mark_targets_parallel();
        auto is_targeted = [&](uint32_t idx) -> bool {
            return (sm.cfg_tgt_any[idx >> 5] & (1u << (idx & 31u))) != 0u;
        };

        // 3. 32-lane PARALLEL JCC-over-JMP inversion (all JCCs are disjoint!)
        for (uint32_t i = lane; i < n; i += 32u) {
            if (ops[i].op != IR_JCC) continue;
            uint32_t j = post_ra_next_live(ops, n, i + 1u);
            if (j < n && ops[j].op == IR_JMP) {
                uint32_t after_j = post_ra_next_live(ops, n, j + 1u);
                uint32_t over_t  = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                if (over_t == after_j && after_j < n) {
                    uint32_t real_tgt = (uint32_t)ops[j].imm;
                    ops[i].r1  = (uint8_t)(ops[i].r1 ^ 1u);
                    ops[i].imm = (uint64_t)real_tgt;
                    if (!is_targeted(j)) ops[j].op = IR_NOP;
                    changed_u = 1u;
                    step34_chg_u = 1u;
                }
            }
        }
        __syncwarp();

        // 4. 32-lane PARALLEL fallthrough jump elimination
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t after_i  = post_ra_next_live(ops, n, i + 1u);
                uint32_t tgt_live = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                if (tgt_live == after_i && after_i < n) {
                    ops[i].op = IR_NOP;
                    changed_u = 1u;
                    step34_chg_u = 1u;
                }
            }
        }
        __syncwarp();

        if (__any_sync(0xFFFFFFFFu, step34_chg_u != 0u) != 0) {
            mark_targets_parallel();
        }

        // 5. 32-lane PARALLEL untargeted dead tail pruning (idempotent NOP writes!)
        for (uint32_t i = 3u + lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_RET || op == IR_UD2) {
                uint32_t k = i + 1u;
                while (k < n) {
                    if (ops[k].op == IR_NOP) { k++; continue; }
                    if (is_targeted(k)) break;
                    ops[k].op = IR_NOP;
                    changed_u = 1u;
                    k++;
                }
            }
        }
        __syncwarp();

        if (__any_sync(0xFFFFFFFFu, changed_u != 0u) == 0) break;
        any_chg = true;
    }
    return any_chg;
}

__global__ __launch_bounds__(BLOCK_THREADS, 1) void k_ir_opt_post_ra_finish_fast(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    PostCfgLargeSlot* __restrict__ d_cfg_pool,
    uint32_t* __restrict__ d_cfg_masks,
    PostProfRec* __restrict__ d_prof = nullptr,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    __shared__ PostRaWarpSmemFast s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    PostRaWarpSmemFast& sm = s_smem[wid_blk];
    unsigned long long warp_t0 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
    uint32_t warp_jobs = 0u;

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(d_work_cursor, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        uint32_t cfl = env.compile_flags;
        if (cf_opt_level(cfl) < 2u || (cfl & CF_SYNTAX_ONLY) != 0u) continue;

        IrFuncMeta fm = d_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 4u || n > 65536u) continue;
        uint32_t orig_n = n;
        IrOp* ops = d_ir_arena + fm.ir_off;

        unsigned long long pt0 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        if (d_prof && lane == 0u) {
            warp_jobs++;
            atomicAdd(&d_prof->n_run, 1u);
            if (n > MAX_POST_RA_COMPACT) atomicAdd(&d_prof->n_gt4k, 1u);
            atomicMax(&d_prof->max_ir_len, n);
        }

        // Single 32-lane parallel scan for all pre-checks & skip guards!
        uint32_t my_asm = 0u, my_cg = 0u, my_br = 0u, my_nop = 0u, my_rlea = 0u;
        uint32_t my_lsib = 0u, my_rbp_st = 0u, my_movsxd = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp oi = ops[i];
            uint8_t op = oi.op;
            if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) my_asm = 1u;
            else if ((op == IR_LEA && oi.r2 == 255u) || (op == IR_CALL_R64 && oi.r2 == 1u)) my_cg = 1u;
            else if (op == IR_JMP || op == IR_JCC) my_br = 1u;
            else if (op == IR_NOP) my_nop = 1u;
            else if (op == IR_LEA && oi.r2 == RBP) my_rlea = 1u;
            else if (op == IR_LEA_SIB) my_lsib = 1u;
            else if (op == IR_MOVSXD_RR && i >= 3u) my_movsxd++;
            else if ((c_sel_props.t[op] & (SP_GP_STORE | SP_XMM_STORE)) != 0u && oi.r1 == RBP && (int32_t)(int64_t)oi.imm < 0) my_rbp_st = 1u;
        }
        if (__any_sync(0xFFFFFFFFu, my_asm != 0u) != 0) continue;
        bool has_comp_goto    = (__any_sync(0xFFFFFFFFu, my_cg != 0u) != 0);
        bool has_br           = (__any_sync(0xFFFFFFFFu, my_br != 0u) != 0);
        bool has_nop          = (__any_sync(0xFFFFFFFFu, my_nop != 0u) != 0);
        bool has_any_rbp_lea  = (__any_sync(0xFFFFFFFFu, my_rlea != 0u) != 0);
        bool has_lea_sib      = (__any_sync(0xFFFFFFFFu, my_lsib != 0u) != 0);
        bool has_rbp_st       = (__any_sync(0xFFFFFFFFu, my_rbp_st != 0u) != 0);
        uint32_t movsxd_tot   = my_movsxd;
        for (int off = 16; off > 0; off >>= 1) movsxd_tot += __shfl_xor_sync(0xFFFFFFFFu, movsxd_tot, off);

        bool allow_strict          = ((cfl & CF_NO_STRICT_ALIASING) == 0u);
        bool allow_non_rbp_mem_opt = (ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[0].aux == 0x5A01u);
        bool allow_rbp_local_opt   = allow_non_rbp_mem_opt || (ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[0].aux == 0x5A02u);
        if (lane == 0u && ops[0].op == IR_PUSH && ops[0].r1 == RBP && (ops[0].aux == 0x5A01u || ops[0].aux == 0x5A02u)) {
            ops[0].aux = 0u;
        }
        __syncwarp();

        if (has_br || has_comp_goto) {
            refresh_branch_targets(ops, n, lane);
        } else {
            for (uint32_t i = lane; i < n; i += 32u) ops[i].flags &= 0x30u;
            __syncwarp();
        }
        unsigned long long pt1 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        bool dse_rbp_chg = has_rbp_st ? post_ra_dse_rbp_stores_warp_fast(ops, n, lane, sm, has_comp_goto) : false;
        unsigned long long pt2 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        bool sext_chg = (movsxd_tot >= 2u) ? post_ra_elim_sext_index_warp_fast(ops, n, lane, sm, has_comp_goto) : false;
        unsigned long long pt3 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        int cfg_slot_idx = -1;
        uint32_t cfg_num_bbs = 0u;
        bool will_run_cse = !has_comp_goto && n >= 6u && n <= 16384u;
        // For huge functions running CSE, run 1 pass before CSE + 2 passes after CSE (3 total passes, 1 less 47-iter liveness!)
        int p1_passes = (will_run_cse && n > 4096u) ? 1 : 0;
        bool p1_chg = post_ra_peephole_warp_fast(ops, n, lane, sm, d_cfg_pool, d_cfg_masks,
                                                 cfg_slot_idx, cfg_num_bbs, will_run_cse, p1_passes, d_prof);
        bool peep_chg = p1_chg || sext_chg || dse_rbp_chg;
        unsigned long long pt4 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        // Note: peephole can create LEA_SIB via Rule 4a4 (ADD_RI64+SHL or ADD_RR64)!
        bool sib_chg = (has_lea_sib || peep_chg)
            ? post_ra_hoist_repeated_sib_loads_warp(ops, n, lane, allow_non_rbp_mem_opt, allow_rbp_local_opt, has_comp_goto)
            : false;
        if (sib_chg && cfg_slot_idx >= 0) {
            PostCfgLargeSlot& ls = d_cfg_pool[cfg_slot_idx];
            for (uint32_t b = lane; b < cfg_num_bbs; b += 32u) ls.bb_dirty[b] = 1u;
            __syncwarp();
        }
        unsigned long long pt5 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        PostCfgLargeSlot* kept_slot = (cfg_slot_idx >= 0) ? &d_cfg_pool[cfg_slot_idx] : nullptr;
        bool cse_chg = post_ra_load_cse_warp_fast(ops, n, lane, sm, allow_non_rbp_mem_opt, allow_rbp_local_opt,
                                                  allow_strict, has_any_rbp_lea, has_comp_goto, kept_slot, cfg_num_bbs);
        unsigned long long pt6 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        if (sib_chg || cse_chg || (p1_passes == 1 && p1_chg)) {
            int p2_passes = (sib_chg || cse_chg) ? 0 : 1;
            peep_chg = post_ra_peephole_warp_fast(ops, n, lane, sm, d_cfg_pool, d_cfg_masks,
                                                  cfg_slot_idx, cfg_num_bbs, false, p2_passes, d_prof) || peep_chg;
        } else if (cfg_slot_idx >= 0) {
            __syncwarp();
            if (lane == 0u) {
                atomicAnd(&d_cfg_masks[cfg_slot_idx >> 5], ~(1u << (cfg_slot_idx & 31)));
            }
            __syncwarp();
            cfg_slot_idx = -1;
        }
        unsigned long long pt7 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;
        peep_chg = peep_chg || sib_chg || cse_chg;

        bool cfg_chg = (has_br && !has_comp_goto) ? post_ra_cfg_finish_warp_fast(ops, n, lane, sm, false) : false;
        unsigned long long pt8 = (d_prof && lane == 0u) ? (unsigned long long)clock64() : 0ULL;

        bool compacted = false;
        if ((peep_chg || cfg_chg || has_nop) && n <= MAX_POST_RA_COMPACT) {
            uint32_t out_p = 0u;
            uint32_t exc_mask = (1u << lane) - 1u;
            for (uint32_t base = 0u; base < n; base += 32u) {
                uint32_t i = base + lane;
                bool live = (i < n) && (ops[i].op != IR_NOP);
                uint32_t m = __ballot_sync(0xFFFFFFFFu, live);
                if (i < n) sm.small.idx_map[i] = (uint16_t)(out_p + (uint32_t)__popc(m & exc_mask));
                out_p += (uint32_t)__popc(m);
            }
            if (lane == 0u) sm.small.idx_map[n] = (uint16_t)out_p;
            __syncwarp();
            uint32_t new_n = out_p;

            if (new_n >= 3u && new_n < n) {
                if (has_br || has_comp_goto) {
                    for (uint32_t i = lane; i < n; i += 32u) {
                        uint8_t op = ops[i].op;
                        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && ops[i].r2 == 255u)) {
                            uint32_t old_t = (uint32_t)ops[i].imm;
                            uint32_t nt = (old_t <= n) ? (uint32_t)sm.small.idx_map[old_t] : new_n;
                            if (nt >= new_n) nt = new_n - 1u;
                            ops[i].imm = (uint64_t)nt;
                        }
                    }
                    __syncwarp();
                }

                // Chunk-buffered 32-lane parallel in-place compaction (`sm.small.idx_map[i] <= i` always!)
                if (lane == 0u) {
                    uint32_t w = 0u;
                    for (uint32_t i = 0u; i < n; i++) {
                        if (ops[i].op != IR_NOP) {
                            if (w != i) ops[w] = ops[i];
                            w++;
                        }
                    }
                    d_meta[jid].ir_len = new_n;
                }
                __syncwarp();
                if (d_ir_loc) {
                    arch_d::ir_loc_compact_inplace(d_ir_loc + fm.ir_off, n, new_n, sm.small.idx_map, lane);
                }
                n = new_n;
                compacted = true;
            }
        }

        if ((cfg_chg || compacted) && (has_br || has_comp_goto)) {
            refresh_branch_targets(ops, n, lane);
        }
        if (d_prof && lane == 0u) {
            unsigned long long pt9 = (unsigned long long)clock64();
            unsigned long long d[9] = {pt1-pt0, pt2-pt1, pt3-pt2, pt4-pt3, pt5-pt4, pt6-pt5, pt7-pt6, pt8-pt7, pt9-pt8};
            for (int k = 0; k < 9; k++) atomicAdd(&d_prof->sum_clk[k], d[k]);
            unsigned long long tot = pt9 - pt0;
            atomicAdd(&d_prof->sum_clk[9], tot);
            unsigned long long prev = atomicMax(&d_prof->max_func_clk, tot);
            if (tot > prev) {
                d_prof->max_func_ir_len = orig_n;
                for (int k = 0; k < 9; k++) d_prof->max_sub_clk[k] = d[k];
            }
        }
    }
    if (d_prof && lane == 0u) {
        unsigned long long wt = (unsigned long long)clock64() - warp_t0;
        unsigned long long prev = atomicMax(&d_prof->max_warp_clk, wt);
        if (wt > prev) d_prof->max_warp_jobs = warp_jobs;
    }
}

__global__ void k_sync_icf_dups_post_ra(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    uint32_t num_jobs,
    IrFuncMeta* __restrict__ d_meta)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;
    if (!(d_jobs[jid].func_flags & 512u)) return;
    uint32_t c = d_icf_canon[jid];
    if (c < num_jobs) {
        d_meta[jid] = d_meta[c];
    }
}

} // namespace

namespace arch_d {

void launch_ir_opt_cmov_select(
    uint32_t warp_blocks,
    const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    const TuEnv* d_envs,
    uint32_t num_jobs,
    IrOp* d_ir_arena,
    uint32_t* d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* d_meta,
    DevBuf& scratch_buf,
    uint32_t* d_ir_loc)
{
    if (num_jobs == 0u) return;

    uint32_t sm_cnt = (uint32_t)gpu_dev_info().sm_count;
    uint32_t max_work_warps = sm_cnt * WARPS_PER_BLOCK;
    if (max_work_warps < 32u) max_work_warps = 32u;
    uint32_t active_warps = (num_jobs < max_work_warps) ? num_jobs : max_work_warps;
    if (active_warps < 1u) active_warps = 1u;
    uint32_t work_blocks = (active_warps + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    if (warp_blocks > 0u && work_blocks > warp_blocks) work_blocks = warp_blocks;
    if (work_blocks < 1u) work_blocks = 1u;

    auto align16 = [](size_t x) -> size_t { return (x + 15ULL) & ~15ULL; };
    size_t off_ctrl = 0ULL;
    size_t off_wscr = align16(off_ctrl + 16ULL * sizeof(uint32_t));
    size_t total_sz = align16(off_wscr + (size_t)(work_blocks * WARPS_PER_BLOCK) * sizeof(CmovWorkerScratch));

    uint8_t* base          = scratch_buf.ensure<uint8_t>(total_sz);
    uint32_t* d_ctrl       = reinterpret_cast<uint32_t*>(base + off_ctrl);
    CmovWorkerScratch* d_w = reinterpret_cast<CmovWorkerScratch*>(base + off_wscr);

    CUDA_CHECK(cudaMemsetAsync(d_ctrl, 0, sizeof(uint32_t)));

    const bool use_fast = (std::getenv("GPUCC_NO_O3_FAST") == nullptr);
    static std::once_flag s_cmov_once;
    std::call_once(s_cmov_once, []() {
        gpu_prefer_max_l1(k_ir_opt_cmov_select);
        gpu_prefer_max_l1(k_ir_opt_cmov_select_fast);
    });

    bool prof = (std::getenv("GPUCC_TRACE_POST") != nullptr);
    static CmovProfRec* s_d_cprof = nullptr;
    if (prof) {
        if (!s_d_cprof) CUDA_CHECK(cudaMalloc(&s_d_cprof, sizeof(CmovProfRec)));
        CUDA_CHECK(cudaMemsetAsync(s_d_cprof, 0, sizeof(CmovProfRec)));
    }
    if (use_fast) {
        k_ir_opt_cmov_select_fast<<<work_blocks, BLOCK_THREADS>>>(
            d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl,
            d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_w, prof ? s_d_cprof : nullptr, d_ir_loc);
    } else {
        k_ir_opt_cmov_select<<<work_blocks, BLOCK_THREADS>>>(
            d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl,
            d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_w, prof ? s_d_cprof : nullptr, d_ir_loc);
    }
    if (prof) {
        CmovProfRec h{};
        CUDA_CHECK(cudaMemcpy(&h, s_d_cprof, sizeof(CmovProfRec), cudaMemcpyDeviceToHost));
        double tot = (double)(h.sum_clk[0]+h.sum_clk[1]+h.sum_clk[2]+h.sum_clk[3]+h.sum_clk[4]+h.sum_clk[5]);
        if (tot < 1.0) tot = 1.0;
        fprintf(stderr,
            "[CMOV_PROF] jobs=%u blks=%u ent=%u cand=%u chg=%u max_warp=%.2fM max_fn=%.2fM(n=%u) "
            "pct[pre=%.1f%% cfg=%.1f%% sc=%.1f%% rbp=%.1f%% rew=%.1f%% wb=%.1f%%]\n",
            num_jobs, work_blocks, h.n_entered, h.n_cands, h.n_changed,
            h.max_warp_clk / 1e6, h.max_func_clk / 1e6, h.max_ir_len,
            100.0*h.sum_clk[0]/tot, 100.0*h.sum_clk[1]/tot, 100.0*h.sum_clk[2]/tot,
            100.0*h.sum_clk[3]/tot, 100.0*h.sum_clk[4]/tot, 100.0*h.sum_clk[5]/tot);
        fflush(stderr);
    }
}

void launch_ir_opt_post_ra_finish(
    uint32_t warp_blocks,
    const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    const TuEnv* d_envs,
    uint32_t num_jobs,
    IrOp* d_ir_arena,
    IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon,
    uint32_t* d_ir_loc)
{
    if (num_jobs == 0u) return;

    const bool use_fast = (std::getenv("GPUCC_NO_O3_FAST") == nullptr);
    bool prof = (std::getenv("GPUCC_TRACE_POST") != nullptr);
    static PostProfRec* s_d_prof = nullptr;
    if (prof) {
        if (!s_d_prof) CUDA_CHECK(cudaMalloc(&s_d_prof, sizeof(PostProfRec)));
        CUDA_CHECK(cudaMemsetAsync(s_d_prof, 0, sizeof(PostProfRec)));
    }

    uint32_t blocks = (num_jobs + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    if (use_fast) {
        uint32_t sm_cnt = (uint32_t)gpu_dev_info().sm_count;
        // 1 block/SM (4 warps/SM = 328 warps on RTX 3090): 90 KB L1 cache + 2x L0 I-cache & issue slots for mega-fns!
        uint32_t max_blocks = (sm_cnt > 0u) ? sm_cnt : 82u;
        if (blocks > max_blocks) blocks = max_blocks;
        if (warp_blocks > 0u && blocks > warp_blocks) blocks = warp_blocks;
        if (blocks < 1u) blocks = 1u;

        static uint32_t* s_d_post_cursor = nullptr;
        static PostCfgLargeSlot* s_d_cfg_pool = nullptr;
        static uint32_t* s_d_cfg_masks = nullptr;
        if (!s_d_post_cursor) CUDA_CHECK(cudaMalloc(&s_d_post_cursor, sizeof(uint32_t)));
        if (!s_d_cfg_pool)    CUDA_CHECK(cudaMalloc(&s_d_cfg_pool, sizeof(PostCfgLargeSlot) * NUM_LARGE_CFG_SLOTS));
        if (!s_d_cfg_masks)   CUDA_CHECK(cudaMalloc(&s_d_cfg_masks, sizeof(uint32_t) * CFG_MASK_WORDS));
        CUDA_CHECK(cudaMemsetAsync(s_d_post_cursor, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemsetAsync(s_d_cfg_masks, 0, sizeof(uint32_t) * CFG_MASK_WORDS));

        static std::once_flag s_postra_fast_once;
        std::call_once(s_postra_fast_once, []() {
            if (gpu_dev_info().cc_major >= 7) {
                cudaFuncSetAttribute(k_ir_opt_post_ra_finish_fast, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
            }
        });
        k_ir_opt_post_ra_finish_fast<<<blocks, BLOCK_THREADS>>>(
            d_jobs, d_sorted_job_idx, d_envs, num_jobs, s_d_post_cursor,
            d_ir_arena, d_meta, s_d_cfg_pool, s_d_cfg_masks, prof ? s_d_prof : nullptr, d_ir_loc);
    } else {
        if (warp_blocks > 0u && blocks > warp_blocks) blocks = warp_blocks;
        if (blocks < 1u) blocks = 1u;

        static std::once_flag s_postra_once;
        std::call_once(s_postra_once, []() {
            if (gpu_dev_info().cc_major >= 7) {
                cudaFuncSetAttribute(k_ir_opt_post_ra_finish, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        });
        k_ir_opt_post_ra_finish<<<blocks, BLOCK_THREADS>>>(
            d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ir_arena, d_meta, prof ? s_d_prof : nullptr, d_ir_loc);
    }
    if (prof) {
        PostProfRec h{};
        CUDA_CHECK(cudaMemcpy(&h, s_d_prof, sizeof(PostProfRec), cudaMemcpyDeviceToHost));
        double tot = (double)(h.sum_clk[9] ? h.sum_clk[9] : 1ULL);
        double ptot = (double)(h.peep_sub[0] + h.peep_sub[1] + h.peep_sub[2] + h.peep_sub[3]);
        if (ptot < 1.0) ptot = 1.0;
        fprintf(stderr,
            "[POST_PROF] mode=%s jobs=%u blks=%u run=%u gt4k=%u max_n=%u max_warp=%.2fM(%uj) max_fn=%.2fM(n=%u) "
            "pct[scan=%.1f%% dse=%.1f%% sext=%.1f%% p1=%.1f%% sib=%.1f%% cse=%.1f%% p2=%.1f%% cfg=%.1f%% cmp=%.1f%%] "
            "maxfn_M[scan=%.2f dse=%.2f sext=%.2f p1=%.2f sib=%.2f cse=%.2f p2=%.2f cfg=%.2f cmp=%.2f] "
            "peep[max_bbs=%u max_bl=%u max_it=%u fb=%u pct(cfg=%.1f%% gk=%.1f%% fp=%.1f%% bb=%.1f%%)] "
            "gt9k_M[cfg=%.2f gk=%.2f fp=%.2f bb=%.2f steps=%u m64=%u rb=%u]\n",
            use_fast ? "FAST" : "BASE",
            num_jobs, blocks, h.n_run, h.n_gt4k, h.max_ir_len,
            h.max_warp_clk / 1e6, h.max_warp_jobs, h.max_func_clk / 1e6, h.max_func_ir_len,
            100.0*h.sum_clk[0]/tot, 100.0*h.sum_clk[1]/tot, 100.0*h.sum_clk[2]/tot,
            100.0*h.sum_clk[3]/tot, 100.0*h.sum_clk[4]/tot, 100.0*h.sum_clk[5]/tot,
            100.0*h.sum_clk[6]/tot, 100.0*h.sum_clk[7]/tot, 100.0*h.sum_clk[8]/tot,
            h.max_sub_clk[0]/1e6, h.max_sub_clk[1]/1e6, h.max_sub_clk[2]/1e6,
            h.max_sub_clk[3]/1e6, h.max_sub_clk[4]/1e6, h.max_sub_clk[5]/1e6,
            h.max_sub_clk[6]/1e6, h.max_sub_clk[7]/1e6, h.max_sub_clk[8]/1e6,
            h.max_bbs, h.max_bblen, h.max_fp_iters, h.n_peep_fb,
            100.0*h.peep_sub[0]/ptot, 100.0*h.peep_sub[1]/ptot,
            100.0*h.peep_sub[2]/ptot, 100.0*h.peep_sub[3]/ptot,
            h.max_peep_sub[0]/1e6, h.max_peep_sub[1]/1e6, h.max_peep_sub[2]/1e6, h.max_peep_sub[3]/1e6,
            h.max_peep_steps, h.max_peep_m64, h.max_peep_rb);
        fflush(stderr);
    }

    if (d_icf_canon != nullptr && num_jobs > 1u) {
        k_sync_icf_dups_post_ra<<<(num_jobs + 255u) / 256u, 256u>>>(d_jobs, d_icf_canon, num_jobs, d_meta);
    }
}

} // namespace arch_d
