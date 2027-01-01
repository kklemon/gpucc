#pragma once
// ============================================================================
// -O2 Constant Multiply, Division & Modulo Strength Reduction (Hacker's Delight)
// Included by backend/codegen/fc_expr_binop.cuh
// Strictly gated by callers on `cf_opt_level(env->compile_flags) >= 2u`.
// ============================================================================

namespace fc_opt_arith {

struct MagU32 {
    uint32_t M;
    int      s;
    int      a;
};

struct MagS32 {
    int32_t M;
    int     s;
};

struct MagU64 {
    uint64_t M;
    int      s;
    int      a;
};

struct MagS64 {
    uint64_t uM;
    int      s;
};

// Hacker's Delight 2nd Ed. §10-9, Fig. 10-2 (unsigned 32-bit magic number, 3 <= d < 2^31 non-pow2)
// Uses 64-bit `q1` to eliminate 32-bit `q1` wraparound on boundary divisors.
__host__ __device__ inline MagU32 compute_magu32(uint32_t d) {
    MagU32 r{0u, 0, 0};
    uint32_t nc = ~0u - ((0u - d) % d);
    int p = 31;
    uint64_t q1 = 0x80000000ULL / (uint64_t)nc;
    uint32_t r1 = 0x80000000u - (uint32_t)q1 * nc;
    uint32_t q2 = 0x7FFFFFFFu / d;
    uint32_t r2 = 0x7FFFFFFFu - q2 * d;
    uint32_t delta;
    do {
        p = p + 1;
        if (r1 >= nc - r1) {
            q1 = 2ULL * q1 + 1ULL;
            r1 = r1 - (nc - r1);
        } else {
            q1 = 2ULL * q1;
            r1 = 2u * r1;
        }
        if (r2 + 1u >= d - r2) {
            if (q2 >= 0x7FFFFFFFu) r.a = 1;
            q2 = 2u * q2 + 1u;
            r2 = (r2 + 1u) - (d - r2);
        } else {
            if (q2 >= 0x80000000u) r.a = 1;
            q2 = 2u * q2;
            r2 = 2u * r2 + 1u;
        }
        delta = d - 1u - r2;
    } while (p < 64 && (q1 < (uint64_t)delta || (q1 == (uint64_t)delta && r1 == 0u)));
    r.M = q2 + 1u;
    r.s = p - 32;
    return r;
}

// Hacker's Delight 2nd Ed. §10-3, Fig. 10-1 (signed 32-bit magic number for positive non-pow2 ad in [3, 2^31-1])
__host__ __device__ inline MagS32 compute_mags32_pos(uint32_t ad) {
    int p = 31;
    uint32_t t   = 0x80000000u;
    uint32_t anc = t - 1u - (t % ad);
    uint32_t q1  = 0x80000000u / anc;
    uint32_t r1  = 0x80000000u - q1 * anc;
    uint32_t q2  = 0x80000000u / ad;
    uint32_t r2  = 0x80000000u - q2 * ad;
    uint32_t delta;
    do {
        p = p + 1;
        q1 = 2u * q1;
        r1 = 2u * r1;
        if (r1 >= anc) { q1 = q1 + 1u; r1 = r1 - anc; }
        q2 = 2u * q2;
        r2 = 2u * r2;
        if (r2 >= ad)  { q2 = q2 + 1u; r2 = r2 - ad; }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0u));
    return {(int32_t)(q2 + 1u), p - 32};
}

// 64-bit generalization of Hacker's Delight §10-9, Fig. 10-2 (3 <= d < 2^63 non-pow2)
__host__ __device__ inline MagU64 compute_magu64(uint64_t d) {
    MagU64 r{0ULL, 0, 0};
    uint64_t nc = ~0ULL - ((0ULL - d) % d);
    int p = 63;
    uint64_t q1 = 0x8000000000000000ULL / nc;
    uint64_t r1 = 0x8000000000000000ULL - q1 * nc;
    uint64_t q2 = 0x7FFFFFFFFFFFFFFFULL / d;
    uint64_t r2 = 0x7FFFFFFFFFFFFFFFULL - q2 * d;
    uint64_t delta;
    bool q1_ovf = false;
    do {
        p = p + 1;
        if (q1 >= 0x8000000000000000ULL) q1_ovf = true;
        if (r1 >= nc - r1) {
            q1 = 2ULL * q1 + 1ULL;
            r1 = r1 - (nc - r1);
        } else {
            q1 = 2ULL * q1;
            r1 = 2ULL * r1;
        }
        if (r2 + 1ULL >= d - r2) {
            if (q2 >= 0x7FFFFFFFFFFFFFFFULL) r.a = 1;
            q2 = 2ULL * q2 + 1ULL;
            r2 = (r2 + 1ULL) - (d - r2);
        } else {
            if (q2 >= 0x8000000000000000ULL) r.a = 1;
            q2 = 2ULL * q2;
            r2 = 2ULL * r2 + 1ULL;
        }
        delta = d - 1ULL - r2;
    } while (p < 128 && !q1_ovf && (q1 < delta || (q1 == delta && r1 == 0ULL)));
    r.M = q2 + 1ULL;
    r.s = p - 64;
    return r;
}

// 64-bit generalization of Hacker's Delight §10-3, Fig. 10-1 (positive non-pow2 ad in [3, 2^63-1])
__host__ __device__ inline MagS64 compute_mags64_pos(uint64_t ad) {
    int p = 63;
    uint64_t t   = 0x8000000000000000ULL;
    uint64_t anc = t - 1ULL - (t % ad);
    uint64_t q1  = 0x8000000000000000ULL / anc;
    uint64_t r1  = 0x8000000000000000ULL - q1 * anc;
    uint64_t q2  = 0x8000000000000000ULL / ad;
    uint64_t r2  = 0x8000000000000000ULL - q2 * ad;
    uint64_t delta;
    bool q1_ovf = false;
    do {
        p = p + 1;
        if (q1 >= 0x8000000000000000ULL) q1_ovf = true;
        q1 = 2ULL * q1;
        r1 = 2ULL * r1;
        if (r1 >= anc) { q1 = q1 + 1ULL; r1 = r1 - anc; }
        q2 = 2ULL * q2;
        r2 = 2ULL * r2;
        if (r2 >= ad)  { q2 = q2 + 1ULL; r2 = r2 - ad; }
        delta = ad - r2;
    } while (!q1_ovf && (q1 < delta || (q1 == delta && r1 == 0ULL)));
    return {q2 + 1ULL, p - 64};
}

__device__ __forceinline__ uint64_t norm_int_val(int64_t v, const TypeRec& t) {
    if (t.size == 1) return t.is_unsigned ? (uint64_t)(uint8_t)v  : (uint64_t)(int64_t)(int8_t)v;
    if (t.size == 2) return t.is_unsigned ? (uint64_t)(uint16_t)v : (uint64_t)(int64_t)(int16_t)v;
    if (t.size == 4) return t.is_unsigned ? (uint64_t)(uint32_t)v : (uint64_t)(int64_t)(int32_t)v;
    return (uint64_t)v;
}

// Detect & fold a pure side-effect-free constant RAX sequence emitted by gen_unary / cast expressions
// (e.g. `(int64_t)(3)`, `(uint32_t)(10)`, `(int64_t)(-7)`, `sizeof(T)`).
__device__ __noinline__ inline bool try_fold_rax_imm_seq(
    X64IrRec& a, uint32_t start_pos, uint32_t start_rel, int64_t& out_val)
{
    if (a.overflow || a.num_relocs != start_rel || a.pos <= start_pos || a.pos > start_pos + 8u || a.pos > a.cap)
        return false;
    const IrOp& first = a.ops[start_pos];
    if ((first.op != IR_MOV_RI64 && first.op != IR_MOV_RI32) || first.r1 != RAX || (first.flags & 0x30u) != 0u)
        return false;
    uint64_t v = (first.op == IR_MOV_RI32) ? (uint64_t)(uint32_t)first.imm : first.imm;
    for (uint32_t i = start_pos + 1u; i < a.pos; i++) {
        const IrOp& o = a.ops[i];
        if ((o.flags & 0x30u) != 0u) return false;
        switch (o.op) {
            case IR_NOP: break;
            case IR_MOV_RR64:   if (o.r1 != RAX || o.r2 != RAX) return false; break;
            case IR_MOV_RR32:   if (o.r1 != RAX || o.r2 != RAX) return false; v = (uint64_t)(uint32_t)v; break;
            case IR_MOVSXD_RR:  if (o.r1 != RAX || o.r2 != RAX) return false; v = (uint64_t)(int64_t)(int32_t)v; break;
            case IR_MOVSX_RR8:  if (o.r1 != RAX || o.r2 != RAX) return false; v = (uint64_t)(int64_t)(int8_t)v; break;
            case IR_MOVZX_RR8:  if (o.r1 != RAX || o.r2 != RAX) return false; v = (uint64_t)(uint8_t)v; break;
            case IR_MOVSX_RR16: if (o.r1 != RAX || o.r2 != RAX) return false; v = (uint64_t)(int64_t)(int16_t)v; break;
            case IR_MOVZX_RR16: if (o.r1 != RAX || o.r2 != RAX) return false; v = (uint64_t)(uint16_t)v; break;
            case IR_NEG64:      if (o.r1 != RAX) return false; v = 0ULL - v; break;
            case IR_NEG32:      if (o.r1 != RAX) return false; v = (uint64_t)(uint32_t)(0u - (uint32_t)v); break;
            case IR_NOT64:      if (o.r1 != RAX) return false; v = ~v; break;
            case IR_NOT32:      if (o.r1 != RAX) return false; v = (uint64_t)(uint32_t)(~(uint32_t)v); break;
            case IR_SHL_I64:    if (o.r1 != RAX || o.r2 >= 64u) return false; v <<= o.r2; break;
            case IR_SHR_I64:    if (o.r1 != RAX || o.r2 >= 64u) return false; v >>= o.r2; break;
            case IR_SAR_I64:    if (o.r1 != RAX || o.r2 >= 64u) return false; v = (uint64_t)((int64_t)v >> o.r2); break;
            case IR_AND_RI64:   if (o.r1 != RAX) return false; v &= o.imm; break;
            case IR_AND_RI32:   if (o.r1 != RAX) return false; v = (uint64_t)((uint32_t)v & (uint32_t)o.imm); break;
            default: return false;
        }
    }
    out_val = (int64_t)v;
    return true;
}

template <typename AsmT>
__device__ __forceinline__ bool try_fold_rax_imm_seq(AsmT&, uint32_t, uint32_t, int64_t&) {
    return false;
}

// Strength-reduce `RAX * const` at -O2+ (`RAX` holds evaluated LHS; `RDX` is free scratch).
template <typename AsmT>
__device__ __noinline__ bool emit_opt_const_mul(
    AsmT& a, const TypeRec& lt, bool is64, bool is_u, uint64_t uval, int64_t sval)
{
    if (uval == 0ULL) {
        a.mov_ri32(RAX, 0);
        return true;
    }
    if (is64 && !lt.is_unsigned && lt.size < 8) {
        a.movsxd_rr(RAX, RAX);
    }
    auto finish_width = [&]() {
        if (!is64) {
            if (is_u) a.mov_rr32(RAX, RAX);
            else a.movsxd_rr(RAX, RAX);
        }
    };
    if (uval == 1ULL) {
        finish_width();
        return true;
    }
    if (sval == -1LL) {
        if (is64) a.neg64(RAX);
        else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); }
        return true;
    }
    // Exact positive power of 2: `2^k`
    if ((uval & (uval - 1ULL)) == 0ULL) {
        int k = __ffsll((long long)uval) - 1;
        if (!is64 && is_u) { a.shl_i32(RAX, (uint8_t)k); return true; }
        a.shl_i64(RAX, (uint8_t)k);
        finish_width();
        return true;
    }
    // Exact negative power of 2: `-2^k`
    if (sval < -1LL) {
        uint64_t mag = 0ULL - (uint64_t)sval;
        if ((mag & (mag - 1ULL)) == 0ULL) {
            int k = __ffsll((long long)mag) - 1;
            a.shl_i64(RAX, (uint8_t)k);
            if (is64) a.neg64(RAX);
            else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); }
            return true;
        }
    }
    // `(2^k + 1) << m` or `(2^k - 1) << m` (e.g. 3, 5, 6, 7, 9, 10, 12, 14, 15, 17, 24, 31, 33, 63, 65)
    {
        int m = __ffsll((long long)uval) - 1;
        uint64_t odd = uval >> m;
        if (((odd - 1ULL) & (odd - 2ULL)) == 0ULL) {
            int k = __ffsll((long long)(odd - 1ULL)) - 1;
            if (k >= 1 && k <= 3) {
                a.lea_sib(RAX, RAX, RAX, (uint8_t)k, 0);
            } else {
                a.mov_rr64(RDX, RAX);
                a.shl_i64(RAX, (uint8_t)k);
                a.add_rr64(RAX, RDX);
            }
            if (m > 0) a.shl_i64(RAX, (uint8_t)m);
            finish_width();
            return true;
        }
        if (odd != ~0ULL && ((odd + 1ULL) & odd) == 0ULL) {
            int k = __ffsll((long long)(odd + 1ULL)) - 1;
            a.mov_rr64(RDX, RAX);
            a.shl_i64(RAX, (uint8_t)k);
            a.sub_rr64(RAX, RDX);
            if (m > 0) a.shl_i64(RAX, (uint8_t)m);
            finish_width();
            return true;
        }
    }
    // Negative `-(2^k - 1) = 1 - 2^k` (e.g. -3, -7, -15, -31) and `-(2^k + 1)` (e.g. -5, -9, -17)
    if (sval < -1LL) {
        uint64_t mag = 0ULL - (uint64_t)sval;
        if (mag != ~0ULL && ((mag + 1ULL) & mag) == 0ULL) {
            int k = __ffsll((long long)(mag + 1ULL)) - 1;
            a.mov_rr64(RDX, RAX);
            a.shl_i64(RDX, (uint8_t)k);
            a.sub_rr64(RAX, RDX);
            finish_width();
            return true;
        }
        if (((mag - 1ULL) & (mag - 2ULL)) == 0ULL) {
            int k = __ffsll((long long)(mag - 1ULL)) - 1;
            a.mov_rr64(RDX, RAX);
            a.shl_i64(RAX, (uint8_t)k);
            a.add_rr64(RAX, RDX);
            if (is64) a.neg64(RAX);
            else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); }
            return true;
        }
    }
    // General constant multiply without stack push/pop
    if (!is64) {
        if (is_u) a.imul_rri32(RAX, RAX, (int32_t)sval);
        else { a.imul_rri32(RAX, RAX, (int32_t)sval); a.movsxd_rr(RAX, RAX); }
        return true;
    }
    if (sval >= -2147483648LL && sval <= 2147483647LL) {
        a.imul_rri64(RAX, RAX, (int32_t)sval);
        return true;
    }
    a.mov_ri64(RDX, uval);
    a.imul_rr64(RAX, RDX);
    return true;
}

// Fast positive-constant multiply `RAX *= d` for remainder `v - q * d` (clobbers only RDX if d > 2^31-1; preserves RCX & R9!)
template <typename AsmT>
__device__ __forceinline__ void emit_mul_pos_d(AsmT& a, bool is64, bool is_u, uint64_t d) {
    if (d == 3ULL)       { a.lea_sib(RAX, RAX, RAX, 1u, 0); return; }
    if (d == 5ULL)       { a.lea_sib(RAX, RAX, RAX, 2u, 0); return; }
    if (d == 9ULL)       { a.lea_sib(RAX, RAX, RAX, 3u, 0); return; }
    if (d == 6ULL)       { a.lea_sib(RAX, RAX, RAX, 1u, 0); a.shl_i64(RAX, 1); return; }
    if (d == 10ULL)      { a.lea_sib(RAX, RAX, RAX, 2u, 0); a.shl_i64(RAX, 1); return; }
    if (d == 12ULL)      { a.lea_sib(RAX, RAX, RAX, 1u, 0); a.shl_i64(RAX, 2); return; }
    if (!is64 && is_u)   { a.imul_rri32(RAX, RAX, (int32_t)d); return; }
    if (d <= 0x7FFFFFFFULL) { a.imul_rri64(RAX, RAX, (int32_t)d); return; }
    a.mov_ri64(RDX, d);
    a.imul_rr64(RAX, RDX);
}

// Compute `v / (d_odd * 2^k)` or `v % (d_odd * 2^k)` directly from cached `q_odd = [RBP + q_odd_slot]`!
// Exact for ALL 32/64-bit unsigned & signed dividends (including INT_MIN & negative divisors). Preserves R9!
template <typename AsmT>
__device__ __noinline__ void emit_divmod_from_odd_q(
    AsmT& a, bool is_mod, const TypeRec& lt, bool is64, bool is_u,
    uint64_t ad, int64_t sval, uint8_t k, int32_t q_odd_slot)
{
    if (is_mod) {
        if (is64) {
            if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RAX, RAX);
        } else {
            if (is_u) a.mov_rr32(RAX, RAX);
            else a.movsxd_rr(RAX, RAX);
        }
        a.mov_rr64(RCX, RAX);
    }
    a.mov_rm64(RAX, RBP, q_odd_slot);
    if (is_u) {
        if (is64) a.shr_i64(RAX, k);
        else a.shr_i32(RAX, k);
    } else {
        a.mov_rr64(RDX, RAX);
        a.sar_i64(RDX, 63);
        a.shr_i64(RDX, (uint8_t)(64u - k));
        a.add_rr64(RAX, RDX);
        a.sar_i64(RAX, k);
    }
    if (!is_mod) {
        if (!is_u && sval < 0) a.neg64(RAX);
    } else {
        emit_mul_pos_d(a, is64, is_u, ad);
        if (!is64 && is_u) {
            a.sub_rr32(RCX, RAX);
            a.mov_rr32(RAX, RCX);
        } else {
            a.sub_rr64(RCX, RAX);
            a.mov_rr64(RAX, RCX);
        }
    }
}

// Compute `v % d` directly from cached quotient `[RBP + q_slot]` (RAX holds `v`; preserves R9!)
template <typename AsmT>
__device__ __noinline__ void emit_rem_from_cached_q(
    AsmT& a, const TypeRec& lt, bool is64, bool is_u, uint64_t uval, int64_t sval, int32_t q_slot)
{
    if (is64) {
        if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RAX, RAX);
    } else {
        if (is_u) a.mov_rr32(RAX, RAX);
        else a.movsxd_rr(RAX, RAX);
    }
    a.mov_rr64(RCX, RAX);
    a.mov_rm64(RAX, RBP, q_slot);
    if (!is_u && sval < 0) {
        uint64_t ad = 0ULL - (uint64_t)sval;
        emit_mul_pos_d(a, is64, false, ad);
        a.add_rr64(RCX, RAX);
        a.mov_rr64(RAX, RCX);
    } else {
        uint64_t ad = is_u ? uval : (uint64_t)sval;
        emit_mul_pos_d(a, is64, is_u, ad);
        if (!is64 && is_u) {
            a.sub_rr32(RCX, RAX);
            a.mov_rr32(RAX, RCX);
        } else {
            a.sub_rr64(RCX, RAX);
            a.mov_rr64(RAX, RCX);
        }
    }
}

// Unbox trailing `emit_cast(<=64b, TID_U128/TID_I128)` back into raw 64-bit value in RAX!
// Returns true with `out_kind = 1` (unsigned zero-ext) or `2` (signed sign-ext).
__device__ __noinline__ inline bool try_unbox_i128_cast(
    X64IrRec& a, uint32_t min_pos, uint8_t& out_kind)
{
    if (a.overflow || a.pos < min_pos + 4u || a.pos > a.cap) return false;
    uint32_t p = a.pos;
    const IrOp& o0 = a.ops[p - 4u];
    const IrOp& o1 = a.ops[p - 3u];
    const IrOp& o2 = a.ops[p - 2u];
    const IrOp& o3 = a.ops[p - 1u];
    if (o0.op != IR_MOV_MR64 || o0.r1 != RBP || o0.r2 != RAX || (o0.flags & 0x30u) != 0u) return false;
    int32_t disp = (int32_t)(int64_t)o0.imm;
    uint8_t kind = 0u;
    uint8_t hi_r = 0u;
    if (o1.op == IR_XOR_RR32 && o1.r1 == RCX && o1.r2 == RCX && (o1.flags & 0x30u) == 0u) {
        kind = 1u; hi_r = RCX;
    } else if (o1.op == IR_CQO && (o1.flags & 0x30u) == 0u) {
        kind = 2u; hi_r = RDX;
    } else {
        return false;
    }
    if (o2.op != IR_MOV_MR64 || o2.r1 != RBP || o2.r2 != hi_r || (o2.flags & 0x30u) != 0u ||
        (int32_t)(int64_t)o2.imm != disp + 8) return false;
    if (o3.op != IR_LEA || o3.r1 != RAX || o3.r2 != RBP || o3.aux != 16u ||
        (int32_t)(int64_t)o3.imm != disp) return false;
    a.pos = p - 4u;
    out_kind = kind;
    return true;
}

template <typename AsmT>
__device__ __forceinline__ bool try_unbox_i128_cast(AsmT&, uint32_t, uint8_t&) { return false; }

// Fold `(scalar_int)(x128 >> 64)` (and `>> (64+c)` for `1<=c<=63`) directly into `MOV RAX, [RAX+8]` (+ shift),
// eliminating the 16-byte stack temporary completely!
__device__ __noinline__ inline bool try_fold_i128_shr_to_scalar(
    X64IrRec& a, uint32_t min_pos, bool is_u128)
{
    if (a.overflow || a.pos < min_pos + 5u || a.pos > a.cap) return false;
    uint32_t p = a.pos;
    const IrOp& o_lea = a.ops[p - 1u];
    const IrOp& o_st1 = a.ops[p - 2u];
    const IrOp& o_st0 = a.ops[p - 3u];
    if (o_lea.op != IR_LEA || o_lea.r1 != RAX || o_lea.r2 != RBP || o_lea.aux != 16u) return false;
    int32_t disp = (int32_t)(int64_t)o_lea.imm;
    if (o_st0.op != IR_MOV_MR64 || o_st0.r1 != RBP || o_st0.r2 != R8 || (int32_t)(int64_t)o_st0.imm != disp) return false;
    if (o_st1.op != IR_MOV_MR64 || o_st1.r1 != RBP || o_st1.r2 != R9 || (int32_t)(int64_t)o_st1.imm != disp + 8) return false;

    if (is_u128) {
        const IrOp& o_z = a.ops[p - 4u];
        if (o_z.op != IR_XOR_RR32 || o_z.r1 != R9 || o_z.r2 != R9) return false;
        const IrOp& o_ld = a.ops[p - 5u];
        if (o_ld.op == IR_MOV_RM64 && o_ld.r1 == R8 && o_ld.r2 == RAX && (int32_t)(int64_t)o_ld.imm == 8) {
            a.pos = p - 5u;
            a.mov_rm64(RAX, RAX, 8);
            return true;
        }
        if (p >= min_pos + 6u && o_ld.op == IR_SHR_I64 && o_ld.r1 == R8 && o_ld.r2 >= 1u && o_ld.r2 < 64u) {
            const IrOp& o_ld0 = a.ops[p - 6u];
            if (o_ld0.op == IR_MOV_RM64 && o_ld0.r1 == R8 && o_ld0.r2 == RAX && (int32_t)(int64_t)o_ld0.imm == 8) {
                uint8_t sh = o_ld.r2;
                a.pos = p - 6u;
                a.mov_rm64(RAX, RAX, 8);
                a.shr_i64(RAX, sh);
                return true;
            }
        }
    } else {
        if (p >= min_pos + 6u) {
            const IrOp& o_s63 = a.ops[p - 4u];
            const IrOp& o_m98 = a.ops[p - 5u];
            const IrOp& o_ld  = a.ops[p - 6u];
            if (o_s63.op == IR_SAR_I64 && o_s63.r1 == R9 && o_s63.r2 == 63u) {
                if (o_m98.op == IR_MOV_RR64 && o_m98.r1 == R9 && o_m98.r2 == R8 &&
                    o_ld.op == IR_MOV_RM64 && o_ld.r1 == R8 && o_ld.r2 == RAX && (int32_t)(int64_t)o_ld.imm == 8) {
                    a.pos = p - 6u;
                    a.mov_rm64(RAX, RAX, 8);
                    return true;
                }
                if (p >= min_pos + 7u && o_m98.op == IR_SAR_I64 && o_m98.r1 == R8 && o_m98.r2 >= 1u && o_m98.r2 < 64u) {
                    const IrOp& o_m98b = a.ops[p - 6u];
                    const IrOp& o_ldb  = a.ops[p - 7u];
                    if (o_m98b.op == IR_MOV_RR64 && o_m98b.r1 == R9 && o_m98b.r2 == R8 &&
                        o_ldb.op == IR_MOV_RM64 && o_ldb.r1 == R8 && o_ldb.r2 == RAX && (int32_t)(int64_t)o_ldb.imm == 8) {
                        uint8_t sh = o_m98.r2;
                        a.pos = p - 7u;
                        a.mov_rm64(RAX, RAX, 8);
                        a.sar_i64(RAX, sh);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

template <typename AsmT>
__device__ __forceinline__ bool try_fold_i128_shr_to_scalar(AsmT&, uint32_t, bool) { return false; }

// Scan current basic block backward in `a.ops` for an identical prior `(v_slot / C)` whose quotient was saved to `[RBP + q_slot]`.
// 100% sound: stops at any control-flow op, call, asm, LEA [RBP], non-RBP store, or overlapping store to v_slot,
// and verifies no earlier branch/label/switch-case targets the window `(match_start, load_pos]`.
__device__ __noinline__ inline bool find_bb_cached_div_quotient(
    const X64IrRec& a,
    uint32_t load_pos,
    uint32_t div_s,
    uint32_t div_e,
    int32_t  v_slot,
    int32_t  v_size,
    const SwitchCaseRec* cases, uint32_t num_cases,
    const SwitchFrame* switches, uint32_t switch_depth,
    const LabelRec* labels, uint32_t num_labels,
    int32_t& out_q_slot)
{
    if (a.overflow || div_e <= div_s || div_e > a.cap || load_pos < 4u) return false;
    uint32_t div_len = div_e - div_s;
    if (div_len > 20u) return false;
    const IrOp ld_ref = a.ops[load_pos];
    uint32_t min_scan = (load_pos > 512u) ? (load_pos - 512u) : 3u;

    auto ops_eq = [](const IrOp& x, const IrOp& y) -> bool {
        return x.op == y.op && x.r1 == y.r1 && x.r2 == y.r2 &&
               x.flags == y.flags && x.aux == y.aux && x.imm == y.imm;
    };

    uint32_t match_start = UINT32_MAX;
    uint32_t match_st    = UINT32_MAX;
    int32_t  cand_q_slot = 0;

    for (uint32_t k = load_pos - 1u; k >= min_scan; k--) {
        const IrOp& o = a.ops[k];
        uint8_t op = o.op;
        if (op == IR_JMP || op == IR_JCC || op == IR_CLABEL || op == IR_RET || op == IR_LEAVE ||
            op == IR_UD2 || op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM ||
            op == IR_ASM_BARRIER || op == IR_RAW_BYTES || op == IR_REP_MOVSB || op == IR_REP_STOSB ||
            op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) {
            break;
        }
        if (op == IR_LEA && o.r2 == RBP) break;
        if (op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
            op == IR_MOVSD_MX || op == IR_MOVSS_MX) {
            if (o.r1 != RBP) break;
            int32_t sd = (int32_t)(int64_t)o.imm;
            int32_t sw = (op == IR_MOV_MR8) ? 1 : ((op == IR_MOV_MR16) ? 2 :
                         ((op == IR_MOV_MR32 || op == IR_MOVSS_MX) ? 4 : 8));
            if (sd < v_slot + v_size && v_slot < sd + sw) break;
        }
        if (op == IR_MOV_MR64 && o.r1 == RBP && o.r2 == RAX && (o.flags & 0x30u) == 0u &&
            k >= min_scan + div_len + 1u) {
            uint32_t m_ld = k - div_len - 1u;
            if (ops_eq(a.ops[m_ld], ld_ref)) {
                bool all_eq = true;
                for (uint32_t j = 0u; j < div_len; j++) {
                    if (!ops_eq(a.ops[m_ld + 1u + j], a.ops[div_s + j])) { all_eq = false; break; }
                }
                if (all_eq) {
                    cand_q_slot = (int32_t)(int64_t)o.imm;
                    match_start = m_ld;
                    match_st    = k;
                    break;
                }
            }
        }
        if (k == min_scan) break;
    }

    if (match_start == UINT32_MAX) return false;

    // Verify `[cand_q_slot, cand_q_slot + 8)` was NOT overwritten in `(match_st, load_pos)`
    for (uint32_t j = match_st + 1u; j < load_pos; j++) {
        const IrOp& o = a.ops[j];
        uint8_t op = o.op;
        if (op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
            op == IR_MOVSD_MX || op == IR_MOVSS_MX) {
            int32_t sd = (int32_t)(int64_t)o.imm;
            int32_t sw = (op == IR_MOV_MR8) ? 1 : ((op == IR_MOV_MR16) ? 2 :
                         ((op == IR_MOV_MR32 || op == IR_MOVSS_MX) ? 4 : 8));
            if (sd < cand_q_slot + 8 && cand_q_slot < sd + sw) return false;
        }
    }

    // Verify NO earlier branch, label, or switch case jumps into `(match_start, load_pos]`
    for (uint32_t j = 0u; j < match_start; j++) {
        uint8_t op = a.ops[j].op;
        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && a.ops[j].r2 == 255u)) {
            uint64_t tgt = a.ops[j].imm;
            if (tgt > (uint64_t)match_start && tgt <= (uint64_t)load_pos) return false;
        }
    }
    for (uint32_t i = 0u; i < num_cases; i++) {
        if (cases[i].target_pos > match_start && cases[i].target_pos <= load_pos) return false;
    }
    for (uint32_t i = 0u; i < switch_depth; i++) {
        int32_t dp = switches[i].default_pos;
        if (dp >= 0 && (uint32_t)dp > match_start && (uint32_t)dp <= load_pos) return false;
    }
    for (uint32_t i = 0u; i < num_labels; i++) {
        if (labels[i].code_pos > match_start && labels[i].code_pos <= load_pos) return false;
    }

    out_q_slot = cand_q_slot;
    return true;
}

template <typename AsmT>
__device__ __forceinline__ bool find_bb_cached_div_quotient(
    const AsmT&, uint32_t, uint32_t, uint32_t, int32_t, int32_t,
    const SwitchCaseRec*, uint32_t, const SwitchFrame*, uint32_t,
    const LabelRec*, uint32_t, int32_t&) { return false; }

// Strength-reduce `RAX / const` and `RAX % const` at -O2+ across 32/64-bit signed & unsigned domains.
// Scratch registers clobbered: RCX, RDX (and R8 for 64-bit signed non-pow2 modulo).
template <typename AsmT>
__device__ __noinline__ bool emit_opt_const_divmod(
    AsmT& a, uint8_t op, const TypeRec& lt, bool is64, bool is_u, uint64_t udiv, int64_t sdiv)
{
    if (udiv == 0ULL) return false;              // preserve runtime SIGFPE / dead-branch safety
    if (!is_u && sdiv == -1LL) return false;     // preserve INT_MIN / -1 trap semantics
    bool is_mod = (op == TK_PERCENT);

    if (is64) {
        if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RAX, RAX);
    } else {
        if (is_u) a.mov_rr32(RAX, RAX);
        else a.movsxd_rr(RAX, RAX);
    }

    // ---- 1. 32-bit Unsigned (`uint32_t`) ----
    if (!is64 && is_u) {
        uint32_t d = (uint32_t)udiv;
        if (d == 1u) {
            if (is_mod) a.mov_ri32(RAX, 0);
            return true;
        }
        if ((d & (d - 1u)) == 0u) {
            int k = __ffs((int)d) - 1;
            if (!is_mod) a.shr_i32(RAX, (uint8_t)k);
            else a.and_ri32(RAX, (int32_t)(d - 1u));
            return true;
        }
        if (d > 0x80000000u) {
            if (is_mod) a.mov_rr64(RCX, RAX);
            a.cmp_ri32(RAX, (int32_t)d);
            a.setcc(CC_AE, RAX);
            if (is_mod) {
                a.neg64(RAX);
                a.and_ri32(RAX, (int32_t)d);
                a.sub_rr32(RCX, RAX);
                a.mov_rr32(RAX, RCX);
            }
            return true;
        }
        MagU32 m = compute_magu32(d);
        if (is_mod) a.mov_rr64(RCX, RAX);
        if (m.a == 0) {
            a.mov_ri32(RDX, m.M);
            a.imul_rr64(RAX, RDX);
            a.shr_i64(RAX, (uint8_t)(32 + m.s));
        } else {
            a.mov_ri32(RDX, m.M);
            a.imul_rr64(RDX, RAX);
            a.shr_i64(RDX, 32);
            a.add_rr64(RAX, RDX);
            if (m.s > 0) a.shr_i64(RAX, (uint8_t)m.s);
        }
        if (is_mod) {
            emit_mul_pos_d(a, false, true, d);
            a.sub_rr32(RCX, RAX);
            a.mov_rr32(RAX, RCX);
        }
        return true;
    }

    // ---- 2. 32-bit Signed (`int32_t`) ----
    if (!is64 && !is_u) {
        int32_t d = (int32_t)sdiv;
        if (d == 1) {
            if (is_mod) a.mov_ri32(RAX, 0);
            return true;
        }
        uint32_t ad = (d < 0) ? (0u - (uint32_t)d) : (uint32_t)d;
        if ((ad & (ad - 1u)) == 0u) {
            int k = __ffs((int)ad) - 1; // 1..31 (covers INT32_MIN via 64-bit sign-extended RAX!)
            a.mov_rr64(RDX, RAX);
            a.sar_i64(RDX, 63);
            a.shr_i64(RDX, (uint8_t)(64 - k));
            a.add_rr64(RAX, RDX);
            if (!is_mod) {
                a.sar_i64(RAX, (uint8_t)k);
                if (d < 0) a.neg64(RAX);
            } else {
                a.and_ri64(RAX, (int32_t)((1ULL << k) - 1ULL));
                a.sub_rr64(RAX, RDX);
            }
            return true;
        }
        MagS32 m = compute_mags32_pos(ad);
        if (is_mod) a.mov_rr64(RCX, RAX);
        if (m.M > 0) {
            a.imul_rri64(RAX, RAX, m.M);
        } else {
            a.mov_ri32(RDX, (uint32_t)m.M);
            a.imul_rr64(RAX, RDX);
        }
        a.sar_i64(RAX, (uint8_t)(32 + m.s));
        a.mov_rr64(RDX, RAX);
        a.shr_i64(RDX, 63);
        a.add_rr64(RAX, RDX);
        if (!is_mod) {
            if (d < 0) a.neg64(RAX);
        } else {
            emit_mul_pos_d(a, false, false, ad);
            a.sub_rr64(RCX, RAX);
            a.mov_rr64(RAX, RCX);
        }
        return true;
    }

    // ---- 3. 64-bit Unsigned (`uint64_t`) ----
    if (is64 && is_u) {
        uint64_t d = udiv;
        if (d == 1ULL) {
            if (is_mod) a.mov_ri32(RAX, 0);
            return true;
        }
        if ((d & (d - 1ULL)) == 0ULL) {
            int k = __ffsll((long long)d) - 1;
            if (!is_mod) {
                a.shr_i64(RAX, (uint8_t)k);
            } else {
                if (k <= 31) a.and_ri64(RAX, (int32_t)(d - 1ULL));
                else if (k == 32) a.mov_rr32(RAX, RAX);
                else { a.shl_i64(RAX, (uint8_t)(64 - k)); a.shr_i64(RAX, (uint8_t)(64 - k)); }
            }
            return true;
        }
        if (d > 0x8000000000000000ULL) {
            if (is_mod) a.mov_rr64(RCX, RAX);
            a.mov_ri64(RDX, d);
            a.cmp_rr64(RAX, RDX);
            a.setcc(CC_AE, RAX);
            if (is_mod) {
                a.neg64(RAX);
                a.and_rr64(RAX, RDX);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
            }
            return true;
        }
        if ((d & 1ULL) == 0ULL) {
            // Hacker's Delight §10-10: pre-shift `u >> t` for even non-pow2 `d = d_odd * 2^t`
            // bounds dividend to `[0, 2^63 - 1]`, eliminating `add_flag == 1` completely!
            int t = __ffsll((long long)d) - 1;
            uint64_t d_odd = d >> t;
            MagS64 m = compute_mags64_pos(d_odd);
            if (is_mod) a.mov_rr64(RCX, RAX);
            a.shr_i64(RAX, (uint8_t)t);
            a.mov_ri64(RDX, m.uM);
            a.mul64(RDX);
            a.mov_rr64(RAX, RDX);
            if (m.s > 0) a.shr_i64(RAX, (uint8_t)m.s);
            if (is_mod) {
                emit_mul_pos_d(a, true, true, d);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
            }
            return true;
        }
        MagU64 m = compute_magu64(d);
        if (m.a != 0 || is_mod) a.mov_rr64(RCX, RAX);
        a.mov_ri64(RDX, m.M);
        a.mul64(RDX); // RDX = mulhu64(u, M)
        if (m.a == 0) {
            a.mov_rr64(RAX, RDX);
            if (m.s > 0) a.shr_i64(RAX, (uint8_t)m.s);
        } else {
            a.mov_rr64(RAX, RCX);
            a.sub_rr64(RAX, RDX);
            a.shr_i64(RAX, 1);
            a.add_rr64(RAX, RDX);
            if (m.s > 1) a.shr_i64(RAX, (uint8_t)(m.s - 1));
        }
        if (is_mod) {
            emit_mul_pos_d(a, true, true, d);
            a.sub_rr64(RCX, RAX);
            a.mov_rr64(RAX, RCX);
        }
        return true;
    }

    // ---- 4. 64-bit Signed (`int64_t`) ----
    {
        int64_t d = sdiv;
        if (d == 1LL) {
            if (is_mod) a.mov_ri32(RAX, 0);
            return true;
        }
        if ((uint64_t)d == 0x8000000000000000ULL) { // INT64_MIN
            if (is_mod) a.mov_rr64(RCX, RAX);
            a.mov_ri64(RDX, 0x8000000000000000ULL);
            a.cmp_rr64(RAX, RDX);
            a.setcc(CC_E, RAX);
            if (is_mod) {
                a.shl_i64(RAX, 63);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
            }
            return true;
        }
        uint64_t ad = (d < 0) ? (0ULL - (uint64_t)d) : (uint64_t)d;
        if ((ad & (ad - 1ULL)) == 0ULL) {
            int k = __ffsll((long long)ad) - 1; // 1..62
            a.mov_rr64(RDX, RAX);
            a.sar_i64(RDX, 63);
            a.shr_i64(RDX, (uint8_t)(64 - k));
            a.add_rr64(RAX, RDX);
            if (!is_mod) {
                a.sar_i64(RAX, (uint8_t)k);
                if (d < 0) a.neg64(RAX);
            } else {
                if (k <= 31) a.and_ri64(RAX, (int32_t)((1ULL << k) - 1ULL));
                else { a.shl_i64(RAX, (uint8_t)(64 - k)); a.shr_i64(RAX, (uint8_t)(64 - k)); }
                a.sub_rr64(RAX, RDX);
            }
            return true;
        }
        MagS64 m = compute_mags64_pos(ad);
        bool m_neg = (m.uM >= 0x8000000000000000ULL);
        if (m_neg || is_mod) a.mov_rr64(RCX, RAX);
        a.mov_ri64(RDX, m.uM);
        a.imul64(RDX);         // RDX = mulhs64(x, (int64_t)m.uM) in 1 instruction!
        if (m_neg) a.add_rr64(RDX, RCX); // RDX = floor((x * uM) / 2^64) in two's complement!
        a.mov_rr64(RAX, RDX);
        if (m.s > 0) a.sar_i64(RAX, (uint8_t)m.s);
        a.shr_i64(RDX, 63);
        a.add_rr64(RAX, RDX); // RAX = x / ad
        if (!is_mod) {
            if (d < 0) a.neg64(RAX);
        } else {
            emit_mul_pos_d(a, true, false, ad);
            a.sub_rr64(RCX, RAX);
            a.mov_rr64(RAX, RCX);
        }
        return true;
    }
}

} // namespace fc_opt_arith
