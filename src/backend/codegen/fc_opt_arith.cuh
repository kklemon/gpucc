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
            a.mov_rr64(RDX, RAX);
            a.shl_i64(RAX, (uint8_t)k);
            a.add_rr64(RAX, RDX);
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
            a.imul_rri64(RAX, RAX, (int32_t)d);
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
            a.imul_rri64(RAX, RAX, (int32_t)ad);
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
                if (d <= 0x7FFFFFFFULL) a.imul_rri64(RAX, RAX, (int32_t)d);
                else { a.mov_ri64(RDX, d); a.imul_rr64(RAX, RDX); }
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
            if (d <= 0x7FFFFFFFULL) a.imul_rri64(RAX, RAX, (int32_t)d);
            else { a.mov_ri64(RDX, d); a.imul_rr64(RAX, RDX); }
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
            if (ad <= 0x7FFFFFFFULL) a.imul_rri64(RAX, RAX, (int32_t)ad);
            else { a.mov_ri64(RDX, ad); a.imul_rr64(RAX, RDX); }
            a.sub_rr64(RCX, RAX);
            a.mov_rr64(RAX, RCX);
        }
        return true;
    }
}

} // namespace fc_opt_arith
