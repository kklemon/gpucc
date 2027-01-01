#include "backend/decl/icf.hpp"
#include "backend/shared/type_pool.cuh"
#include "backend/shared/ir_rec.cuh"

namespace {
__device__ __forceinline__ void icf_mix(uint64_t& h0, uint64_t& h1, uint64_t v) {
    h0 ^= v;
    h0 *= 1099511628211ULL;
    h1 ^= (v + 0x9e3779b97f4a7c15ULL);
    h1 = (h1 ^ (h1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
}

__device__ inline bool icf_hash_type_deep(
    const TuEnv& env, uint32_t tid, int depth, uint64_t& h0, uint64_t& h1,
    const uint64_t* __restrict__ pch_th = nullptr, uint32_t pch_th_lim = 0u)
{
    if (tid >= env.max_types || depth > 3) return false;
    if (pch_th && tid < pch_th_lim) {
        uint64_t pre = __ldg(pch_th + tid);
        if (pre == 1ULL) return false; // pre-flagged unhashable
        if (pre != 0ULL) {
            icf_mix(h0, h1, pre);
            return true;
        }
    }
    const TypeRec& t = env.types[tid];
    uint64_t meta = ((uint64_t)t.kind) | ((uint64_t)t.is_unsigned << 8) |
                    ((uint64_t)t.addr_space << 16) | ((uint64_t)t.is_variadic << 24) |
                    ((uint64_t)t.is_packed << 25) | ((uint64_t)t.is_atomic << 26) |
                    ((uint64_t)t.size << 32);
    icf_mix(h0, h1, meta);
    icf_mix(h0, h1, ((uint64_t)t.align << 32) | (uint64_t)t.members_count);
    if (t.kind == TY_PTR) {
        if (depth >= 3) {
            if (t.base < env.max_types) {
                const TypeRec& bt = env.types[t.base];
                icf_mix(h0, h1, ((uint64_t)bt.kind) | ((uint64_t)bt.size << 32) | ((uint64_t)bt.addr_space << 16));
                return true;
            }
            return false;
        }
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1, pch_th, pch_th_lim);
    }
    if (t.kind == TY_ARRAY) {
        icf_mix(h0, h1, (uint64_t)t.array_len ^ 0xA11AULL);
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1, pch_th, pch_th_lim);
    }
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        if (t.size == 0u) {
            if (depth >= 1) { icf_mix(h0, h1, 0x0FAC0001ULL); return true; }
            return false;
        }
        if (t.members_count > 512u) return false;
        if (t.members_start + t.members_count > env.max_fields) return false;
        bool shallow_fields = (t.members_count > 24u || depth >= 2);
        for (uint32_t i = 0; i < t.members_count; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            icf_mix(h0, h1, f.name_hash);
            uint64_t fm = ((uint64_t)f.offset) | ((uint64_t)f.bit_offset << 32) |
                          ((uint64_t)f.bit_width << 48) | ((uint64_t)f.const_mask << 56);
            icf_mix(h0, h1, fm);
            if (!shallow_fields) {
                if (!icf_hash_type_deep(env, f.type_id, depth + 1, h0, h1, pch_th, pch_th_lim)) return false;
            } else {
                if (f.type_id >= env.max_types) return false;
                const TypeRec& ft = env.types[f.type_id];
                uint64_t fmeta = ((uint64_t)ft.kind) | ((uint64_t)ft.is_unsigned << 8) |
                                 ((uint64_t)ft.addr_space << 16) | ((uint64_t)ft.size << 32);
                icf_mix(h0, h1, fmeta);
                if ((ft.kind == TY_PTR || ft.kind == TY_ARRAY) && ft.base < env.max_types) {
                    const TypeRec& pt = env.types[ft.base];
                    icf_mix(h0, h1, ((uint64_t)pt.kind) | ((uint64_t)pt.size << 32) | ((uint64_t)ft.array_len << 16));
                }
            }
        }
        return true;
    }
    if (t.kind == TY_FUNC) {
        if (depth > 2 || t.members_count > 12u || t.members_start + t.members_count > env.max_params) return false;
        icf_mix(h0, h1, ((uint64_t)t.is_variadic << 16) | (uint64_t)t.members_count | 0xF0C00000ULL);
        if (t.base >= env.max_types) return false;
        const TypeRec& rt = env.types[t.base];
        icf_mix(h0, h1, ((uint64_t)rt.kind) | ((uint64_t)rt.size << 32));
        for (uint32_t i = 0; i < t.members_count; i++) {
            uint32_t ptid = env.params[t.members_start + i].type_id;
            if (ptid >= env.max_types) return false;
            const TypeRec& pt = env.types[ptid];
            icf_mix(h0, h1, ((uint64_t)pt.kind) | ((uint64_t)pt.size << 32));
        }
        return true;
    }
    return true;
}

__device__ inline bool icf_hash_func_sig(
    const TuEnv& env, uint32_t ftid, uint64_t& h0, uint64_t& h1,
    const uint64_t* __restrict__ pch_th = nullptr, uint32_t pch_th_lim = 0u)
{
    if (ftid >= env.max_types) return false;
    const TypeRec& ft = env.types[ftid];
    if (ft.kind != TY_FUNC || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;
    icf_mix(h0, h1, ((uint64_t)ft.is_variadic << 16) | (uint64_t)ft.members_count | 0xF0C00000ULL);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1, pch_th, pch_th_lim)) return false;
    for (uint32_t i = 0; i < ft.members_count; i++) {
        if (!icf_hash_type_deep(env, env.params[ft.members_start + i].type_id, 0, h0, h1, pch_th, pch_th_lim)) return false;
    }
    return true;
}

// Parallel precompute of PCH struct/union/type structural hashes (~0.15ms across 20 PCHs!):
// Makes `icf_hash_type_deep` O(1) (1 __ldg load!) instead of looping over 512 struct fields per function!
__global__ void k_icf_hash_pch_types(
    const TuEnv* __restrict__ d_pch_envs,
    uint32_t num_pchs,
    uint32_t pch_type_stride,
    uint64_t* __restrict__ d_pch_type_hash)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_pchs * pch_type_stride;
    if (idx >= total) return;
    uint32_t pid = idx / pch_type_stride;
    uint32_t tid = idx - pid * pch_type_stride;
    const TuEnv& env = d_pch_envs[pid];
    if (tid >= env.num_types || tid >= env.max_types) {
        d_pch_type_hash[idx] = 0ULL;
        return;
    }
    const TypeRec& t = env.types[tid];
    // Pre-hash ONLY complete structs/unions with >8 fields (~700/PCH vs 14,000 total types -> 20x faster!).
    // Small structs (<=8 fields), primitives, and ptrs hash directly in O(1) without DRAM round-trips!
    if ((t.kind != TY_STRUCT && t.kind != TY_UNION) || t.size == 0u || t.members_count <= 8u) {
        d_pch_type_hash[idx] = 0ULL;
        return;
    }
    uint64_t h0 = 0x517cc1b727220a95ULL;
    uint64_t h1 = 0x9e3779b97f4a7c15ULL;
    // Flat depth=2 pass for >8 fields (~0.15ms total across all 20 PCHs!).
    bool ok = icf_hash_type_deep(env, tid, 2, h0, h1, nullptr, 0u);
    if (!ok) {
        d_pch_type_hash[idx] = 1ULL; // sentinel: unhashable
    } else {
        uint64_t v = (h0 ^ (h1 * 0x9e3779b97f4a7c15ULL));
        if (v <= 1ULL) v = 2ULL;
        d_pch_type_hash[idx] = v;
    }
}

__device__ __forceinline__ bool icf_asm_str_has_directive(const char* s, uint32_t len) {
    // Reject inline asm strings that will emit IR_INLINE_ASM (and therefore always fail k_icf_verify_canons,
    // causing unnecessary serial fallback work in phase 2!).
    // Allows empty `""` barriers (`IR_ASM_BARRIER`) and simple single-instruction templates handled by
    // GPU Mini-Assembler (`pause`, `rep; nop`, `nop`, `cli`/`sti`, `lfence/mfence/sfence`, `lock`, `xchg`, `mov`, etc.).
    for (uint32_t i = 0; i + 2u < len; i++) {
        char c = s[i];
        if (c == '.') {
            char c1 = s[i + 1u], c2 = s[i + 2u];
            if ((c1 == 'p' && c2 == 'u') || (c1 == 's' && c2 == 'e') ||
                (c1 == 'q' && c2 == 'u') || (c1 == 'b' && c2 == 'y') ||
                (c1 == 'l' && c2 == 'o') || (c1 == 'w' && c2 == 'o')) {
                return true;
            }
        } else if ((c == '6' || c == '7') && s[i + 1u] == c && i + 3u < len && s[i + 3u] == ':') {
            return true;
        } else if (c == '%') {
            char c1 = s[i + 1u], c2 = s[i + 2u];
            // Segment/control/debug regs (`%%gs`, `%%fs`, `%%cr`, `%%dr`) and operand modifiers (`%P`, `%c`, `%a`, `%V`)
            if ((c1 == '%' && ((c2 == 'g' || c2 == 'f') && i + 3u < len && s[i + 3u] == 's')) ||
                (c1 == '%' && ((c2 == 'c' || c2 == 'd') && i + 3u < len && s[i + 3u] == 'r')) ||
                c1 == 'P' || c1 == 'c' || c1 == 'a' || c1 == 'V') {
                return true;
            }
        } else if (c == 'c' && s[i + 1u] == 'a' && s[i + 2u] == 'l' && i + 3u < len && s[i + 3u] == 'l') {
            return true; // `call`
        } else if ((c == 'r' || c == 'w') && s[i + 1u] == 'd' && s[i + 2u] == 'm') {
            return true; // `rdmsr`
        } else if (c == 'w' && s[i + 1u] == 'r' && s[i + 2u] == 'm') {
            return true; // `wrmsr`
        } else if (c == 'i' && s[i + 1u] == 'n' && s[i + 2u] == 'v') {
            return true; // `invlpg`/`invpcid`
        } else if (c == 'x' && s[i + 1u] == 's' && s[i + 2u] == 'a') {
            return true; // `xsave*`
        } else if (c == 'x' && s[i + 1u] == 'r' && s[i + 2u] == 's') {
            return true; // `xrstor*`
        } else if (c == 's' && s[i + 1u] == 'y' && s[i + 2u] == 's') {
            return true; // `syscall`/`sysret`
        }
    }
    return false;
}

// Unified Cross-PCH + Non-PCH pid-independent 128-bit semantic content fingerprint!
// Collapses identical `static inline` functions across ALL 20 PCHs AND non-PCH TUs to ONE canonical compilation!
__device__ inline bool icf_compute_key(
    const TokenStreamSoA& ts,
    const TokenStreamSoA& pch_ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const uint64_t* __restrict__ d_pch_type_hash,
    uint32_t pch_type_stride,
    const FuncJob& fj,
    uint64_t& out_lo,
    uint64_t& out_hi)
{
    const TuEnv& tu_env = d_envs[fj.tu_id];
    bool is_pch = ((fj.func_flags & 256u) != 0u) && (pch_ts.d_kind != nullptr);
    if (!is_pch && !(fj.func_flags & 1u)) return false;
    if (fj.tok_len < 4u || fj.tok_len > (is_pch ? 4096u : 192u)) return false;
    int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
    // Use pure PCH env for PCH reps -> 100% deterministic & immune to post-PCH TU mutations!
    const TuEnv& env = (is_pch && pid >= 0 && fj.type_id < d_pch_envs[pid].num_types) ? d_pch_envs[pid] : tu_env;
    const uint64_t* pch_th = (pid >= 0 && d_pch_type_hash && pch_type_stride > 0u)
                                 ? (d_pch_type_hash + (size_t)pid * pch_type_stride) : nullptr;
    uint32_t pch_th_lim = (pid >= 0 && pch_th)
                              ? ((d_pch_envs[pid].num_types < pch_type_stride) ? d_pch_envs[pid].num_types : pch_type_stride)
                              : 0u;
    if (fj.type_id >= env.max_types) return false;
    const TypeRec& ft = env.types[fj.type_id];
    if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;

    const TokenStreamSoA& cts = is_pch ? pch_ts : ts;
    const char* csrc = cts.d_src;
    const char* wsrc = (is_pch && &env == &d_pch_envs[pid]) ? pch_ts.d_src : ts.d_src;

    uint64_t h0 = 14695981039346656037ULL;
    uint64_t h1 = 0x243f6a8885a308d3ULL;
    // Notice: pid is intentionally NOT mixed into (h0, h1) so all 20 PCHs + non-PCH share 1 canonical key!
    icf_mix(h0, h1, (uint64_t)tu_env.compile_flags);
    icf_mix(h0, h1, (uint64_t)fj.tok_len);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1, pch_th, pch_th_lim)) return false;

    uint64_t phash[12];
    uint32_t np = ft.members_count;
    for (uint32_t i = 0; i < np; i++) {
        const FuncParamRec& pr = env.params[ft.members_start + i];
        phash[i] = pr.name_hash;
        icf_mix(h0, h1, pr.name_hash ^ ((uint64_t)pr.const_mask << 56));
        if (!icf_hash_type_deep(env, pr.type_id, 0, h0, h1, pch_th, pch_th_lim)) return false;
    }

    constexpr uint64_t H_FUNC = fnv1a_cstr("__func__");
    constexpr uint64_t H_FN   = fnv1a_cstr("__FUNCTION__");
    constexpr uint64_t H_PFN  = fnv1a_cstr("__PRETTY_FUNCTION__");

    uint32_t bs = fj.body_start, be = fj.body_end;
    uint8_t prev_k = 0;
    int str_ok_pd = 0;      // >0 inside _Static_assert(...) or asm(...) where TK_STR emits zero .rodata!
    uint8_t str_ok_mode = 0; // 1 = _Static_assert, 2 = asm
    bool pending_str_ok = false;
    uint8_t pending_mode = 0;

    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (k == TK_STATIC) return false; // local static variable -> TU-private .data/.bss symbol!

        if (k == TK_STATIC_ASSERT) {
            pending_str_ok = true;
            pending_mode = 1u;
        } else if (k == TK_ASM) {
            uint32_t q = p + 1u;
            while (q <= be) {
                uint8_t qk = __ldg(cts.d_kind + q);
                if (qk == TK_VOLATILE || qk == TK_INLINE) { q++; continue; }
                if (qk == TK_GOTO) return false;
                break;
            }
            pending_str_ok = true;
            pending_mode = 2u;
        } else if (pending_str_ok && k == TK_LPAREN) {
            pending_str_ok = false;
            str_ok_pd = 1;
            str_ok_mode = pending_mode;
        } else if (str_ok_pd > 0) {
            if (k == TK_LPAREN) str_ok_pd++;
            else if (k == TK_RPAREN) {
                str_ok_pd--;
                if (str_ok_pd == 0) str_ok_mode = 0u;
            }
        } else if (pending_str_ok && k != TK_VOLATILE && k != TK_INLINE) {
            pending_str_ok = false;
        }

        if (k == TK_STR) {
            if (str_ok_pd == 0) return false;
            uint32_t off = __ldg(cts.d_off + p), len = __ldg(cts.d_len + p);
            if (str_ok_mode == 2u && icf_asm_str_has_directive(csrc + off, len)) return false;
            icf_mix(h0, h1, ((uint64_t)k << 56) ^ fnv1a_hash(csrc + off, len) ^ ((uint64_t)__ldg(cts.d_flags + p) << 40));
            prev_k = k;
            continue;
        }

        if (k == TK_STRUCT || k == TK_UNION || k == TK_ENUM) {
            if (p + 1u <= be && __ldg(cts.d_kind + p + 1u) == TK_IDENT &&
                !(p + 2u <= be && __ldg(cts.d_kind + p + 2u) == TK_LBRACE)) {
                uint32_t toff = __ldg(cts.d_off + p + 1u), tlen = __ldg(cts.d_len + p + 1u);
                uint64_t th = __ldg(cts.d_val + p + 1u);
                int32_t tsid = tu_find_sym_ro(env, wsrc, env.tag_hash, th, csrc + toff, tlen);
                if (tsid < 0) return false;
                icf_mix(h0, h1, ((uint64_t)k << 56) ^ th);
                if (!icf_hash_type_deep(env, env.syms[tsid].type_id, 1, h0, h1, pch_th, pch_th_lim)) return false;
                p++;
                prev_k = TK_IDENT;
                continue;
            }
            icf_mix(h0, h1, ((uint64_t)k << 56) ^ 0x5711C7ULL);
            prev_k = k;
            continue;
        }

        uint64_t tv = (k == TK_INT || k == TK_CHAR || k == TK_IDENT) ? __ldg(cts.d_val + p) : 0ULL;
        uint64_t fl = (k == TK_INT || k == TK_CHAR || k == TK_FLOAT) ? (uint64_t)__ldg(cts.d_flags + p) : 0ULL;
        icf_mix(h0, h1, ((uint64_t)k << 56) ^ (fl << 44) ^ tv);

        if (k == TK_FLOAT) {
            uint32_t off = __ldg(cts.d_off + p), len = __ldg(cts.d_len + p);
            icf_mix(h0, h1, fnv1a_hash(csrc + off, len));
        } else if (k == TK_IDENT && prev_k != TK_DOT && prev_k != TK_ARROW) {
            if ((tv == H_FUNC && __ldg(cts.d_len + p) == 8u) ||
                (tv == H_FN   && __ldg(cts.d_len + p) == 12u) ||
                (tv == H_PFN  && __ldg(cts.d_len + p) == 19u)) {
                return false;
            }
            bool is_param = false;
            for (uint32_t i = 0; i < np; i++) {
                if (phash[i] == tv && tv != 0ULL) { is_param = true; break; }
            }
            if (!is_param) {
                uint32_t off = __ldg(cts.d_off + p), len = __ldg(cts.d_len + p);
                int32_t sid = tu_find_sym_ro(env, wsrc, env.sym_hash, tv, csrc + off, len);
                if (sid >= 0) {
                    const SymRec& sr = env.syms[sid];
                    if (sr.kind == SYM_ENUMVAL) {
                        icf_mix(h0, h1, (uint64_t)sr.val ^ 0xE11EULL);
                    } else if (sr.kind == SYM_TYPEDEF) {
                        icf_mix(h0, h1, (uint64_t)sr.const_mask ^ 0x7D00ULL);
                        if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1, pch_th, pch_th_lim)) return false;
                    } else if (sr.kind == SYM_FUNC) {
                        uint64_t fmeta = ((uint64_t)sr.is_inline_asm << 16) | ((uint64_t)sr.linkage << 8) |
                                         ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xF1000000ULL;
                        icf_mix(h0, h1, fmeta);
                        icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                        if (sr.is_inline_asm == 2) {
                            icf_mix(h0, h1, ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start);
                        } else if (sr.is_inline_asm == 1 || sr.is_inline_asm == 4) {
                            bool h_in_pch = (sr.body_start & 0x80000000u) != 0u;
                            const TokenStreamSoA& hts = (h_in_pch && pch_ts.d_kind) ? pch_ts : ts;
                            uint32_t hbs = sr.body_start & 0x7FFFFFFFu;
                            uint32_t hbe = sr.body_end;
                            if (hbe < hbs || hbe >= hts.total_tokens || (hbe - hbs) > 128u) return false;
                            icf_mix(h0, h1, ((uint64_t)(hbe - hbs) << 32) ^ (uint64_t)sr.val);
                            for (uint32_t hp = hbs; hp <= hbe; hp++) {
                                uint8_t hk = __ldg(hts.d_kind + hp);
                                if (hk == TK_STATIC) return false;
                                uint64_t hv = (hk == TK_INT || hk == TK_CHAR || hk == TK_IDENT) ? __ldg(hts.d_val + hp) : 0ULL;
                                if (hk == TK_STR) {
                                    uint32_t ho = __ldg(hts.d_off + hp), hl = __ldg(hts.d_len + hp);
                                    hv = fnv1a_hash(hts.d_src + ho, hl);
                                }
                                icf_mix(h0, h1, ((uint64_t)hk << 56) ^ hv);
                            }
                        }
                        if (sr.is_inline_asm != 3) {
                            if (!icf_hash_func_sig(env, sr.type_id, h0, h1, pch_th, pch_th_lim)) return false;
                        }
                    } else if (sr.kind == SYM_VAR) {
                        if (sr.type_id >= env.max_types) return false;
                        if ((sr.sym_flags & (SYMF_CONSTEXPR | SYMF_TLS)) != 0u) return false;
                        uint64_t vmeta = ((uint64_t)sr.linkage << 8) | ((uint64_t)sr.const_mask << 16) |
                                         ((uint64_t)sr.section << 24) |
                                         ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xB1000000ULL;
                        icf_mix(h0, h1, vmeta);
                        icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                        if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1, pch_th, pch_th_lim)) return false;
                    } else {
                        return false;
                    }
                }
            }
        }
        prev_k = k;
    }

    out_lo = h0 | 1ULL;
    out_hi = h1 & ~(1ULL << 63);
    return true;
}

static constexpr uint64_t ICF_PCH_REP_SENTINEL = 0xFFFFFFFFFFFFFFFEULL;

__device__ inline bool icf_opt_skip_nonleaf_inline(
    const TokenStreamSoA& cts, const TuEnv& env, const FuncJob& fj)
{
    uint32_t cfl = env.compile_flags;
    if (cf_opt_level(cfl) < 2u || (cfl & (CF_KERNEL_MODEL | CF_NO_INLINE)) != 0u) return false;
    if (fj.sym_id >= env.num_syms) return false;
    const SymRec& sym = env.syms[fj.sym_id];
    if ((sym.sym_flags & SYMF_INLINE) == 0u && (sym.pad_sym[0] & SYMF2_ALWAYS_INLINE) == 0u) return false;
    if (!cts.d_kind || fj.body_start >= fj.body_end) return false;
    uint32_t bs = fj.body_start, be = fj.body_end;
    uint8_t prev = 0u;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (k == TK_LPAREN && (prev == TK_IDENT || prev == TK_RPAREN)) return true;
        prev = k;
    }
    return false;
}

__device__ __forceinline__ uint32_t icf_ht_slot(uint64_t klo, uint64_t khi) {
    uint64_t x = (klo ^ (klo >> 32) ^ khi) * 0x9e3779b97f4a7c15ULL;
    return (uint32_t)((x ^ (x >> 32)) & (ICF_HT_CAP - 1u));
}

// Stage 1 (< 0.15ms): O(1) exact same-PCH deduplication by `(pid, body_start, body_end, compile_flags)`.
// Eliminates 95%+ of redundant PCH hashing: ONLY 1 winner per unique `(pid, body_start)` proceeds to Stage 2!
__global__ void k_icf_claim_stage1_pch(
    TokenStreamSoA pch_ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    IcfHtEntry* __restrict__ d_ht,
    uint64_t* __restrict__ d_job_keys)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    const FuncJob fj = d_jobs[jid];
    if (!(fj.func_flags & 256u) || !d_pch_envs || !d_tu_pch_id) {
        d_job_keys[jid * 2u] = 0ULL;
        return;
    }
    int32_t pid = (int32_t)d_tu_pch_id[fj.tu_id];
    if (pid < 0 || fj.tok_len < 4u || fj.tok_len > 4096u ||
        icf_opt_skip_nonleaf_inline(pch_ts, d_envs[fj.tu_id], fj)) {
        d_job_keys[jid * 2u] = 0ULL;
        return;
    }
    uint32_t cflags = d_envs[fj.tu_id].compile_flags;
    // Full splitmix64 avalanche so `(body_start, body_end)` never cancels out in the hash slot!
    uint64_t s1 = ((uint64_t)(fj.body_start + 1u) << 32) | (uint64_t)fj.body_end;
    s1 ^= ((uint64_t)(uint32_t)pid * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)cflags * 0xbf58476d1ce4e5b9ULL);
    s1 = (s1 ^ (s1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    s1 = (s1 ^ (s1 >> 27)) * 0x94d049bb133111ebULL;
    uint64_t klo = (s1 ^ (s1 >> 31)) | 1ULL;
    if (klo == ICF_PCH_REP_SENTINEL) klo ^= 2ULL;
    uint64_t khi = ((uint64_t)(uint32_t)pid) | ((uint64_t)cflags << 16) |
                   (((uint64_t)fj.body_start & 0xFFFFULL) << 47) | (1ULL << 63); // bit 63 == 1 -> Stage 1!

    uint32_t slot = icf_ht_slot(klo, khi);
    for (int pr = 0; pr < 32; pr++) {
        uint64_t prev = (uint64_t)atomicCAS((unsigned long long*)&d_ht[slot].key_lo, 0ULL, (unsigned long long)klo);
        if (prev == 0ULL) {
            d_ht[slot].key_hi    = khi;
            d_ht[slot].canon_jid = jid;
            d_ht[slot].pad       = 0u;
            d_job_keys[jid * 2u]      = ICF_PCH_REP_SENTINEL;
            d_job_keys[jid * 2u + 1u] = slot;
            return;
        }
        if (prev == klo) {
            d_job_keys[jid * 2u]      = klo;
            d_job_keys[jid * 2u + 1u] = khi;
            return;
        }
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
    d_job_keys[jid * 2u] = 0ULL;
}

// Stage 2 (< 0.4ms with O(1) precomputed PCH type hashes!): Unified pid-independent 128-bit content hash!
__global__ void k_icf_claim_stage2_cross(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const uint64_t* __restrict__ d_pch_type_hash,
    uint32_t pch_type_stride,
    const FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    IcfHtEntry* __restrict__ d_ht,
    uint64_t* __restrict__ d_job_keys)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    const FuncJob fj = d_jobs[jid];
    bool is_pch_rep = (d_job_keys[jid * 2u] == ICF_PCH_REP_SENTINEL);
    bool is_nonpch  = !(fj.func_flags & 256u) && ((fj.func_flags & 1u) != 0u);
    if (!is_pch_rep && !is_nonpch) return;
    if (is_nonpch && icf_opt_skip_nonleaf_inline(ts, d_envs[fj.tu_id], fj)) {
        d_job_keys[jid * 2u] = 0ULL;
        return;
    }

    uint32_t s1_slot = is_pch_rep ? (uint32_t)d_job_keys[jid * 2u + 1u] : UINT32_MAX;
    uint64_t klo = 0ULL, khi = 0ULL;
    if (!icf_compute_key(ts, pch_ts, d_envs, d_pch_envs, d_tu_pch_id, d_pch_type_hash, pch_type_stride, fj, klo, khi)) {
        d_job_keys[jid * 2u] = 0ULL;
        if (is_pch_rep && s1_slot < ICF_HT_CAP) {
            // Check if this PCH rep is still eligible for same-PCH ICF (no TK_STATIC, no real TK_STR, no asm goto/directive)!
            // If icf_compute_key rejected it ONLY for large struct/unsupported helper, still allow same-PCH ICF unless bad_pch!
            uint32_t bad_pch = 0u;
            if (pch_ts.d_kind != nullptr) {
                uint32_t bs = fj.body_start, be = fj.body_end;
                int str_ok_pd = 0;
                uint8_t str_ok_mode = 0u;
                bool pend = false; uint8_t pmode = 0u;
                for (uint32_t p = bs; p <= be; p++) {
                    uint8_t k = __ldg(pch_ts.d_kind + p);
                    if (k == TK_STATIC) { bad_pch = 1u; break; }
                    if (k == TK_STATIC_ASSERT) { pend = true; pmode = 1u; }
                    else if (k == TK_ASM) {
                        uint32_t q = p + 1u;
                        while (q <= be && (__ldg(pch_ts.d_kind + q) == TK_VOLATILE || __ldg(pch_ts.d_kind + q) == TK_INLINE)) q++;
                        if (q <= be && __ldg(pch_ts.d_kind + q) == TK_GOTO) { bad_pch = 1u; break; }
                        pend = true; pmode = 2u;
                    } else if (pend && k == TK_LPAREN) { pend = false; str_ok_pd = 1; str_ok_mode = pmode; }
                    else if (str_ok_pd > 0) {
                        if (k == TK_LPAREN) str_ok_pd++;
                        else if (k == TK_RPAREN) { str_ok_pd--; if (str_ok_pd == 0) str_ok_mode = 0u; }
                    } else if (pend && k != TK_VOLATILE && k != TK_INLINE) pend = false;
                    if (k == TK_STR) {
                        if (str_ok_pd == 0) { bad_pch = 1u; break; }
                        if (str_ok_mode == 2u && icf_asm_str_has_directive(pch_ts.d_src + __ldg(pch_ts.d_off + p), __ldg(pch_ts.d_len + p))) {
                            bad_pch = 1u; break;
                        }
                    }
                }
            }
            d_ht[s1_slot].pad = bad_pch;
        }
        return;
    }
    d_job_keys[jid * 2u]      = klo;
    d_job_keys[jid * 2u + 1u] = khi;

    uint32_t slot = icf_ht_slot(klo, khi);
    for (int pr = 0; pr < 32; pr++) {
        uint64_t prev = (uint64_t)atomicCAS((unsigned long long*)&d_ht[slot].key_lo, 0ULL, (unsigned long long)klo);
        if (prev == 0ULL) {
            d_ht[slot].key_hi    = khi;
            d_ht[slot].canon_jid = jid;
            d_ht[slot].pad       = 0u;
            return;
        }
        if (prev == klo) return;
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

__global__ void k_icf_assign(
    FuncJob* __restrict__ d_jobs,
    const int8_t* __restrict__ d_tu_pch_id,
    uint32_t total_funcs,
    const IcfHtEntry* __restrict__ d_ht,
    const uint64_t* __restrict__ d_job_keys,
    uint32_t* __restrict__ d_job_par_id,
    uint32_t* __restrict__ d_icf_canon,
    uint32_t* __restrict__ d_icf_stats) // [0]=pch_dups, [1]=nonpch_dups, [2]=fb_cnt
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    d_icf_canon[jid] = UINT32_MAX;
    uint64_t klo = d_job_keys[jid * 2u];
    if (klo == 0ULL || klo == ICF_PCH_REP_SENTINEL) return;
    uint64_t khi = d_job_keys[jid * 2u + 1u];

    uint32_t slot = icf_ht_slot(klo, khi);
    for (int pr = 0; pr < 32; pr++) {
        uint64_t hlo = d_ht[slot].key_lo;
        if (hlo == 0ULL) return;
        if (hlo == klo && d_ht[slot].key_hi == khi) {
            if (d_ht[slot].pad != 0u) return;
            uint32_t cid = d_ht[slot].canon_jid;
            if (cid != jid && cid < total_funcs) {
                d_icf_canon[jid] = cid;
                uint32_t extra_fl = 512u; // FJ_ICF_DUP
                if (d_tu_pch_id) {
                    int8_t dpid = d_tu_pch_id[d_jobs[jid].tu_id];
                    int8_t cpid = d_tu_pch_id[d_jobs[cid].tu_id];
                    if (dpid >= 0 && dpid == cpid && (d_jobs[jid].func_flags & 256u) && (d_jobs[cid].func_flags & 256u)) {
                        extra_fl |= 2048u; // FJ_ICF_SAME_PCH_DUP
                    }
                }
                d_jobs[jid].func_flags |= extra_fl;
                d_job_par_id[jid] = 0xFFFFFFFDu;
                atomicAdd(&d_icf_stats[(d_jobs[jid].func_flags & 256u) ? 0u : 1u], 1u);
            }
            return;
        }
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

// Flatten 2-hop Stage-1 PCH dup -> Stage-1 PCH rep -> Stage-2 global canon, and mark final `d_icf_has_dup[root] = 1`!
__global__ void k_icf_assign_flatten(
    FuncJob* __restrict__ d_jobs,
    const int8_t* __restrict__ d_tu_pch_id,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_icf_canon,
    uint8_t* __restrict__ d_icf_has_dup)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint32_t cid = d_icf_canon[jid];
    if (cid >= total_funcs) return;
    uint32_t root = cid;
    for (int hop = 0; hop < 2; hop++) {
        uint32_t nxt = d_icf_canon[root];
        if (nxt >= total_funcs || nxt == root) break;
        root = nxt;
    }
    if (root != cid) {
        d_icf_canon[jid] = root;
        // Re-check same-PCH flag against the flattened global root!
        if (d_tu_pch_id) {
            int8_t dpid = d_tu_pch_id[d_jobs[jid].tu_id];
            int8_t rpid = d_tu_pch_id[d_jobs[root].tu_id];
            if (!(dpid >= 0 && dpid == rpid && (d_jobs[jid].func_flags & 256u) && (d_jobs[root].func_flags & 256u))) {
                d_jobs[jid].func_flags &= ~2048u;
            }
        } else {
            d_jobs[jid].func_flags &= ~2048u;
        }
    }
    d_icf_has_dup[root] = 1u;
}

// 3-State Canonical Verification:
//   d_icf_ok[cid] == 0: bad (IR_INLINE_ASM, non-SYM reloc like .rodata/.data, error, empty)
//   d_icf_ok[cid] == 1: ZERO symbol references -> zero-copy share across ALL PCHs & non-PCH TUs!
//   d_icf_ok[cid] == 2: symbol refs all < can_pch_ns -> zero-copy if same PCH, full remap if cross-PCH!
//   d_icf_ok[cid] == 3: has symbol ref >= can_pch_ns -> remap >= pch_ns if same PCH, full remap if cross-PCH!
__global__ void k_icf_verify_canons(
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint8_t* __restrict__ d_icf_has_dup,
    uint8_t* __restrict__ d_icf_ok,
    uint32_t total_funcs)
{
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t cid = wid; cid < total_funcs; cid += stride) {
        if (!d_icf_has_dup[cid]) continue;
        const FuncJob& fj = d_jobs[cid];
        const TuEnv& env = d_envs[fj.tu_id];
        int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
        uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
        const IrFuncMeta fm = d_meta[cid];
        uint32_t bad = (fj.error_code != 0 || fm.ir_len == 0u) ? 1u : 0u;
        uint32_t has_sym = 0u;
        uint32_t has_post_pch = 0u;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = lane; k < fm.ir_len && !bad; k += 32u) {
            const IrOp o = ops[k];
            // IR_ASM_BARRIER and IR_CLABEL are 0-byte TU-independent no-ops in x86 lowering when IR_INLINE_ASM is absent!
            if (o.op == IR_INLINE_ASM) {
                bad = 1u;
            } else if (o.op == IR_LEA_RIP_RELOC) {
                if (o.r2 != REL_SYM) {
                    bad = 1u; // rodata / data / bss offset is TU-local!
                } else {
                    uint32_t sid = (uint32_t)o.imm;
                    if (sid >= env.num_syms) bad = 1u;
                    else {
                        has_sym = 1u;
                        if (sid >= pch_ns) has_post_pch = 1u;
                    }
                }
            } else if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S) {
                uint32_t sid = (uint32_t)o.imm;
                if (sid >= env.num_syms) bad = 1u;
                else {
                    has_sym = 1u;
                    if (sid >= pch_ns) has_post_pch = 1u;
                }
            }
        }
        bool any_bad      = (__ballot_sync(0xFFFFFFFFu, bad != 0u) != 0u);
        bool any_sym      = (__ballot_sync(0xFFFFFFFFu, has_sym != 0u) != 0u);
        bool any_post_pch = (__ballot_sync(0xFFFFFFFFu, has_post_pch != 0u) != 0u);
        if (lane == 0u) {
            d_icf_ok[cid] = any_bad ? 0u : (!any_sym ? 1u : (any_post_pch ? 3u : 2u));
        }
    }
}

__global__ void k_icf_resolve_dups(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    uint32_t* __restrict__ d_icf_fb,
    uint32_t* __restrict__ d_icf_fb_cnt,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_icf_fb_keys)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if (!(fj.func_flags & 512u)) return;
    uint32_t cid = d_icf_canon[jid];
    uint8_t ok = (cid < total_funcs) ? d_icf_ok[cid] : 0u;
    if (ok == 1u) {
        d_meta[jid] = d_meta[cid];
        return;
    }
    if (ok == 2u || ok == 3u) {
        int32_t dup_pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
        int32_t can_pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[d_jobs[cid].tu_id] : -1;
        bool same_pch = (dup_pid >= 0 && dup_pid == can_pid);
        if (ok == 2u && same_pch) {
            d_meta[jid] = d_meta[cid];
            return;
        }
        uint32_t remap_min_sid = same_pch ? d_pch_envs[dup_pid].num_syms : 0u;
        const TuEnv& dup_env = d_envs[fj.tu_id];
        const TuEnv& can_env = d_envs[d_jobs[cid].tu_id];
        bool is_kern = (dup_env.compile_flags & CF_KERNEL_MODEL) != 0;
        const IrFuncMeta fm = d_meta[cid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        bool all_ok = true;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp o = ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                uint32_t csid = (uint32_t)o.imm;
                if (csid >= remap_min_sid) {
                    int32_t dsid = icf_remap_sym(can_env, dup_env, d_src, csid);
                    if (dsid < 0) { all_ok = false; break; }
                    if (!is_kern && o.op != IR_CALL_SYM) {
                        const SymRec& csr = can_env.syms[csid];
                        const SymRec& dsr = dup_env.syms[dsid];
                        bool c_loc = (csr.linkage == LINK_STATIC || (csr.is_defined && csr.section != SEC_UNDEF));
                        bool d_loc = (dsr.linkage == LINK_STATIC || (dsr.is_defined && dsr.section != SEC_UNDEF));
                        if (c_loc != d_loc) { all_ok = false; break; }
                    }
                }
            }
        }
        if (all_ok) {
            d_meta[jid] = fm;
            return;
        }
    }
    fj.func_flags &= ~(512u | 2048u);
    uint32_t pos = atomicAdd(d_icf_fb_cnt, 1u);
    d_icf_fb[pos] = jid;
    if (d_icf_fb_keys) {
        d_icf_fb_keys[pos] = (fj.body_end >= fj.body_start) ? (fj.body_end - fj.body_start + 1u) : 1u;
    }
}

__global__ void k_icf_mark_keep(
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint32_t fl = d_jobs[jid].func_flags;
    if ((fl & 512u) && (fl & 4u)) {
        uint32_t cid = d_icf_canon[jid];
        if (cid < total_funcs) atomicOr(&d_jobs[cid].func_flags, 1024u); // FJ_ICF_KEEP_IR
    }
}

__global__ void k_icf_scatter_code(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if ((fj.func_flags & 512u) && !(fj.func_flags & 16u)) {
        uint32_t cid = d_icf_canon[jid];
        const FuncJob& cj = d_jobs[cid];
        fj.code_off    = cj.code_off;
        fj.code_len    = cj.code_len;
        fj.error_code  = cj.error_code;
        d_meta[jid].ir_off           = d_meta[cid].ir_off;
        d_meta[jid].ir_len           = d_meta[cid].ir_len;
        d_meta[jid].used_callee_mask = d_meta[cid].used_callee_mask;
        d_meta[jid].callee_save_base = d_meta[cid].callee_save_base;
        uint8_t ok = d_icf_ok[cid];
        int32_t dup_pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
        int32_t can_pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[cj.tu_id] : -1;
        bool same_pch = (dup_pid >= 0 && dup_pid == can_pid);
        bool need_remap = (ok == 3u) || (ok == 2u && !same_pch);
        if (need_remap && cj.reloc_count > 0u) {
            uint32_t roff = atomicAdd(d_reloc_bump, cj.reloc_count);
            if (roff + cj.reloc_count <= reloc_arena_cap) {
                const TuEnv& dup_env = d_envs[fj.tu_id];
                const TuEnv& can_env = d_envs[cj.tu_id];
                uint32_t remap_min_sid = same_pch ? d_pch_envs[dup_pid].num_syms : 0u;
                for (uint32_t r = 0; r < cj.reloc_count; r++) {
                    RelocRec rr = d_reloc_arena[cj.reloc_off + r];
                    if (rr.target_kind == REL_SYM && rr.target_id >= remap_min_sid) {
                        int32_t dsid = icf_remap_sym(can_env, dup_env, d_src, rr.target_id);
                        if (dsid >= 0) rr.target_id = (uint32_t)dsid;
                    }
                    d_reloc_arena[roff + r] = rr;
                }
                fj.reloc_off   = roff;
                fj.reloc_count = cj.reloc_count;
            } else {
                fj.reloc_off   = 0;
                fj.reloc_count = 0;
                fj.error_code  = -99;
            }
        } else {
            fj.reloc_off   = cj.reloc_off;
            fj.reloc_count = cj.reloc_count;
        }
    }
}

__global__ void k_icf_clear_dead_canons(
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if ((fj.func_flags & 16u) && (fj.func_flags & 1024u)) {
        fj.code_len = 0;
        fj.reloc_count = 0;
        d_meta[jid].ir_len = 0;
    }
}

} // namespace

namespace arch_d {

void launch_icf_claim(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const TuEnv* d_envs, const TuEnv* d_pch_envs, const int8_t* d_tu_pch_id,
    const FuncJob* d_jobs, uint32_t total_funcs,
    IcfHtEntry* d_ht, uint64_t* d_job_keys,
    uint64_t* d_pch_type_hash, uint32_t num_pchs, uint32_t pch_type_stride)
{
    if (total_funcs == 0u) return;
    if (d_pch_envs && d_pch_type_hash && num_pchs > 0u && pch_type_stride > 0u) {
        uint32_t tot_t = num_pchs * pch_type_stride;
        k_icf_hash_pch_types<<<(tot_t + 255u) / 256u, 256>>>(
            d_pch_envs, num_pchs, pch_type_stride, d_pch_type_hash);
    }
    uint32_t blks = (total_funcs + 255u) / 256u;
    k_icf_claim_stage1_pch<<<blks, 256>>>(
        pch_ts, d_envs, d_pch_envs, d_tu_pch_id, d_jobs, total_funcs, d_ht, d_job_keys);
    k_icf_claim_stage2_cross<<<blks, 256>>>(
        ts, pch_ts, d_envs, d_pch_envs, d_tu_pch_id, d_pch_type_hash, pch_type_stride,
        d_jobs, total_funcs, d_ht, d_job_keys);
}

void launch_icf_assign(
    FuncJob* d_jobs, const int8_t* d_tu_pch_id, uint32_t total_funcs,
    const IcfHtEntry* d_ht, const uint64_t* d_job_keys,
    uint32_t* d_job_par_id, uint32_t* d_icf_canon,
    uint8_t* d_icf_has_dup, uint32_t* d_icf_stats)
{
    if (total_funcs == 0u) return;
    uint32_t blks = (total_funcs + 255u) / 256u;
    k_icf_assign<<<blks, 256>>>(
        d_jobs, d_tu_pch_id, total_funcs, d_ht, d_job_keys, d_job_par_id, d_icf_canon, d_icf_stats);
    k_icf_assign_flatten<<<blks, 256>>>(
        d_jobs, d_tu_pch_id, total_funcs, d_icf_canon, d_icf_has_dup);
}

void launch_icf_verify_canons(
    uint32_t warp_blocks,
    const TuEnv* d_envs, const TuEnv* d_pch_envs, const int8_t* d_tu_pch_id,
    const FuncJob* d_jobs, const IrOp* d_ir_arena, const IrFuncMeta* d_meta,
    const uint8_t* d_icf_has_dup, uint8_t* d_icf_ok, uint32_t total_funcs)
{
    if (total_funcs == 0u) return;
    k_icf_verify_canons<<<warp_blocks, 128>>>(
        d_envs, d_pch_envs, d_tu_pch_id, d_jobs, d_ir_arena, d_meta, d_icf_has_dup, d_icf_ok, total_funcs);
}

void launch_icf_resolve_dups(
    const char* d_src, const TuEnv* d_envs, const TuEnv* d_pch_envs,
    const int8_t* d_tu_pch_id, FuncJob* d_jobs,
    const IrOp* d_ir_arena, IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon, const uint8_t* d_icf_ok,
    uint32_t* d_icf_fb, uint32_t* d_icf_fb_cnt, uint32_t total_funcs,
    uint32_t* d_icf_fb_keys)
{
    if (total_funcs == 0u) return;
    k_icf_resolve_dups<<<(total_funcs + 255u) / 256u, 256>>>(
        d_src, d_envs, d_pch_envs, d_tu_pch_id, d_jobs, d_ir_arena, d_meta,
        d_icf_canon, d_icf_ok, d_icf_fb, d_icf_fb_cnt, total_funcs, d_icf_fb_keys);
}

void launch_icf_mark_keep(
    FuncJob* d_jobs, const uint32_t* d_icf_canon, uint32_t total_funcs)
{
    if (total_funcs == 0u) return;
    k_icf_mark_keep<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, d_icf_canon, total_funcs);
}

void launch_icf_scatter_code(
    const char* d_src, const TuEnv* d_envs, const TuEnv* d_pch_envs,
    const int8_t* d_tu_pch_id, FuncJob* d_jobs, IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon, const uint8_t* d_icf_ok,
    RelocRec* d_reloc_arena, uint32_t* d_reloc_bump, uint32_t reloc_arena_cap,
    uint32_t total_funcs)
{
    if (total_funcs == 0u) return;
    k_icf_scatter_code<<<(total_funcs + 255u) / 256u, 256>>>(
        d_src, d_envs, d_pch_envs, d_tu_pch_id, d_jobs, d_meta,
        d_icf_canon, d_icf_ok, d_reloc_arena, d_reloc_bump, reloc_arena_cap, total_funcs);
}

void launch_icf_clear_dead_canons(
    FuncJob* d_jobs, IrFuncMeta* d_meta, uint32_t total_funcs)
{
    if (total_funcs == 0u) return;
    k_icf_clear_dead_canons<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, d_meta, total_funcs);
}

} // namespace arch_d
