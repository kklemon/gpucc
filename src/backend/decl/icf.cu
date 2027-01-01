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
    const TuEnv& env, uint32_t tid, int depth, uint64_t& h0, uint64_t& h1)
{
    if (tid >= env.max_types || depth > 2) return false;
    const TypeRec& t = env.types[tid];
    uint64_t meta = ((uint64_t)t.kind) | ((uint64_t)t.is_unsigned << 8) |
                    ((uint64_t)t.addr_space << 16) | ((uint64_t)t.is_variadic << 24) |
                    ((uint64_t)t.size << 32);
    icf_mix(h0, h1, meta);
    icf_mix(h0, h1, ((uint64_t)t.align << 32) | (uint64_t)t.members_count);
    if (t.kind == TY_PTR) {
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1);
    }
    if (t.kind == TY_ARRAY) {
        icf_mix(h0, h1, (uint64_t)t.array_len ^ 0xA11AULL);
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1);
    }
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        if (t.members_count > 48u || t.size == 0u) return false;
        if (t.members_start + t.members_count > env.max_fields) return false;
        for (uint32_t i = 0; i < t.members_count; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            icf_mix(h0, h1, f.name_hash);
            uint64_t fm = ((uint64_t)f.offset) | ((uint64_t)f.bit_offset << 32) | ((uint64_t)f.bit_width << 48);
            icf_mix(h0, h1, fm);
            if (!icf_hash_type_deep(env, f.type_id, depth + 1, h0, h1)) return false;
        }
        return true;
    }
    if (t.kind == TY_FUNC) return false;
    return true;
}

__device__ inline bool icf_hash_func_sig(const TuEnv& env, uint32_t ftid, uint64_t& h0, uint64_t& h1) {
    if (ftid >= env.max_types) return false;
    const TypeRec& ft = env.types[ftid];
    if (ft.kind != TY_FUNC || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;
    icf_mix(h0, h1, ((uint64_t)ft.is_variadic << 16) | (uint64_t)ft.members_count | 0xF0C00000ULL);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1)) return false;
    for (uint32_t i = 0; i < ft.members_count; i++) {
        if (!icf_hash_type_deep(env, env.params[ft.members_start + i].type_id, 0, h0, h1)) return false;
    }
    return true;
}

__device__ __forceinline__ bool icf_is_func_magic_ident(const char* s, uint32_t len) {
    if (len == 8u) {
        return s[0]=='_' && s[1]=='_' && s[2]=='f' && s[3]=='u' && s[4]=='n' && s[5]=='c' && s[6]=='_' && s[7]=='_';
    }
    if (len == 12u) {
        return s[0]=='_' && s[1]=='_' && s[2]=='F' && s[3]=='U' && s[4]=='N' && s[5]=='C' &&
               s[6]=='T' && s[7]=='I' && s[8]=='O' && s[9]=='N' && s[10]=='_' && s[11]=='_';
    }
    if (len == 19u) {
        return s[0]=='_' && s[1]=='_' && s[2]=='P' && s[3]=='R' && s[4]=='E' && s[5]=='T' && s[6]=='T' &&
               s[7]=='Y' && s[8]=='_' && s[9]=='F' && s[10]=='U' && s[11]=='N' && s[12]=='C' && s[13]=='T' &&
               s[14]=='I' && s[15]=='O' && s[16]=='N' && s[17]=='_' && s[18]=='_';
    }
    return false;
}

__device__ inline bool icf_compute_key(
    const TokenStreamSoA& ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob& fj,
    uint64_t& out_lo,
    uint64_t& out_hi,
    bool& out_is_pch)
{
    const TuEnv& env = d_envs[fj.tu_id];
    int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
    uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;

    // Case 1: PCH-resident function (`FJ_IN_PCH_TS`) -> O(1) exact token-range key (up to 1024 toks)!
    if ((fj.func_flags & 256u) != 0u) {
        if (pid < 0 || fj.sym_id >= pch_ns || fj.tok_len > 1024u) return false;
        out_lo = ((uint64_t)(fj.body_start + 1u) << 32) | ((uint64_t)fj.body_end ^ ((uint64_t)(uint32_t)pid * 0x9e3779b1u));
        out_hi = ((uint64_t)(uint32_t)pid) | ((uint64_t)env.compile_flags << 16) | (1ULL << 63);
        out_is_pch = true;
        return true;
    }

    // Case 2: Non-PCH `static inline` function -> 128-bit deep signature + token + symbol fingerprint!
    // Supports post-PCH external/static function calls & global variables via zero-copy code + reloc remapping!
    if (!(fj.func_flags & 1u) || fj.tok_len < 4u || fj.tok_len > 1024u) return false;
    if (fj.type_id >= env.max_types) return false;
    const TypeRec& ft = env.types[fj.type_id];
    if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;

    uint64_t h0 = 14695981039346656037ULL;
    uint64_t h1 = 0x243f6a8885a308d3ULL;
    icf_mix(h0, h1, (uint64_t)(uint32_t)(pid + 2));
    icf_mix(h0, h1, (uint64_t)env.compile_flags);
    icf_mix(h0, h1, (uint64_t)fj.tok_len);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1)) return false;

    uint64_t phash[12];
    uint32_t np = ft.members_count;
    for (uint32_t i = 0; i < np; i++) {
        const FuncParamRec& pr = env.params[ft.members_start + i];
        phash[i] = pr.name_hash;
        icf_mix(h0, h1, pr.name_hash);
        if (!icf_hash_type_deep(env, pr.type_id, 0, h0, h1)) return false;
    }

    uint32_t bs = fj.body_start, be = fj.body_end;
    uint8_t prev_k = 0;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_ASM || k == TK_STATIC || k == TK_STR ||
            k == TK_ENUM || k == TK_TYPEOF || k == TK_GENERIC) {
            return false;
        }
        if (k == TK_STRUCT || k == TK_UNION) {
            if (p + 1u <= be && __ldg(ts.d_kind + p + 1u) == TK_IDENT &&
                !(p + 2u <= be && __ldg(ts.d_kind + p + 2u) == TK_LBRACE)) {
                uint32_t toff = __ldg(ts.d_off + p + 1u), tlen = __ldg(ts.d_len + p + 1u);
                uint64_t th = __ldg(ts.d_val + p + 1u);
                int32_t tsid = tu_find_sym_ro(env, ts.d_src, env.tag_hash, th, ts.d_src + toff, tlen);
                if (tsid < 0) return false;
                icf_mix(h0, h1, ((uint64_t)k << 56) ^ th);
                if (!icf_hash_type_deep(env, env.syms[tsid].type_id, 0, h0, h1)) return false;
                p++;
                prev_k = TK_IDENT;
                continue;
            }
            return false;
        }
        uint64_t tv = (k == TK_INT || k == TK_CHAR || k == TK_IDENT) ? __ldg(ts.d_val + p) : 0ULL;
        icf_mix(h0, h1, ((uint64_t)k << 56) ^ tv);
        if (k == TK_FLOAT) {
            uint32_t off = __ldg(ts.d_off + p), len = __ldg(ts.d_len + p);
            icf_mix(h0, h1, fnv1a_hash(ts.d_src + off, len));
        } else if (k == TK_IDENT && prev_k != TK_DOT && prev_k != TK_ARROW) {
            bool is_param = false;
            for (uint32_t i = 0; i < np; i++) {
                if (phash[i] == tv && tv != 0ULL) { is_param = true; break; }
            }
            if (!is_param) {
                uint32_t off = __ldg(ts.d_off + p), len = __ldg(ts.d_len + p);
                if (icf_is_func_magic_ident(ts.d_src + off, len)) return false;
                int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, tv, ts.d_src + off, len);
                if (sid >= 0) {
                    const SymRec& sr = env.syms[sid];
                    if ((uint32_t)sid < pch_ns) {
                        if (sr.kind == SYM_FUNC && (sr.is_inline_asm == 1 || sr.is_inline_asm == 4)) return false;
                        icf_mix(h0, h1, ((uint64_t)sid << 8) | (uint64_t)sr.is_inline_asm | ((uint64_t)sr.kind << 4));
                        if (sr.kind == SYM_ENUMVAL) icf_mix(h0, h1, (uint64_t)sr.val);
                        else if (sr.is_inline_asm == 2) icf_mix(h0, h1, ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start);
                    } else {
                        if (sr.kind == SYM_ENUMVAL) {
                            icf_mix(h0, h1, (uint64_t)sr.val ^ 0xE11EULL);
                        } else if (sr.kind == SYM_TYPEDEF) {
                            if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1)) return false;
                        } else if (sr.kind == SYM_FUNC) {
                            if (sr.is_inline_asm == 1 || sr.is_inline_asm == 4) return false;
                            uint64_t fmeta = ((uint64_t)sr.is_inline_asm << 16) | ((uint64_t)sr.linkage << 8) |
                                             ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xF1000000ULL;
                            icf_mix(h0, h1, fmeta);
                            icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                            if (sr.is_inline_asm == 2) {
                                icf_mix(h0, h1, ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start);
                            }
                            if (sr.is_inline_asm != 3) {
                                if (!icf_hash_func_sig(env, sr.type_id, h0, h1)) return false;
                            }
                        } else if (sr.kind == SYM_VAR) {
                            if (sr.type_id >= env.max_types || env.types[sr.type_id].addr_space != 0) return false;
                            uint64_t vmeta = ((uint64_t)sr.linkage << 8) |
                                             ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xB1000000ULL;
                            icf_mix(h0, h1, vmeta);
                            icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                            if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1)) return false;
                        } else {
                            return false;
                        }
                    }
                }
            }
        }
        prev_k = k;
    }

    out_lo = h0 | 1ULL;
    out_hi = h1 & ~(1ULL << 63);
    out_is_pch = false;
    return true;
}

__global__ void k_icf_claim(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    IcfHtEntry* __restrict__ d_ht,
    uint64_t* __restrict__ d_job_keys) // [2 * jid] = key_lo, [2 * jid + 1] = key_hi (0 = ineligible)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint64_t klo = 0ULL, khi = 0ULL;
    bool is_pch = false;
    const FuncJob fj = d_jobs[jid];
    if (!(fj.func_flags & (1u | 256u)) ||
        !icf_compute_key(ts, d_envs, d_pch_envs, d_tu_pch_id, fj, klo, khi, is_pch)) {
        d_job_keys[jid * 2u] = 0ULL;
        return;
    }
    d_job_keys[jid * 2u]      = klo;
    d_job_keys[jid * 2u + 1u] = khi;

    uint32_t slot = (uint32_t)((klo ^ (klo >> 32) ^ khi) & (ICF_HT_CAP - 1u));
    for (int pr = 0; pr < 32; pr++) {
        uint64_t prev = (uint64_t)atomicCAS((unsigned long long*)&d_ht[slot].key_lo, 0ULL, (unsigned long long)klo);
        if (prev == 0ULL) {
            d_ht[slot].key_hi    = khi;
            d_ht[slot].canon_jid = jid;
            // ONLY 1 winning thread per unique PCH body checks for TK_ASM/TK_STR/TK_STATIC/TK_EXTERN,
            // __func__, post-PCH symbol lookups, and token-inlined inline-asm PCH callees (is_inline_asm == 1 or 4)!
            uint32_t bad_pch = 0u;
            if (is_pch && pch_ts.d_kind != nullptr) {
                const TuEnv& env = d_envs[fj.tu_id];
                int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
                uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
                uint32_t bs = fj.body_start, be = fj.body_end;
                uint8_t prev_k = 0u;
                for (uint32_t p = bs; p <= be; p++) {
                    uint8_t k = __ldg(pch_ts.d_kind + p);
                    if (k == TK_ASM || k == TK_STR || k == TK_STATIC || k == TK_EXTERN) { bad_pch = 1u; break; }
                    if (k == TK_IDENT && prev_k != TK_DOT && prev_k != TK_ARROW) {
                        uint32_t off = __ldg(pch_ts.d_off + p), len = __ldg(pch_ts.d_len + p);
                        if (pch_ts.d_src && icf_is_func_magic_ident(pch_ts.d_src + off, len)) { bad_pch = 1u; break; }
                        if (env.sym_hash && pch_ts.d_src) {
                            uint64_t tv = __ldg(pch_ts.d_val + p);
                            int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, tv, pch_ts.d_src + off, len);
                            if (sid >= 0) {
                                if ((uint32_t)sid >= pch_ns) { bad_pch = 1u; break; }
                                const SymRec& sr = env.syms[sid];
                                if (sr.kind == SYM_FUNC && (sr.is_inline_asm == 1 || sr.is_inline_asm == 4)) {
                                    bad_pch = 1u;
                                    break;
                                }
                            }
                        }
                    }
                    prev_k = k;
                }
            }
            d_ht[slot].pad = bad_pch;
            return;
        }
        if (prev == klo) return; // someone already claimed this key_lo; Pass 2 verifies key_hi!
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

__global__ void k_icf_assign(
    FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    const IcfHtEntry* __restrict__ d_ht,
    const uint64_t* __restrict__ d_job_keys,
    uint32_t* __restrict__ d_job_par_id,
    uint32_t* __restrict__ d_icf_canon,
    uint8_t* __restrict__ d_icf_has_dup,
    uint32_t* __restrict__ d_icf_stats) // [0]=pch_dups, [1]=nonpch_dups, [2]=fb_cnt
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    d_icf_canon[jid] = UINT32_MAX;
    uint64_t klo = d_job_keys[jid * 2u];
    if (klo == 0ULL) return;
    uint64_t khi = d_job_keys[jid * 2u + 1u];

    uint32_t slot = (uint32_t)((klo ^ (klo >> 32) ^ khi) & (ICF_HT_CAP - 1u));
    for (int pr = 0; pr < 32; pr++) {
        uint64_t hlo = d_ht[slot].key_lo;
        if (hlo == 0ULL) return;
        if (hlo == klo && d_ht[slot].key_hi == khi) {
            if (d_ht[slot].pad != 0u) return; // PCH body has TK_ASM/TK_STR/TK_STATIC -> skip ICF!
            uint32_t cid = d_ht[slot].canon_jid;
            if (cid != jid && cid < total_funcs) {
                d_icf_canon[jid] = cid;
                d_jobs[jid].func_flags |= 512u; // FJ_ICF_DUP
                d_job_par_id[jid] = 0xFFFFFFFDu;
                d_icf_has_dup[cid] = 1u;
                atomicAdd(&d_icf_stats[(khi >> 63) ? 0u : 1u], 1u);
            }
            return;
        }
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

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
        uint32_t remap = 0u;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = lane; k < fm.ir_len && !bad; k += 32u) {
            const IrOp o = ops[k];
            if (o.op == IR_INLINE_ASM || o.op == IR_CLABEL) {
                bad = 1u;
            } else if (o.op == IR_LEA_RIP_RELOC) {
                if (o.r2 != REL_SYM) {
                    bad = 1u; // rodata / data / bss offset is TU-local!
                } else {
                    uint32_t sid = (uint32_t)o.imm;
                    if (sid >= env.num_syms) bad = 1u;
                    else if (sid >= pch_ns) remap = 1u;
                }
            } else if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S) {
                uint32_t sid = (uint32_t)o.imm;
                if (sid >= env.num_syms) bad = 1u;
                else if (sid >= pch_ns) remap = 1u;
            }
        }
        bool any_bad   = (__ballot_sync(0xFFFFFFFFu, bad != 0u) != 0u);
        bool any_remap = (__ballot_sync(0xFFFFFFFFu, remap != 0u) != 0u);
        if (lane == 0u) d_icf_ok[cid] = any_bad ? 0u : (any_remap ? 2u : 1u);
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
    if (ok == 2u) {
        // Verify every post-PCH sym_id referenced by canonical IR resolves with matching linkage in dup TU!
        const TuEnv& dup_env = d_envs[fj.tu_id];
        const TuEnv& can_env = d_envs[d_jobs[cid].tu_id];
        int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
        uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
        bool is_kern = (dup_env.compile_flags & CF_KERNEL_MODEL) != 0;
        const IrFuncMeta fm = d_meta[cid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        bool all_ok = true;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp o = ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                uint32_t csid = (uint32_t)o.imm;
                if (csid >= pch_ns) {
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
    fj.func_flags &= ~512u;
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
        if (d_icf_ok[cid] == 2u && cj.reloc_count > 0u) {
            uint32_t roff = atomicAdd(d_reloc_bump, cj.reloc_count);
            if (roff + cj.reloc_count <= reloc_arena_cap) {
                const TuEnv& dup_env = d_envs[fj.tu_id];
                const TuEnv& can_env = d_envs[cj.tu_id];
                int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
                uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
                for (uint32_t r = 0; r < cj.reloc_count; r++) {
                    RelocRec rr = d_reloc_arena[cj.reloc_off + r];
                    if (rr.target_kind == REL_SYM && rr.target_id >= pch_ns) {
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
    IcfHtEntry* d_ht, uint64_t* d_job_keys)
{
    if (total_funcs == 0u) return;
    k_icf_claim<<<(total_funcs + 255u) / 256u, 256>>>(
        ts, pch_ts, d_envs, d_pch_envs, d_tu_pch_id, d_jobs, total_funcs, d_ht, d_job_keys);
}

void launch_icf_assign(
    FuncJob* d_jobs, uint32_t total_funcs,
    const IcfHtEntry* d_ht, const uint64_t* d_job_keys,
    uint32_t* d_job_par_id, uint32_t* d_icf_canon,
    uint8_t* d_icf_has_dup, uint32_t* d_icf_stats)
{
    if (total_funcs == 0u) return;
    k_icf_assign<<<(total_funcs + 255u) / 256u, 256>>>(
        d_jobs, total_funcs, d_ht, d_job_keys, d_job_par_id, d_icf_canon, d_icf_has_dup, d_icf_stats);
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
