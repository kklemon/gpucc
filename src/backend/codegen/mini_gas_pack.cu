#include "backend/codegen/mini_gas_pack.hpp"
#include "core/dev_utils.cuh"
#include "backend/shared/type_pool.cuh"

namespace {

__device__ __forceinline__ void mini_sym_name_slice(
    const TuEnv& env, const char* d_src, uint32_t sid, const char*& ptr, uint32_t& len)
{
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    if (sid >= nsyms) { ptr = "__gpucc_unk"; len = 11; return; }
    const SymRec& s = env.syms[sid];
    if (s.asm_name_len > 0) { ptr = tu_str_ptr(env, d_src, s.asm_name_off); len = s.asm_name_len; return; }
    ptr = tu_str_ptr(env, d_src, s.name_off);
    len = s.name_len;
}

__global__ void k_check_real_asm(
    const TuEnv* __restrict__ d_envs,
    uint32_t num_tus,
    uint32_t* __restrict__ d_flags) // [0]=mini_cnt, [1]=full_cnt
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t h = d_envs[tu].has_real_asm;
    if (h == 1u) atomicAdd(d_flags + 0, 1u);
    else if (h == 2u) atomicAdd(d_flags + 1, 1u);
}

__global__ void k_mini_gas_count(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus,
    uint32_t* __restrict__ d_asm_cnts,
    arch_d::MiniTuCounts* __restrict__ d_cnts)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;
    const TuEnv& env = d_envs[tu];
    uint32_t has_asm = env.has_real_asm;
    if (has_asm != 1u) {
        if (tid == 0u) {
            if (d_asm_cnts && has_asm == 2u) atomicAdd(d_asm_cnts + 1, 1u);
            d_cnts[tu] = arch_d::MiniTuCounts{0, 0, 0, 0, 0, 0, env.compile_flags, has_asm};
        }
        return;
    }

    __shared__ uint32_t s_tot[6];
    if (tid < 6u) s_tot[tid] = 0u;
    __syncthreads();

    if (tid == 0u) {
        if (d_asm_cnts) atomicAdd(d_asm_cnts + 0, 1u);
        uint32_t top_b = 0u;
        for (uint32_t k = 0; k < env.num_top_asms && k < 64u; k++) top_b += env.top_asm_lens[k];
        s_tot[5] = top_b;
        s_tot[4] = top_b;
    }

    const TuDesc& td = d_tus[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t ncs   = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : 0u;

    uint32_t lf = 0u, la = 0u, lops = 0u, lstr = 0u, lasm = 0u;

    for (uint32_t j = tid; j < td.func_count; j += 256u) {
        uint32_t gidx = td.func_start + j;
        const FuncJob& fj = d_jobs[gidx];
        if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;
        lf++;
        const char* p; uint32_t l;
        mini_sym_name_slice(env, d_src, fj.sym_id, p, l);
        lstr += l;
        if (fj.sym_id < nsyms) {
            uint8_t sec = env.syms[fj.sym_id].section;
            if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < ncs) {
                lstr += env.custom_secs[sec - SEC_FIRST_CUSTOM].name_len;
            }
        }
        const IrFuncMeta& fm = d_meta[gidx];
        lops += fm.ir_len;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp& o = ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                lstr += l;
            } else if (o.op == IR_CLABEL) {
                lstr += (uint32_t)(o.imm >> 32);
            } else if (o.op == IR_INLINE_ASM) {
                lasm += (uint32_t)(o.imm >> 32);
            }
        }
    }

    for (uint32_t s = tid; s < nsyms; s += 256u) {
        if (__ldg(&env.syms[s].is_alias) == 0u) continue;
        const SymRec& sym = env.syms[s];
        if (sym.alias_len == 0u) continue;
        const char* anm = tu_str_ptr(env, d_src, sym.alias_off);
        int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(anm, sym.alias_len), anm, sym.alias_len);
        if (tsid >= 0 && (uint32_t)tsid < nsyms && (env.syms[tsid].is_referenced & 8u)) {
            la++;
            const char* p; uint32_t l;
            mini_sym_name_slice(env, d_src, s, p, l);
            lstr += l + sym.alias_len;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        lf   += __shfl_down_sync(0xFFFFFFFFu, lf,   off);
        la   += __shfl_down_sync(0xFFFFFFFFu, la,   off);
        lops += __shfl_down_sync(0xFFFFFFFFu, lops, off);
        lstr += __shfl_down_sync(0xFFFFFFFFu, lstr, off);
        lasm += __shfl_down_sync(0xFFFFFFFFu, lasm, off);
    }
    if (lane == 0u) {
        if (lf)   atomicAdd(&s_tot[0], lf);
        if (la)   atomicAdd(&s_tot[1], la);
        if (lops) atomicAdd(&s_tot[2], lops);
        if (lstr) atomicAdd(&s_tot[3], lstr);
        if (lasm) atomicAdd(&s_tot[4], lasm);
    }
    __syncthreads();
    if (tid == 0u) {
        d_cnts[tu] = arch_d::MiniTuCounts{s_tot[0], s_tot[1], s_tot[2], s_tot[3], s_tot[4], s_tot[5], env.compile_flags, 1u};
    }
}

__global__ void k_mini_gas_pack(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus,
    const arch_d::MiniTuCounts* __restrict__ d_cnts,
    const arch_d::MiniTuCounts* __restrict__ d_offs,
    host_asm::MiniFuncDesc* __restrict__ d_funcs,
    host_asm::MiniAliasDesc* __restrict__ d_aliases,
    IrOp* __restrict__ d_ops,
    char* __restrict__ d_strs,
    char* __restrict__ d_asms)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    const TuEnv& env = d_envs[tu];
    if (env.has_real_asm != 1u) return;
    if (d_cnts && d_cnts[tu].n_funcs == 0u && d_cnts[tu].n_aliases == 0u && d_cnts[tu].n_top_asm_bytes == 0u) return;

    __shared__ uint32_t s_pos[5];
    if (tid == 0u) {
        s_pos[0] = d_offs[tu].n_funcs;
        s_pos[1] = d_offs[tu].n_aliases;
        s_pos[2] = d_offs[tu].n_ops;
        s_pos[3] = d_offs[tu].n_str_bytes;
        uint32_t mpos = d_offs[tu].n_asm_bytes;
        for (uint32_t k = 0; k < env.num_top_asms && k < 64u; k++) {
            uint32_t aoff = env.top_asm_offs[k];
            uint32_t alen = env.top_asm_lens[k];
            if (aoff + alen <= env.asm_text_cap) {
                for (uint32_t i = 0; i < alen; i++) d_asms[mpos + i] = env.asm_text[aoff + i];
            }
            mpos += alen;
        }
        s_pos[4] = mpos;
    }
    __syncthreads();

    const TuDesc& td = d_tus[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t ncs   = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : 0u;

    for (uint32_t j = tid; j < td.func_count; j += 256u) {
        uint32_t gidx = td.func_start + j;
        const FuncJob& fj = d_jobs[gidx];
        if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;

        const char* fn_p; uint32_t fn_l;
        mini_sym_name_slice(env, d_src, fj.sym_id, fn_p, fn_l);
        uint32_t sc_len = 0;
        const char* sc_p = nullptr;
        uint8_t link = LINK_STATIC, weak = 0;
        if (fj.sym_id < nsyms) {
            const SymRec& fs = env.syms[fj.sym_id];
            link = fs.linkage;
            weak = fs.is_weak;
            if (fs.section >= SEC_FIRST_CUSTOM && (uint32_t)(fs.section - SEC_FIRST_CUSTOM) < ncs) {
                const CustomSecRec& cs = env.custom_secs[fs.section - SEC_FIRST_CUSTOM];
                sc_len = cs.name_len;
                sc_p = tu_str_ptr(env, d_src, cs.name_off);
            }
        }

        const IrFuncMeta& fm = d_meta[gidx];
        const IrOp* src_ops = d_ir_arena + fm.ir_off;
        uint32_t need_str = fn_l + sc_len;
        uint32_t need_asm = 0u;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp& o = src_ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                need_str += l;
            } else if (o.op == IR_CLABEL) {
                need_str += (uint32_t)(o.imm >> 32);
            } else if (o.op == IR_INLINE_ASM) {
                need_asm += (uint32_t)(o.imm >> 32);
            }
        }

        uint32_t my_fpos = atomicAdd(&s_pos[0], 1u);
        uint32_t my_opos = (fm.ir_len > 0u) ? atomicAdd(&s_pos[2], fm.ir_len) : d_offs[tu].n_ops;
        uint32_t my_spos = (need_str > 0u)  ? atomicAdd(&s_pos[3], need_str)  : d_offs[tu].n_str_bytes;
        uint32_t my_mpos = (need_asm > 0u)  ? atomicAdd(&s_pos[4], need_asm)  : d_offs[tu].n_asm_bytes;

        auto push_str = [&](const char* src, uint32_t len) -> uint32_t {
            uint32_t o = my_spos;
            for (uint32_t i = 0; i < len; i++) d_strs[my_spos + i] = src[i];
            my_spos += len;
            return o;
        };

        uint32_t nm_off = push_str(fn_p, fn_l);
        uint32_t sc_off = (sc_len > 0u) ? push_str(sc_p, sc_len) : 0u;

        uint32_t op_start = my_opos;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            IrOp o = src_ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                uint32_t so = push_str(p, l);
                o.imm = ((uint64_t)l << 32) | (uint64_t)so;
            } else if (o.op == IR_CLABEL) {
                uint32_t loff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t llen = (uint32_t)(o.imm >> 32);
                uint32_t so = push_str(tu_str_ptr(env, d_src, loff), llen);
                o.imm = ((uint64_t)llen << 32) | (uint64_t)so;
            } else if (o.op == IR_INLINE_ASM) {
                uint32_t aoff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t alen = (uint32_t)(o.imm >> 32);
                uint32_t mo = my_mpos;
                if (aoff + alen <= env.asm_text_cap) {
                    for (uint32_t i = 0; i < alen; i++) d_asms[my_mpos + i] = env.asm_text[aoff + i];
                }
                my_mpos += alen;
                o.imm = ((uint64_t)alen << 32) | (uint64_t)mo;
            }
            d_ops[my_opos++] = o;
        }

        host_asm::MiniFuncDesc fd{};
        fd.sym_id           = fj.sym_id;
        fd.name_off         = nm_off;
        fd.name_len         = fn_l;
        fd.sec_off          = sc_off;
        fd.sec_len          = sc_len;
        fd.op_off           = op_start;
        fd.op_len           = fm.ir_len;
        fd.linkage          = link;
        fd.is_weak          = weak;
        fd.used_callee_mask = fm.used_callee_mask;
        fd.callee_save_base = fm.callee_save_base;
        d_funcs[my_fpos] = fd;
    }

    // Skip scanning all nsyms (~32K SymRecs/TU!) when count pass found 0 aliases in this TU!
    if (!d_cnts || d_cnts[tu].n_aliases > 0u) {
        for (uint32_t s = tid; s < nsyms; s += 256u) {
            if (__ldg(&env.syms[s].is_alias) == 0u) continue;
            const SymRec& sym = env.syms[s];
            if (sym.alias_len == 0u) continue;
            const char* anm = tu_str_ptr(env, d_src, sym.alias_off);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(anm, sym.alias_len), anm, sym.alias_len);
            if (tsid >= 0 && (uint32_t)tsid < nsyms && (env.syms[tsid].is_referenced & 8u)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, s, p, l);
                uint32_t my_apos = atomicAdd(&s_pos[1], 1u);
                uint32_t my_spos = atomicAdd(&s_pos[3], l + sym.alias_len);
                uint32_t no = my_spos;
                for (uint32_t i = 0; i < l; i++) d_strs[my_spos + i] = p[i];
                my_spos += l;
                uint32_t to = my_spos;
                for (uint32_t i = 0; i < sym.alias_len; i++) d_strs[my_spos + i] = anm[i];
                d_aliases[my_apos] = host_asm::MiniAliasDesc{no, l, to, sym.alias_len, sym.linkage, sym.is_weak, 0};
            }
        }
    }
}

} // namespace

namespace arch_d {

void launch_check_real_asm(
    const TuEnv* d_envs,
    uint32_t num_tus,
    uint32_t* d_flags,
    cudaStream_t stream)
{
    k_check_real_asm<<<(num_tus + 63u) / 64u, 64, 0, stream>>>(d_envs, num_tus, d_flags);
}

void launch_mini_gas_count(
    const char* d_src,
    const TuDesc* d_tus,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const IrOp* d_ir_arena,
    const IrFuncMeta* d_meta,
    uint32_t num_tus,
    uint32_t* d_asm_cnts,
    MiniTuCounts* d_cnts,
    cudaStream_t stream)
{
    k_mini_gas_count<<<num_tus, 256, 0, stream>>>(d_src, d_tus, d_envs, d_jobs, d_ir_arena, d_meta, num_tus, d_asm_cnts, d_cnts);
}

void launch_mini_gas_pack(
    const char* d_src,
    const TuDesc* d_tus,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const IrOp* d_ir_arena,
    const IrFuncMeta* d_meta,
    uint32_t num_tus,
    const MiniTuCounts* d_cnts,
    const MiniTuCounts* d_offs,
    host_asm::MiniFuncDesc* d_funcs,
    host_asm::MiniAliasDesc* d_aliases,
    IrOp* d_ops,
    char* d_strs,
    char* d_asms,
    cudaStream_t stream)
{
    k_mini_gas_pack<<<num_tus, 256, 0, stream>>>(
        d_src, d_tus, d_envs, d_jobs, d_ir_arena, d_meta, num_tus,
        d_cnts, d_offs, d_funcs, d_aliases, d_ops, d_strs, d_asms);
}

} // namespace arch_d
