#pragma once
#include "core/dev_utils.cuh"
#include "core/types.hpp"
#include <cuda_runtime.h>

namespace arch_d {

struct ArchDPool {
    // Per-TU symbol/type/data slabs
    DevBuf types, fields, params, syms, shash, thash;
    DevBuf rodata, data, drelocs, synth, envs;
    DevBuf csecs, cdata, asm_text;

    // Phase 3 Decl / Giant-TU prescan / Deferred structs, funcs, inits
    DevBuf raw_jobs, fcnt, foff, decl_scratches, deferred_decls, deferred_structs, deferred_inits;
    DevBuf def_claimed, live_def_idx, slow_structs, pend_a, pend_b;
    DevBuf giant_tus, tu_giant_idx, pre_items, pre_cnts;

    // Post-Decl BFS / Classify / LPT Sort
    DevBuf jobs, raw_flat_jobs, job_alive, front_a, front_b, live_cnt, live_off;
    DevBuf keys_in, keys_out, vals_in, vals_out;
    DevBuf pch_memo;

    // Parse-to-IR + Intra-function parallel split + Lean + ICF
    DevBuf ir_arena, meta, bumps, scratches;
    DevBuf parse_trace, opt_trace, sm_heavy;
    DevBuf par_funcs, par_chunks, job_par_id, par_ctrl, par_fallback, par_sched;
    DevBuf icf_ht, icf_keys, icf_canon, icf_has_dup, icf_ok, icf_fb, icf_stats;
    DevBuf lean_buf, lean_stats;

    // Lowering / ELF / Mini-GAS / CUB / Optimizer scratch
    DevBuf ir_to_byte, code_arena, reloc_arena;
    DevBuf elf_out, elf_szs, elf_offs, sym_map, elf_buf, cub_tmp, opt_scratch;
    DevBuf mini_cnts, mini_offs, mini_funcs, mini_aliases, mini_ops, mini_strs, mini_asms;
    // Optional debug capture sidecars (allocated ONLY when CF_DEBUG_INFO is set!)
    DevBuf ir_loc, dbg_func_meta, dbg_vars, line_samples;

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    void init_events() {
        if (!ev0) CUDA_CHECK(cudaEventCreate(&ev0));
        if (!ev1) CUDA_CHECK(cudaEventCreate(&ev1));
    }

    size_t total_cap_bytes() const {
        return types.cap + fields.cap + params.cap + syms.cap +
               shash.cap + thash.cap + rodata.cap + data.cap +
               drelocs.cap + synth.cap + envs.cap +
               csecs.cap + cdata.cap + asm_text.cap +
               raw_jobs.cap + fcnt.cap + foff.cap + decl_scratches.cap +
               deferred_decls.cap + deferred_structs.cap + deferred_inits.cap +
               def_claimed.cap + live_def_idx.cap + slow_structs.cap + pend_a.cap + pend_b.cap +
               giant_tus.cap + tu_giant_idx.cap + pre_items.cap + pre_cnts.cap +
               jobs.cap + raw_flat_jobs.cap + job_alive.cap +
               front_a.cap + front_b.cap + live_cnt.cap + live_off.cap +
               keys_in.cap + keys_out.cap + vals_in.cap + vals_out.cap +
               ir_arena.cap + meta.cap + bumps.cap + scratches.cap +
               ir_to_byte.cap + code_arena.cap + reloc_arena.cap +
               elf_out.cap + elf_szs.cap + elf_offs.cap +
               sym_map.cap + elf_buf.cap + cub_tmp.cap + opt_scratch.cap +
               mini_cnts.cap + mini_offs.cap + mini_funcs.cap +
               mini_aliases.cap + mini_ops.cap + mini_strs.cap + mini_asms.cap +
               parse_trace.cap + opt_trace.cap + sm_heavy.cap + pch_memo.cap +
               par_funcs.cap + par_chunks.cap + job_par_id.cap +
               par_ctrl.cap + par_fallback.cap + par_sched.cap +
               icf_ht.cap + icf_keys.cap + icf_canon.cap +
               icf_has_dup.cap + icf_ok.cap + icf_fb.cap + icf_stats.cap +
               lean_buf.cap + lean_stats.cap +
               ir_loc.cap + dbg_func_meta.cap + dbg_vars.cap + line_samples.cap;
    }

    static void release_pooled_buf(DevBuf& b) {
        if (b.ptr) {
            cudaFreeAsync(b.ptr, 0);
            b.ptr = nullptr;
            b.cap = 0;
        }
    }

    void release_all() {
        CUDA_CHECK(cudaStreamSynchronize(0));
        release_pooled_buf(types); release_pooled_buf(fields); release_pooled_buf(params); release_pooled_buf(syms);
        release_pooled_buf(shash); release_pooled_buf(thash); release_pooled_buf(rodata); release_pooled_buf(data);
        release_pooled_buf(drelocs); release_pooled_buf(synth); release_pooled_buf(envs);
        release_pooled_buf(csecs); release_pooled_buf(cdata); release_pooled_buf(asm_text);
        release_pooled_buf(raw_jobs); release_pooled_buf(fcnt); release_pooled_buf(foff); release_pooled_buf(decl_scratches);
        release_pooled_buf(deferred_decls); release_pooled_buf(deferred_structs); release_pooled_buf(deferred_inits);
        release_pooled_buf(def_claimed); release_pooled_buf(live_def_idx); release_pooled_buf(slow_structs); release_pooled_buf(pend_a); release_pooled_buf(pend_b);
        release_pooled_buf(giant_tus); release_pooled_buf(tu_giant_idx); release_pooled_buf(pre_items); release_pooled_buf(pre_cnts);
        release_pooled_buf(jobs); release_pooled_buf(raw_flat_jobs); release_pooled_buf(job_alive);
        release_pooled_buf(front_a); release_pooled_buf(front_b); release_pooled_buf(live_cnt); release_pooled_buf(live_off);
        release_pooled_buf(keys_in); release_pooled_buf(keys_out); release_pooled_buf(vals_in); release_pooled_buf(vals_out);
        release_pooled_buf(ir_arena); release_pooled_buf(meta); release_pooled_buf(bumps); release_pooled_buf(scratches);
        release_pooled_buf(ir_to_byte); release_pooled_buf(code_arena); release_pooled_buf(reloc_arena);
        release_pooled_buf(elf_out); release_pooled_buf(elf_szs); release_pooled_buf(elf_offs);
        release_pooled_buf(sym_map); release_pooled_buf(elf_buf); release_pooled_buf(cub_tmp); release_pooled_buf(opt_scratch);
        release_pooled_buf(mini_cnts); release_pooled_buf(mini_offs); release_pooled_buf(mini_funcs);
        release_pooled_buf(mini_aliases); release_pooled_buf(mini_ops); release_pooled_buf(mini_strs); release_pooled_buf(mini_asms);
        release_pooled_buf(parse_trace); release_pooled_buf(opt_trace); release_pooled_buf(sm_heavy); release_pooled_buf(pch_memo);
        release_pooled_buf(par_funcs); release_pooled_buf(par_chunks); release_pooled_buf(job_par_id);
        release_pooled_buf(par_ctrl); release_pooled_buf(par_fallback); release_pooled_buf(par_sched);
        release_pooled_buf(icf_ht); release_pooled_buf(icf_keys); release_pooled_buf(icf_canon);
        release_pooled_buf(icf_has_dup); release_pooled_buf(icf_ok); release_pooled_buf(icf_fb); release_pooled_buf(icf_stats);
        release_pooled_buf(lean_buf); release_pooled_buf(lean_stats);
        release_pooled_buf(ir_loc); release_pooled_buf(dbg_func_meta); release_pooled_buf(dbg_vars); release_pooled_buf(line_samples);
        CUDA_CHECK(cudaStreamSynchronize(0));
        if (ev0) { cudaEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { cudaEventDestroy(ev1); ev1 = nullptr; }
    }
};

extern ArchDPool g_arch_d_pool;

} // namespace arch_d
