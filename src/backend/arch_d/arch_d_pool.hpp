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

    void release_all() {
        types.release(); fields.release(); params.release(); syms.release();
        shash.release(); thash.release(); rodata.release(); data.release();
        drelocs.release(); synth.release(); envs.release();
        csecs.release(); cdata.release(); asm_text.release();
        raw_jobs.release(); fcnt.release(); foff.release(); decl_scratches.release();
        deferred_decls.release(); deferred_structs.release(); deferred_inits.release();
        def_claimed.release(); live_def_idx.release(); slow_structs.release(); pend_a.release(); pend_b.release();
        giant_tus.release(); tu_giant_idx.release(); pre_items.release(); pre_cnts.release();
        jobs.release(); raw_flat_jobs.release(); job_alive.release();
        front_a.release(); front_b.release(); live_cnt.release(); live_off.release();
        keys_in.release(); keys_out.release(); vals_in.release(); vals_out.release();
        ir_arena.release(); meta.release(); bumps.release(); scratches.release();
        ir_to_byte.release(); code_arena.release(); reloc_arena.release();
        elf_out.release(); elf_szs.release(); elf_offs.release();
        sym_map.release(); elf_buf.release(); cub_tmp.release(); opt_scratch.release();
        mini_cnts.release(); mini_offs.release(); mini_funcs.release();
        mini_aliases.release(); mini_ops.release(); mini_strs.release(); mini_asms.release();
        parse_trace.release(); opt_trace.release(); sm_heavy.release(); pch_memo.release();
        par_funcs.release(); par_chunks.release(); job_par_id.release();
        par_ctrl.release(); par_fallback.release(); par_sched.release();
        icf_ht.release(); icf_keys.release(); icf_canon.release();
        icf_has_dup.release(); icf_ok.release(); icf_fb.release(); icf_stats.release();
        lean_buf.release(); lean_stats.release();
        ir_loc.release(); dbg_func_meta.release(); dbg_vars.release(); line_samples.release();
        if (ev0) { cudaEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { cudaEventDestroy(ev1); ev1 = nullptr; }
    }
};

extern ArchDPool g_arch_d_pool;

} // namespace arch_d
