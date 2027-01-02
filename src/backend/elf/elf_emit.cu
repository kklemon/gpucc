#include "backend/elf/elf_emit.hpp"
#include "core/dev_utils.cuh"
#include "core/elf_format.hpp"
#include "backend/shared/type_pool.cuh"
#include <cstddef>
#include <mutex>

static constexpr uint32_t ELF_KEPT_SMEM_CAP = 4096u;
static_assert(offsetof(SymRec, kind) == 20u, "SymRec::kind offset");
static_assert(offsetof(SymRec, linkage) == 21u, "SymRec::linkage offset");
static_assert(offsetof(SymRec, section) == 22u, "SymRec::section offset");
static_assert(offsetof(SymRec, is_defined) == 23u, "SymRec::is_defined offset");
static_assert(offsetof(SymRec, is_referenced) == 24u, "SymRec::is_referenced offset");
static_assert(offsetof(SymRec, is_weak) == 25u, "SymRec::is_weak offset");
static_assert(offsetof(SymRec, is_alias) == 26u, "SymRec::is_alias offset");

// ============================================================
// Parallel GPU ELF64 Relocatable Object (.o) Builder
// ============================================================
// Emits standard Linux x86-64 ELF64 `.o` object files directly in GPU VRAM!
// Supports arbitrary __attribute__((section("..."))) custom sections (code, rodata,
// data, nobits), STB_WEAK, __attribute__((alias("..."))), and per-section .rela.<sec>!
//
// Fully Parallel 3-Stage Architecture (256-thread/TU + 82-SM Warp-Per-Function):
//   Stage 1 (k_elf_layout_tus <<<num_tus, 256>>>):
//     256-thread parallel function layout + reloc-offset scan, parallel custom data relocs,
//     and fused single-pass parallel symbol/strtab counting + alias resolution.
//   Stage 2A (k_elf_emit_tus <<<num_tus, 256>>>):
//     256-thread parallel .symtab + .strtab + sym_map via packed block prefix sum
//     with aligned 64-bit stores (3x STG.E.64 per Sym/Rela instead of 24 byte stores!),
//     parallel .rela.data, and vectorized 128-bit uint4 .rodata/.data copies.
//   Stage 2B (k_elf_emit_funcs <<<(num_jobs+3)/4, 128>>>):
//     Global 82-SM 1-warp-per-function coalesced machine code copy & .rela.text emission.

using Elf64_Ehdr_Dev = elf64::Ehdr;
using Elf64_Shdr_Dev = elf64::Shdr;
using Elf64_Sym_Dev  = elf64::Sym;
using Elf64_Rela_Dev = elf64::Rela;

// ============================================================
// Warp & 256-Thread Block Collective Primitives
// ============================================================
__device__ __forceinline__ uint32_t elf_warp_inc_sum(uint32_t v) {
    uint32_t lane = threadIdx.x & 31u;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= (uint32_t)off) v += n;
    }
    return v;
}

__device__ __forceinline__ uint32_t elf_warp_reduce_sum(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t elf_warp_reduce_max(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t n = __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (n > v) v = n;
    }
    return v;
}

// 256-thread (8-warp) exclusive prefix sum; caller must __syncthreads() before reusing s_warp
__device__ __forceinline__ uint32_t elf_block_exc_sum_256(
    uint32_t v, uint32_t* s_warp, uint32_t& block_total)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t inc  = elf_warp_inc_sum(v);
    if (lane == 31u) s_warp[wid] = inc;
    __syncthreads();
    if (wid == 0u) {
        uint32_t wv = (lane < 8u) ? s_warp[lane] : 0u;
        uint32_t wi = elf_warp_inc_sum(wv);
        if (lane < 8u) s_warp[lane] = wi;
    }
    __syncthreads();
    uint32_t w_off = (wid > 0u) ? s_warp[wid - 1u] : 0u;
    block_total = s_warp[7];
    return (inc - v) + w_off;
}

// Aligned 64-bit writers (3x STG.E.64 instead of 24x packed byte stores!)
__device__ __forceinline__ void elf_write_sym_64(
    Elf64_Sym_Dev* base, uint32_t idx,
    uint32_t st_name, uint8_t st_info, uint8_t st_other, uint16_t st_shndx,
    uint64_t st_value, uint64_t st_size)
{
    uint64_t* dst64 = (uint64_t*)(base + idx);
    uint64_t w0 = (uint64_t)st_name
                | ((uint64_t)st_info  << 32)
                | ((uint64_t)st_other << 40)
                | ((uint64_t)st_shndx << 48);
    dst64[0] = w0;
    dst64[1] = st_value;
    dst64[2] = st_size;
}

__device__ __forceinline__ void elf_write_rela_64(
    Elf64_Rela_Dev* base, uint32_t idx,
    uint64_t r_offset, uint64_t r_info, int64_t r_addend)
{
    uint64_t* dst64 = (uint64_t*)(base + idx);
    dst64[0] = r_offset;
    dst64[1] = r_info;
    dst64[2] = (uint64_t)r_addend;
}

__device__ __forceinline__ void elf_resolve_reloc(
    const RelocRec& rr, const uint32_t* __restrict__ sym_map,
    uint32_t& elf_sym, int64_t& addend)
{
    elf_sym = 0;
    addend = rr.addend;
    if (rr.target_kind == REL_SYM) {
        elf_sym = __ldg(sym_map + rr.target_id);
    } else if (rr.target_kind == REL_RODATA) {
        elf_sym = ELF_SEC_RODATA;
        addend += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_DATA) {
        elf_sym = ELF_SEC_DATA;
        addend += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_BSS) {
        elf_sym = ELF_SEC_BSS;
        addend += (int64_t)rr.target_id;
    }
}

// Vectorized 128-bit / 32-bit block copy (handles arbitrary src/dst alignment safely!)
__device__ __forceinline__ void elf_copy_block(
    uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint32_t len)
{
    if (len == 0u) return;
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        uint32_t n16 = len >> 4;
        uint4* d4 = (uint4*)dst;
        const uint4* s4 = (const uint4*)src;
        for (uint32_t i = tid; i < n16; i += bsz) d4[i] = s4[i];
        uint32_t rem = n16 << 4;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        const uint32_t* s1 = (const uint32_t*)src;
        for (uint32_t i = tid; i < n4; i += bsz) d1[i] = s1[i];
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else if (((uintptr_t)dst & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        for (uint32_t i = tid; i < n4; i += bsz) {
            const uint8_t* p = src + (i << 2);
            d1[i] = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                  | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        }
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else {
        for (uint32_t i = tid; i < len; i += bsz) dst[i] = src[i];
    }
}

// Vectorized 32-lane warp copy (dst is always 16B-aligned for .text functions!)
__device__ __forceinline__ void elf_copy_warp(
    uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint32_t len, uint32_t lane)
{
    if (len == 0u) return;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        uint32_t n16 = len >> 4;
        uint4* d4 = (uint4*)dst;
        const uint4* s4 = (const uint4*)src;
        for (uint32_t i = lane; i < n16; i += 32u) d4[i] = s4[i];
        uint32_t rem = n16 << 4;
        for (uint32_t i = rem + lane; i < len; i += 32u) dst[i] = src[i];
    } else if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        const uint32_t* s1 = (const uint32_t*)src;
        for (uint32_t i = lane; i < n4; i += 32u) d1[i] = s1[i];
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + lane; i < len; i += 32u) dst[i] = src[i];
    } else if (((uintptr_t)dst & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        for (uint32_t i = lane; i < n4; i += 32u) {
            const uint8_t* p = src + (i << 2);
            d1[i] = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                  | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        }
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + lane; i < len; i += 32u) dst[i] = src[i];
    } else {
        for (uint32_t i = lane; i < len; i += 32u) dst[i] = src[i];
    }
}

__device__ __forceinline__ bool elf_should_keep_sym(const SymRec& s) {
    uint8_t kind = s.kind;
    uint8_t link = s.linkage;
    if ((kind != SYM_VAR && kind != SYM_FUNC) || link == LINK_LOCAL) return false;
    if (s.is_defined || s.section != SEC_UNDEF || s.is_alias || s.is_weak) {
        return true;
    }
    return (s.is_referenced & 0x80u) != 0u;
}

__device__ __forceinline__ void elf_mark_reloc_sym(TuEnv& env, uint32_t nsyms, const RelocRec& rr) {
    if (rr.target_kind == REL_SYM && rr.target_id < nsyms) {
        uint8_t* p = &env.syms[rr.target_id].is_referenced;
        if ((*p & 0x80u) == 0u) {
            atomicOr(reinterpret_cast<uint32_t*>(p), 0x80u);
        }
    }
}

// ============================================================
// Stage 1: Block-Parallel Per-TU ELF64 Layout (<<<num_tus, 256>>>)
// ============================================================
static __global__ void k_elf_layout_tus(
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t num_jobs,
    const RelocRec* __restrict__ d_reloc_arena,
    const char* __restrict__ d_src,
    ElfOutputDesc* __restrict__ d_out,
    uint32_t* __restrict__ d_tu_elf_sizes,
    uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;

    const TuDesc& td = d_tus[tu];
    TuEnv& env = d_envs[tu];
    if (env.has_real_asm == 2u) {
        if (tid == 0u) {
            d_out[tu] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            d_tu_elf_sizes[tu] = 0;
        }
        return;
    }

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_text_off;
    __shared__ uint32_t s_trelocs;
    __shared__ uint32_t s_drelocs;
    __shared__ uint32_t s_has_cust_exec;
    __shared__ uint32_t s_any_alias;
    __shared__ uint32_t s_kept_cnt;
    __shared__ uint32_t s_csec_size[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_csec_reloc[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_csec_align[MAX_CUSTOM_SECS_TU];
    __shared__ uint8_t  s_csec_exec[MAX_CUSTOM_SECS_TU];
    // Chunk scratch for rare custom-exec function chunks (3 KB SMEM total)
    __shared__ uint32_t s_fn_len[256];
    __shared__ uint32_t s_fn_rcnt[256];
    __shared__ uint32_t s_fn_off[256];
    __shared__ uint32_t s_fn_roff[256];
    __shared__ uint8_t  s_fn_sec[256]; // 0=skip, 1=std .text, >=5=custom sec

    if (tid == 0u) {
        s_text_off = 0u;
        s_trelocs = 0u;
        s_drelocs = 0u;
        s_has_cust_exec = 0u;
        s_any_alias = 0u;
        s_kept_cnt = 0u;
    }
    for (uint32_t c = tid; c < nc; c += 256u) {
        s_csec_size[c]  = 0u;
        s_csec_reloc[c] = 0u;
        s_csec_align[c] = env.custom_secs[c].align;
        s_csec_exec[c]  = env.custom_secs[c].is_exec;
    }
    uint32_t nsyms_init = env.num_syms;
    __syncthreads();

    // 1. Assign 16-byte aligned code offsets & exact reloc offsets for all functions!
    uint32_t fc = td.func_count;
    uint32_t fs_base = td.func_start;
    for (uint32_t base = 0u; base < fc; base += 256u) {
        uint32_t j = base + tid;
        uint32_t sym_id = 0u;
        uint32_t clen = 0u;
        uint32_t rcnt = 0u;
        uint8_t  fsec = 0u; // 0=skip, 1=std .text, >=5=custom

        if (j < fc) {
            FuncJob& fj = d_jobs[fs_base + j];
            uint32_t ff = fj.func_flags;
            if (!(ff & 16u)) {
                sym_id = fj.sym_id;
                if (ff & 64u) {
                    // Hybrid GPU-ELF + Mini-GAS: Mini-GAS defines this FJ_HAS_ASM function!
                    // Preserve -fvisibility=* default before clearing is_defined so elf_merge carries st_other!
                    if (env.syms[sym_id].is_defined && env.syms[sym_id].linkage != LINK_STATIC) {
                        uint8_t dvis = cf_default_stv(env.compile_flags);
                        if (dvis != 0u && (env.syms[sym_id].pad_sym[0] & SYMF2_VIS_EXPLICIT) == 0u) {
                            sym_vis_apply(env.syms[sym_id].pad_sym[0], dvis, 1u);
                        }
                    }
                    env.syms[sym_id].is_defined = 0;
                    env.syms[sym_id].section = SEC_UNDEF;
                } else {
                    clen = fj.code_len;
                    rcnt = fj.reloc_count;
                    if (d_reloc_arena && rcnt > 0u) {
                        const RelocRec* fr = d_reloc_arena + fj.reloc_off;
                        for (uint32_t rk = 0u; rk < rcnt; rk++) {
                            elf_mark_reloc_sym(env, nsyms_init, fr[rk]);
                        }
                    }
                    uint8_t sec = env.syms[sym_id].section;
                    if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) {
                        fsec = sec;
                    } else {
                        fsec = SEC_TEXT;
                    }
                }
            }
        }

        int any_cust = __syncthreads_or(fsec >= SEC_FIRST_CUSTOM);
        if (!any_cust) {
            // Fast 256-thread parallel path (100% of zlib/SQLite/FFmpeg & 95%+ of Linux chunks!)
            uint32_t cur_base     = (s_text_off + 15u) & ~15u;
            uint32_t trelocs_base = s_trelocs;
            uint32_t alen  = (fsec == SEC_TEXT) ? ((clen + 15u) & ~15u) : 0u;
            uint32_t rc_in = (fsec == SEC_TEXT) ? rcnt : 0u;
            uint32_t tot_a = 0u, tot_r = 0u;
            uint32_t ex_a = elf_block_exc_sum_256(alen, s_warp, tot_a);
            __syncthreads();
            uint32_t ex_r = elf_block_exc_sum_256(rc_in, s_warp, tot_r);
            __syncthreads();

            uint32_t my_end = 0u;
            if (fsec == SEC_TEXT) {
                uint32_t my_off = cur_base + ex_a;
                my_end = my_off + clen;
                FuncJob& fj = d_jobs[fs_base + j];
                fj.text_sec_off = my_off;
                fj.error_code   = (int32_t)(trelocs_base + ex_r); // exact .rela.text start slot!
                SymRec& fs = env.syms[sym_id];
                fs.val        = (int64_t)my_off;
                fs.section    = SEC_TEXT;
                fs.is_defined = 1;
            }
            // Exact text_off = max_{active}(my_off + clen) (handles code_len==0 bit-identically!)
            uint32_t wmax = elf_warp_reduce_max(my_end);
            if ((tid & 31u) == 0u && wmax > 0u) atomicMax(&s_text_off, wmax);
            if (tid == 0u) s_trelocs = trelocs_base + tot_r;
            __syncthreads();
        } else {
            // Rare custom-exec chunk: SMEM-resident sequential scan (exact alignments, ~0.5us!)
            s_fn_sec[tid]  = fsec;
            s_fn_len[tid]  = clen;
            s_fn_rcnt[tid] = rcnt;
            __syncthreads();
            if (tid == 0u) {
                uint32_t chunk_n = (fc - base < 256u) ? (fc - base) : 256u;
                uint32_t toff = s_text_off;
                uint32_t trel = s_trelocs;
                for (uint32_t k = 0u; k < chunk_n; k++) {
                    uint8_t sc = s_fn_sec[k];
                    if (sc == 0u) continue;
                    if (sc >= SEC_FIRST_CUSTOM) {
                        uint32_t cidx = (uint32_t)(sc - SEC_FIRST_CUSTOM);
                        uint32_t al = (s_csec_align[cidx] >= 16u) ? s_csec_align[cidx] : 16u;
                        uint32_t sz = (s_csec_size[cidx] + al - 1u) & ~(al - 1u);
                        s_fn_off[k]  = sz;
                        s_fn_roff[k] = s_csec_reloc[cidx];
                        s_csec_size[cidx]  = sz + s_fn_len[k];
                        s_csec_reloc[cidx] += s_fn_rcnt[k];
                        s_csec_exec[cidx]  = 1;
                        if (s_csec_align[cidx] < 16u) s_csec_align[cidx] = 16u;
                        s_has_cust_exec = 1u;
                    } else {
                        toff = (toff + 15u) & ~15u;
                        s_fn_off[k]  = toff;
                        s_fn_roff[k] = trel;
                        toff += s_fn_len[k];
                        trel += s_fn_rcnt[k];
                    }
                }
                s_text_off = toff;
                s_trelocs  = trel;
            }
            __syncthreads();
            if (fsec != 0u) {
                uint32_t my_off = s_fn_off[tid];
                FuncJob& fj = d_jobs[fs_base + j];
                fj.text_sec_off = my_off;
                fj.error_code   = (int32_t)s_fn_roff[tid];
                SymRec& fs = env.syms[sym_id];
                fs.val        = (int64_t)my_off;
                fs.section    = fsec;
                fs.is_defined = 1;
            }
            __syncthreads();
        }
    }

    // 2. Pack custom data/bss section items sequentially with alignment (ncd <= 512)
    uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                   ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
    if (ncd > 0u && tid == 0u) {
        for (uint32_t i = 0u; i < ncd; i++) {
            CustomDataItem& it = env.cdata_items[i];
            if (it.sec_idx >= nc) continue;
            uint32_t cidx = it.sec_idx;
            uint32_t al = it.align ? it.align : 1u;
            if (al > s_csec_align[cidx]) s_csec_align[cidx] = al;
            uint32_t sz = (s_csec_size[cidx] + al - 1u) & ~(al - 1u);
            it.sec_off = sz;
            if (it.sym_id < env.num_syms) {
                env.syms[it.sym_id].val = (int64_t)sz;
            }
            s_csec_size[cidx] = sz + it.size;
        }
    }
    __syncthreads();

    // 3. Count .rela.data vs custom section data relocs & map custom data reloc offsets!
    uint32_t ndr = env.num_data_relocs;
    if (nc == 0u) {
        if (tid == 0u) s_drelocs = ndr;
        for (uint32_t r = tid; r < ndr; r += 256u) {
            elf_mark_reloc_sym(env, nsyms_init, env.data_relocs[r]);
        }
    } else if (ndr > 0u) {
        uint32_t my_dr = 0u;
        for (uint32_t r = tid; r < ndr; r += 256u) {
            RelocRec& rr = env.data_relocs[r];
            elf_mark_reloc_sym(env, nsyms_init, rr);
            if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) {
                uint8_t cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                atomicAdd(&s_csec_reloc[cidx], 1u);
                for (uint32_t i = 0u; i < ncd; i++) {
                    const CustomDataItem& it = env.cdata_items[i];
                    if (it.sec_idx == cidx && it.data_off != UINT32_MAX &&
                        rr.offset >= it.data_off && rr.offset < it.data_off + it.size) {
                        rr.offset = it.sec_off + (rr.offset - it.data_off);
                        break;
                    }
                }
            } else {
                my_dr++;
            }
        }
        uint32_t wdr = elf_warp_reduce_sum(my_dr);
        if ((tid & 31u) == 0u && wdr > 0u) atomicAdd(&s_drelocs, wdr);
    }
    __syncthreads();

    // Write back updated custom section descriptors
    for (uint32_t c = tid; c < nc; c += 256u) {
        env.custom_secs[c].size      = s_csec_size[c];
        env.custom_secs[c].reloc_cnt = s_csec_reloc[c];
        env.custom_secs[c].align     = s_csec_align[c];
        env.custom_secs[c].is_exec   = s_csec_exec[c];
    }

    // 4 & 5 FUSED: Single-pass ILP-2 32b-coalesced alias resolution + ELF symbol/strtab counting +
    //              section alignment max + compact kept-sym list emission into sym_map!
    uint32_t nsyms = env.num_syms;
    uint32_t* sym_map = (d_sym_to_elf_all && max_syms_per_tu > 0u)
                        ? (d_sym_to_elf_all + (size_t)tu * max_syms_per_tu) : nullptr;
    uint32_t my_loc = 0u, my_glb = 0u, my_str = 0u;
    uint32_t my_alias = 0u;
    uint32_t my_ro_al = 16u, my_da_al = 16u, my_bs_al = 16u;

    auto classify_one_sym = [&](uint32_t i, uint32_t w0, uint32_t w1) -> bool {
        SymRec& s = env.syms[i];
        uint8_t is_al = (uint8_t)((w1 >> 16) & 0xFFu);
        if (is_al && s.alias_len > 0u) {
            my_alias = 1u;
            const char* anm = tu_str_ptr(env, d_src, s.alias_off);
            uint64_t ah = fnv1a_hash(anm, s.alias_len);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, ah, anm, s.alias_len);
            if (tsid < 0) {
                for (uint32_t k = 0u; k < nsyms; k++) {
                    if (env.syms[k].asm_name_len == s.alias_len) {
                        const char* knm = tu_str_ptr(env, d_src, env.syms[k].asm_name_off);
                        if (dev_streq(knm, env.syms[k].asm_name_len, anm, s.alias_len)) {
                            tsid = (int32_t)k; break;
                        }
                    }
                }
            }
            if (tsid >= 0 && env.syms[tsid].is_defined) {
                s.section    = env.syms[tsid].section;
                s.val        = env.syms[tsid].val;
                s.is_defined = 1;
            } else {
                s.is_defined = 0;
                s.section    = SEC_UNDEF;
            }
            w0 = (w0 & 0x0000FFFFu) | ((uint32_t)s.section << 16) | ((uint32_t)s.is_defined << 24);
        }
        uint8_t kind   = (uint8_t)(w0 & 0xFFu);
        uint8_t link   = (uint8_t)((w0 >> 8) & 0xFFu);
        uint8_t sec    = (uint8_t)((w0 >> 16) & 0xFFu);
        uint8_t is_def = (uint8_t)((w0 >> 24) & 0xFFu);
        uint8_t is_ref = (uint8_t)(w1 & 0xFFu);
        uint8_t is_wk  = (uint8_t)((w1 >> 8) & 0xFFu);

        if (kind == SYM_VAR && is_def != 0u) {
            uint32_t tid_s = __ldg(&s.type_id);
            if (tid_s < env.max_types) {
                uint32_t sal = __ldg(&env.types[tid_s].align);
                if (sal > 16u && sal <= 4096u && (sal & (sal - 1u)) == 0u) {
                    if (sec == SEC_RODATA && sal > my_ro_al) my_ro_al = sal;
                    else if (sec == SEC_DATA && sal > my_da_al) my_da_al = sal;
                    else if (sec == SEC_BSS && sal > my_bs_al) my_bs_al = sal;
                }
            }
        }
        if ((kind == SYM_VAR || kind == SYM_FUNC) && link != LINK_LOCAL &&
            (is_def != 0u || sec != SEC_UNDEF || is_al != 0u || is_wk != 0u || (is_ref & 0x80u) != 0u)) {
            if (link == LINK_STATIC) my_loc++; else my_glb++;
            uint32_t alen = __ldg(&s.asm_name_len);
            uint32_t nlen = (alen > 0u) ? alen : __ldg(&s.name_len);
            my_str += nlen + 1u;
            return true;
        }
        return false;
    };

    for (uint32_t base = 0u; base < nsyms; base += 512u) {
        uint32_t ia = base + tid;
        uint32_t ib = base + 256u + tid;
        // Issue both memory loads upfront for 2x MLP + 2x fewer __syncthreads_or barriers!
        uint32_t w0a = 0u, w1a = 0u, w0b = 0u, w1b = 0u;
        if (ia < nsyms) {
            const uint32_t* swa = reinterpret_cast<const uint32_t*>(&env.syms[ia]);
            w0a = __ldg(swa + 5);
            w1a = __ldg(swa + 6);
        }
        if (ib < nsyms) {
            const uint32_t* swb = reinterpret_cast<const uint32_t*>(&env.syms[ib]);
            w0b = __ldg(swb + 5);
            w1b = __ldg(swb + 6);
        }
        bool keep_a = (ia < nsyms) ? classify_one_sym(ia, w0a, w1a) : false;
        bool keep_b = (ib < nsyms) ? classify_one_sym(ib, w0b, w1b) : false;
        int any_keep = __syncthreads_or((keep_a || keep_b) ? 1 : 0);
        if (any_keep && sym_map && s_kept_cnt <= ELF_KEPT_SMEM_CAP) {
            uint32_t tot_a = 0u, tot_b = 0u;
            uint32_t ex_a = elf_block_exc_sum_256(keep_a ? 1u : 0u, s_warp, tot_a);
            __syncthreads();
            uint32_t ex_b = elf_block_exc_sum_256(keep_b ? 1u : 0u, s_warp, tot_b);
            uint32_t k_base = s_kept_cnt;
            if (keep_a) {
                uint32_t d = k_base + ex_a;
                if (d < ELF_KEPT_SMEM_CAP && d < max_syms_per_tu) sym_map[d] = ia;
            }
            if (keep_b) {
                uint32_t d = k_base + tot_a + ex_b;
                if (d < ELF_KEPT_SMEM_CAP && d < max_syms_per_tu) sym_map[d] = ib;
            }
            __syncthreads();
            if (tid == 0u) s_kept_cnt = k_base + tot_a + tot_b;
        }
    }

    if (my_alias) atomicOr(&s_any_alias, 1u);
    uint32_t w_loc = elf_warp_reduce_sum(my_loc);
    uint32_t w_glb = elf_warp_reduce_sum(my_glb);
    uint32_t w_str = elf_warp_reduce_sum(my_str);

    __shared__ uint32_t s_tot_loc, s_tot_glb, s_tot_str;
    __shared__ uint32_t s_ro_al, s_da_al, s_bs_al;
    if (tid == 0u) {
        s_tot_loc = 0u; s_tot_glb = 0u; s_tot_str = 0u;
        s_ro_al = 16u; s_da_al = 16u; s_bs_al = 16u;
    }
    __syncthreads();
    if (my_ro_al > 16u) atomicMax(&s_ro_al, my_ro_al);
    if (my_da_al > 16u) atomicMax(&s_da_al, my_da_al);
    if (my_bs_al > 16u) atomicMax(&s_bs_al, my_bs_al);
    if ((tid & 31u) == 0u) {
        if (w_loc) atomicAdd(&s_tot_loc, w_loc);
        if (w_glb) atomicAdd(&s_tot_glb, w_glb);
        if (w_str) atomicAdd(&s_tot_str, w_str);
    }
    __syncthreads();

    // Rare 2nd pass for chained aliases (A -> B -> target) ONLY if any alias existed
    if (s_any_alias) {
        for (uint32_t i = tid; i < nsyms; i += 256u) {
            SymRec& s = env.syms[i];
            if (!s.is_alias || s.alias_len == 0u || s.is_defined) continue;
            const char* anm = tu_str_ptr(env, d_src, s.alias_off);
            uint64_t ah = fnv1a_hash(anm, s.alias_len);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, ah, anm, s.alias_len);
            if (tsid >= 0 && env.syms[tsid].is_defined) {
                s.section    = env.syms[tsid].section;
                s.val        = env.syms[tsid].val;
                s.is_defined = 1;
            }
        }
    }

    // 6. Compute shstrtab size and total ELF64 size (thread 0)
    if (tid == 0u) {
        uint32_t text_off   = s_text_off;
        uint32_t trelocs    = s_trelocs;
        uint32_t drelocs    = s_drelocs;
        uint32_t n_local    = 5u + nc + s_tot_loc;
        uint32_t n_elf_syms = n_local + s_tot_glb;
        uint32_t strtab_sz  = 1u + s_tot_str;

        uint32_t shstr_sz = 90u;
        uint32_t n_crelas = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            shstr_sz += env.custom_secs[c].name_len + 1u;
            if (s_csec_reloc[c] > 0u) {
                n_crelas++;
                shstr_sz += 5u + env.custom_secs[c].name_len + 1u;
            }
        }
        uint32_t num_elf_secs = 11u + nc + n_crelas;

        auto align16 = [](uint32_t v) -> uint32_t { return (v + 15u) & ~15u; };
        auto align_n = [](uint32_t v, uint32_t a) -> uint32_t { return (v + a - 1u) & ~(a - 1u); };
        uint32_t sz = sizeof(Elf64_Ehdr_Dev);
        sz = align16(sz) + text_off;
        sz = align_n(sz, s_ro_al) + env.rodata_size;
        sz = align_n(sz, s_da_al) + env.data_size;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!env.custom_secs[c].is_nobits) {
                uint32_t al = s_csec_align[c];
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                sz = (sz + al - 1u) & ~(al - 1u);
                sz += s_csec_size[c];
            }
        }
        sz = align16(sz) + n_elf_syms * (uint32_t)sizeof(Elf64_Sym_Dev);
        sz = align16(sz) + strtab_sz;
        sz = align16(sz) + trelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        sz = align16(sz) + drelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        for (uint32_t c = 0u; c < nc; c++) {
            if (s_csec_reloc[c] > 0u) {
                sz = align16(sz) + s_csec_reloc[c] * (uint32_t)sizeof(Elf64_Rela_Dev);
            }
        }
        sz = align16(sz) + shstr_sz;
        sz = align16(sz) + num_elf_secs * (uint32_t)sizeof(Elf64_Shdr_Dev);

        uint32_t ro_l2 = (uint32_t)(31 - __clz(s_ro_al));
        uint32_t da_l2 = (uint32_t)(31 - __clz(s_da_al));
        uint32_t bs_l2 = (uint32_t)(31 - __clz(s_bs_al));
        uint32_t kept_pk = (sym_map && s_kept_cnt <= ELF_KEPT_SMEM_CAP && s_kept_cnt <= max_syms_per_tu)
                           ? s_kept_cnt : 0xFFFFu;

        ElfOutputDesc desc{};
        desc.out_off          = 0u;
        desc.out_size         = sz;
        desc.text_size        = text_off;
        desc.text_reloc_count = trelocs;
        desc.data_reloc_count = drelocs;
        desc.sym_local_cnt    = n_local;
        desc.sym_total_cnt    = n_elf_syms;
        desc.strtab_size      = strtab_sz;
        desc.text_off         = 0u;
        desc.relat_off        = 0u;
        desc.has_cust_exec    = s_has_cust_exec;
        desc.pad              = (ro_l2 & 0xFu) | ((da_l2 & 0xFu) << 4) | ((bs_l2 & 0xFu) << 8)
                              | ((kept_pk & 0xFFFFu) << 12);
        d_out[tu]             = desc;
        d_tu_elf_sizes[tu]    = sz;
    }
}

// ============================================================
// Stage 2A: 256-Thread Block-Parallel Headers + .symtab + .strtab + .rela.data + Data/Rodata
// (Caller zeroes d_elf_buf via 900 GB/s cudaMemsetAsync before launch!)
// ============================================================
static __global__ void k_elf_emit_tus(
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const uint8_t* __restrict__ d_code_arena,
    const RelocRec* __restrict__ d_reloc_arena,
    const char* __restrict__ d_src,
    ElfOutputDesc* __restrict__ d_out,
    const uint32_t* __restrict__ d_tu_elf_offs,
    uint8_t* __restrict__ d_elf_buf,
    uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    uint32_t emit_text_inline = 1u,
    const uint8_t* __restrict__ d_skip_tu = nullptr)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    if (d_skip_tu && d_skip_tu[tu]) return;
    uint32_t tid = threadIdx.x;

    const TuDesc& td = d_tus[tu];
    const TuEnv& env = d_envs[tu];
    ElfOutputDesc eo = d_out[tu];
    uint32_t base_off = d_tu_elf_offs[tu];
    if (tid == 0u) d_out[tu].out_off = base_off;

    uint32_t total_sz = eo.out_size;
    if (total_sz == 0u) return;

    uint8_t* out = d_elf_buf + base_off;
    uint32_t* sym_map = d_sym_to_elf_all + (size_t)tu * max_syms_per_tu;

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_text_off, s_rodata_off, s_data_off;
    __shared__ uint32_t s_csec_off[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_crela_off[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_csec_shname[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_crela_shname[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_crpos[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_symtab_off, s_strtab_off;
    __shared__ uint32_t s_relat_off, s_relad_off, s_shstr_off, s_shdr_off;
    // Scratch for rare custom data reloc chunks + compact kept-symbol SMEM buffer (12 KB)
    __shared__ uint8_t  s_dr_cidx[256];
    __shared__ uint32_t s_dr_pos[256];
    __shared__ uint32_t s_kept[ELF_KEPT_SMEM_CAP];

    auto align16 = [](uint32_t v) -> uint32_t { return (v + 15u) & ~15u; };
    auto align_n = [](uint32_t v, uint32_t a) -> uint32_t { return (v + a - 1u) & ~(a - 1u); };

    // Decode exact section alignments & kept-sym count packed by k_elf_layout_tus (ZERO DRAM scan!)
    uint32_t s_ro_al2 = (eo.pad != 0u) ? (1u << (eo.pad & 0xFu)) : 16u;
    uint32_t s_da_al2 = (eo.pad != 0u) ? (1u << ((eo.pad >> 4) & 0xFu)) : 16u;
    uint32_t s_bs_al2 = (eo.pad != 0u) ? (1u << ((eo.pad >> 8) & 0xFu)) : 16u;
    uint32_t n_kept   = (eo.pad != 0u) ? ((eo.pad >> 12) & 0xFFFFu) : 0xFFFFu;
    bool use_compact_kept = (n_kept != 0xFFFFu && n_kept <= ELF_KEPT_SMEM_CAP);
    if (use_compact_kept) {
        for (uint32_t k = tid; k < n_kept; k += 256u) {
            s_kept[k] = sym_map[k];
        }
    }
    __syncthreads();

    // 1. Thread 0 computes exact section offsets and emits Ehdr, Shdr, shstrtab, and section syms
    if (tid == 0u) {
        uint32_t text_sz    = eo.text_size;
        uint32_t trelocs    = eo.text_reloc_count;
        uint32_t drelocs    = eo.data_reloc_count;
        uint32_t n_local    = eo.sym_local_cnt;
        uint32_t n_total    = eo.sym_total_cnt;
        uint32_t strtab_sz  = eo.strtab_size;
        uint32_t symtab_sz  = n_total * (uint32_t)sizeof(Elf64_Sym_Dev);

        uint32_t sec_symtab = 5u + nc;
        uint32_t sec_strtab = 6u + nc;
        uint32_t sec_relat  = 7u + nc;
        uint32_t sec_relad  = 8u + nc;
        uint32_t sec_shstr  = 9u + nc;
        uint32_t sec_gnustk = 10u + nc;

        uint32_t cur = sizeof(Elf64_Ehdr_Dev);
        s_text_off   = align16(cur); cur = s_text_off + text_sz;
        s_rodata_off = align_n(cur, s_ro_al2); cur = s_rodata_off + env.rodata_size;
        s_data_off   = align_n(cur, s_da_al2); cur = s_data_off + env.data_size;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!env.custom_secs[c].is_nobits) {
                uint32_t al = env.custom_secs[c].align;
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                cur = (cur + al - 1u) & ~(al - 1u);
                s_csec_off[c] = cur;
                cur += env.custom_secs[c].size;
            } else {
                s_csec_off[c] = cur;
            }
            s_crpos[c] = 0u;
        }
        s_symtab_off = align16(cur); cur = s_symtab_off + symtab_sz;
        s_strtab_off = align16(cur); cur = s_strtab_off + strtab_sz;
        s_relat_off  = align16(cur); cur = s_relat_off  + trelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        s_relad_off  = align16(cur); cur = s_relad_off  + drelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        uint32_t n_crelas = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            if (env.custom_secs[c].reloc_cnt > 0u) {
                s_crela_off[c] = align16(cur);
                cur = s_crela_off[c] + env.custom_secs[c].reloc_cnt * (uint32_t)sizeof(Elf64_Rela_Dev);
                n_crelas++;
            } else {
                s_crela_off[c] = 0u;
            }
        }

        s_shstr_off = align16(cur);
        const char base_shstr[] = "\0.text\0.rodata\0.data\0.bss\0.symtab\0.strtab\0.rela.text\0.rela.data\0.shstrtab\0.note.GNU-stack";
        uint32_t shstr_pos = (uint32_t)sizeof(base_shstr);
        for (uint32_t k = 0u; k < shstr_pos; k++) out[s_shstr_off + k] = (uint8_t)base_shstr[k];
        for (uint32_t c = 0u; c < nc; c++) {
            const CustomSecRec& cs = env.custom_secs[c];
            const char* cnm = tu_str_ptr(env, d_src, cs.name_off);
            s_csec_shname[c] = shstr_pos;
            for (uint32_t k = 0u; k < cs.name_len; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)cnm[k];
            out[s_shstr_off + shstr_pos++] = 0;
            if (cs.reloc_cnt > 0u) {
                s_crela_shname[c] = shstr_pos;
                const char pfx[] = ".rela";
                for (int k = 0; k < 5; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)pfx[k];
                for (uint32_t k = 0u; k < cs.name_len; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)cnm[k];
                out[s_shstr_off + shstr_pos++] = 0;
            }
        }
        cur = s_shstr_off + shstr_pos;
        s_shdr_off = align16(cur);

        // Save .text and .rela.text offsets for Stage 2B (k_elf_emit_funcs)
        d_out[tu].text_off  = s_text_off;
        d_out[tu].relat_off = s_relat_off;

        uint32_t num_elf_secs = 11u + nc + n_crelas;

        // Emit ELF64 Header
        Elf64_Ehdr_Dev* eh = (Elf64_Ehdr_Dev*)out;
        eh->e_ident[0] = 0x7F; eh->e_ident[1] = 'E'; eh->e_ident[2] = 'L'; eh->e_ident[3] = 'F';
        eh->e_ident[4] = 2; eh->e_ident[5] = 1; eh->e_ident[6] = 1;
        eh->e_type      = 1;  // ET_REL
        eh->e_machine   = 62; // EM_X86_64
        eh->e_version   = 1;
        eh->e_shoff     = s_shdr_off;
        eh->e_ehsize    = sizeof(Elf64_Ehdr_Dev);
        eh->e_shentsize = sizeof(Elf64_Shdr_Dev);
        eh->e_shnum     = (uint16_t)num_elf_secs;
        eh->e_shstrndx  = (uint16_t)sec_shstr;

        // Emit Section Headers
        Elf64_Shdr_Dev* sh = (Elf64_Shdr_Dev*)(out + s_shdr_off);
        sh[1] = {1,  1, 6, 0, s_text_off,   text_sz,         0, 0, 16, 0};
        sh[2] = {7,  1, 2, 0, s_rodata_off, env.rodata_size, 0, 0, s_ro_al2, 0};
        sh[3] = {15, 1, 3, 0, s_data_off,   env.data_size,   0, 0, s_da_al2, 0};
        sh[4] = {21, 8, 3, 0, s_data_off + env.data_size, env.bss_size, 0, 0, s_bs_al2, 0};
        for (uint32_t c = 0u; c < nc; c++) {
            const CustomSecRec& cs = env.custom_secs[c];
            const char* cnm = tu_str_ptr(env, d_src, cs.name_off);
            uint32_t shtype = cs.is_nobits ? 8u : 1u;
            if (!cs.is_nobits && cs.name_len >= 11u) {
                if (dev_streq(cnm, 11u, ".init_array", 11u) && (cs.name_len == 11u || cnm[11] == '.')) {
                    shtype = 14u; // SHT_INIT_ARRAY
                } else if (dev_streq(cnm, 11u, ".fini_array", 11u) && (cs.name_len == 11u || cnm[11] == '.')) {
                    shtype = 15u; // SHT_FINI_ARRAY
                }
            }
            uint64_t shflags = cs.is_exec ? 6ULL : (cs.is_write ? 3ULL : 2ULL);
            if (cs.is_tls) shflags |= elf64::SHF_TLS;
            uint64_t shalign = cs.align ? (uint64_t)cs.align : 1ULL;
            uint64_t shentsz = (shtype == 14u || shtype == 15u) ? 8ULL : 0ULL;
            sh[5u + c] = {s_csec_shname[c], shtype, shflags, 0, s_csec_off[c], cs.size, 0, 0, shalign, shentsz};
        }
        sh[sec_symtab] = {26, 2, 0,    0, s_symtab_off, symtab_sz, sec_strtab, n_local, 8, sizeof(Elf64_Sym_Dev)};
        sh[sec_strtab] = {34, 3, 0,    0, s_strtab_off, strtab_sz, 0, 0, 1, 0};
        sh[sec_relat]  = {42, 4, 0x40, 0, s_relat_off,  trelocs * (uint32_t)sizeof(Elf64_Rela_Dev), sec_symtab, ELF_SEC_TEXT, 8, sizeof(Elf64_Rela_Dev)};
        sh[sec_relad]  = {53, 4, 0x40, 0, s_relad_off,  drelocs * (uint32_t)sizeof(Elf64_Rela_Dev), sec_symtab, ELF_SEC_DATA, 8, sizeof(Elf64_Rela_Dev)};
        sh[sec_shstr]  = {64, 3, 0,    0, s_shstr_off,  shstr_pos, 0, 0, 1, 0};
        sh[sec_gnustk] = {74, 1, 0,    0, s_shdr_off,   0,         0, 0, 1, 0};

        uint32_t rsec_idx = 11u + nc;
        for (uint32_t c = 0u; c < nc; c++) {
            if (env.custom_secs[c].reloc_cnt > 0u) {
                sh[rsec_idx++] = {s_crela_shname[c], 4, 0x40, 0, s_crela_off[c],
                                  env.custom_secs[c].reloc_cnt * (uint32_t)sizeof(Elf64_Rela_Dev),
                                  sec_symtab, 5u + c, 8, sizeof(Elf64_Rela_Dev)};
            }
        }

        // Section symbols 1 .. 4+nc (STT_SECTION = 3, STB_LOCAL = 0)
        Elf64_Sym_Dev* esyms = (Elf64_Sym_Dev*)(out + s_symtab_off);
        for (uint16_t sec = 1; sec < (uint16_t)(5u + nc); sec++) {
            elf_write_sym_64(esyms, sec, 0u, 3u, 0u, sec, 0ULL, 0ULL);
        }
    }
    __syncthreads();

    // 2. 256-Thread Parallel .symtab + .strtab + sym_map Construction (100% BIT-EXACT!)
    Elf64_Sym_Dev* esyms = (Elf64_Sym_Dev*)(out + s_symtab_off);
    char* strtab = (char*)(out + s_strtab_off);
    uint32_t nsyms = env.num_syms;
    uint32_t loc_cur = 5u + nc;
    uint32_t glb_cur = eo.sym_local_cnt;
    uint32_t str_cur = 1u;

    if (use_compact_kept) {
        // Fast Compact Path (~1% of symbols! Processes ONLY kept sym_ids from SMEM!)
        for (uint32_t base = 0u; base < n_kept; base += 256u) {
            uint32_t k_idx = base + tid;
            bool keep = (k_idx < n_kept);
            bool is_local = false;
            uint32_t i = 0u;
            uint32_t nlen = 0u;
            uint32_t name_off_sel = 0u;
            uint8_t kind = 0u;
            if (keep) {
                i = s_kept[k_idx];
                const SymRec& s = env.syms[i];
                kind = __ldg(&s.kind);
                uint8_t link = __ldg(&s.linkage);
                is_local = (link == LINK_STATIC);
                uint32_t alen = __ldg(&s.asm_name_len);
                if (alen > 0u) {
                    name_off_sel = __ldg(&s.asm_name_off);
                    nlen = alen;
                } else {
                    name_off_sel = __ldg(&s.name_off);
                    nlen = __ldg(&s.name_len);
                }
            }

            uint32_t packed_in = keep ? (is_local ? (1u << 16) : 1u) : 0u;
            uint32_t slen_in   = keep ? (nlen + 1u) : 0u;
            uint32_t packed_tot = 0u, str_tot = 0u;
            uint32_t packed_ex = elf_block_exc_sum_256(packed_in, s_warp, packed_tot);
            __syncthreads();
            uint32_t str_ex = elf_block_exc_sum_256(slen_in, s_warp, str_tot);
            __syncthreads();

            if (keep) {
                const SymRec& s = env.syms[i];
                uint32_t eidx = is_local
                    ? (loc_cur + (packed_ex >> 16))
                    : (glb_cur + (packed_ex & 0xFFFFu));
                uint32_t name_idx = str_cur + str_ex;
                sym_map[i] = eidx;

                const char* nm = tu_str_ptr(env, d_src, name_off_sel);
                char* dst_s = strtab + name_idx;
                for (uint32_t k = 0u; k < nlen; k++) dst_s[k] = __ldg(nm + k);
                dst_s[nlen] = '\0';

                uint8_t is_def  = __ldg(&s.is_defined);
                uint8_t is_weak = __ldg(&s.is_weak);
                uint8_t sec     = __ldg(&s.section);
                uint8_t sym_fl  = __ldg(&s.sym_flags);
                uint8_t bind = is_local ? 0u : (is_weak ? 2u : 1u);
                uint8_t stt  = (sym_fl & SYMF_TLS)
                               ? elf64::STT_TLS
                               : (is_def ? ((kind == SYM_FUNC) ? elf64::STT_FUNC : elf64::STT_OBJECT) : elf64::STT_NOTYPE);
                uint16_t shndx = ELF_SHN_UNDEF;
                if (is_def) {
                    if (sec >= 1u && sec <= 4u) shndx = sec;
                    else if (sec == SEC_COMMON) shndx = 0xfff2u; // SHN_COMMON
                    else if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) shndx = sec;
                }
                uint64_t st_val = is_def ? (uint64_t)s.val : 0ULL;
                uint64_t st_sz  = 0ULL;
                if (is_def && kind == SYM_VAR && s.type_id < env.num_types) {
                    uint32_t tsz = __ldg(&env.types[s.type_id].size);
                    if (tsz == 0u && __ldg(&env.types[s.type_id].kind) == TY_ARRAY) {
                        uint32_t btid = __ldg(&env.types[s.type_id].base);
                        if (btid < env.num_types) tsz = __ldg(&env.types[btid].size);
                    }
                    st_sz = (uint64_t)tsz;
                }
                uint8_t st_other = is_local ? 0u : sym_vis_effective_stv(s, env.compile_flags);

                elf_write_sym_64(esyms, eidx, name_idx, (uint8_t)((bind << 4) | stt), st_other, shndx, st_val, st_sz);
            }
            loc_cur += (packed_tot >> 16);
            glb_cur += (packed_tot & 0xFFFFu);
            str_cur += str_tot;
        }
    } else {
        for (uint32_t base = 0u; base < nsyms; base += 256u) {
            uint32_t i = base + tid;
            bool keep = false;
            bool is_local = false;
            uint32_t nlen = 0u;
            uint32_t name_off_sel = 0u;
            uint8_t kind = 0u;
            if (i < nsyms) {
                const SymRec& s = env.syms[i];
                kind = __ldg(&s.kind);
                uint8_t link = __ldg(&s.linkage);
                if (elf_should_keep_sym(s)) {
                    keep = true;
                    is_local = (link == LINK_STATIC);
                    uint32_t alen = __ldg(&s.asm_name_len);
                    if (alen > 0u) {
                        name_off_sel = __ldg(&s.asm_name_off);
                        nlen = alen;
                    } else {
                        name_off_sel = __ldg(&s.name_off);
                        nlen = __ldg(&s.name_len);
                    }
                }
            }

            uint32_t packed_in = keep ? (is_local ? (1u << 16) : 1u) : 0u;
            uint32_t slen_in   = keep ? (nlen + 1u) : 0u;
            uint32_t packed_tot = 0u, str_tot = 0u;
            uint32_t packed_ex = elf_block_exc_sum_256(packed_in, s_warp, packed_tot);
            __syncthreads();
            uint32_t str_ex = elf_block_exc_sum_256(slen_in, s_warp, str_tot);
            __syncthreads();

            if (i < nsyms) {
                if (!keep) {
                    sym_map[i] = 0u;
                } else {
                    const SymRec& s = env.syms[i];
                    uint32_t eidx = is_local
                        ? (loc_cur + (packed_ex >> 16))
                        : (glb_cur + (packed_ex & 0xFFFFu));
                    uint32_t name_idx = str_cur + str_ex;
                    sym_map[i] = eidx;

                    // Copy symbol name into .strtab in parallel across all 256 threads!
                    const char* nm = tu_str_ptr(env, d_src, name_off_sel);
                    char* dst_s = strtab + name_idx;
                    for (uint32_t k = 0u; k < nlen; k++) dst_s[k] = __ldg(nm + k);
                    dst_s[nlen] = '\0';

                    uint8_t is_def  = __ldg(&s.is_defined);
                    uint8_t is_weak = __ldg(&s.is_weak);
                    uint8_t sec     = __ldg(&s.section);
                    uint8_t sym_fl  = __ldg(&s.sym_flags);
                    uint8_t bind = is_local ? 0u : (is_weak ? 2u : 1u);
                    uint8_t stt  = (sym_fl & SYMF_TLS)
                                   ? elf64::STT_TLS
                                   : (is_def ? ((kind == SYM_FUNC) ? elf64::STT_FUNC : elf64::STT_OBJECT) : elf64::STT_NOTYPE);
                    uint16_t shndx = ELF_SHN_UNDEF;
                    if (is_def) {
                        if (sec >= 1u && sec <= 4u) shndx = sec;
                        else if (sec == SEC_COMMON) shndx = 0xfff2u; // SHN_COMMON
                        else if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) shndx = sec;
                    }
                    uint64_t st_val = is_def ? (uint64_t)s.val : 0ULL;
                    uint64_t st_sz  = 0ULL;
                    if (is_def && kind == SYM_VAR && s.type_id < env.num_types) {
                        uint32_t tsz = __ldg(&env.types[s.type_id].size);
                        if (tsz == 0u && __ldg(&env.types[s.type_id].kind) == TY_ARRAY) {
                            uint32_t btid = __ldg(&env.types[s.type_id].base);
                            if (btid < env.num_types) tsz = __ldg(&env.types[btid].size);
                        }
                        st_sz = (uint64_t)tsz;
                    }
                    uint8_t st_other = is_local ? 0u : sym_vis_effective_stv(s, env.compile_flags);

                    elf_write_sym_64(esyms, eidx, name_idx, (uint8_t)((bind << 4) | stt), st_other, shndx, st_val, st_sz);
                }
            }
            loc_cur += (packed_tot >> 16);
            glb_cur += (packed_tot & 0xFFFFu);
            str_cur += str_tot;
        }
    }
    __syncthreads();

    // 3. Emit custom-exec functions (or ALL functions when emit_text_inline == 1 for Arch A/B!)
    //    256-thread parallel pre-filter finds ONLY matching functions instead of polling all fc!
    if (eo.has_cust_exec || emit_text_inline) {
        uint32_t fc = td.func_count;
        uint32_t fs_base = td.func_start;
        for (uint32_t base = 0u; base < fc; base += 256u) {
            uint32_t j = base + tid;
            bool match = false;
            if (j < fc) {
                const FuncJob& fj = d_jobs[fs_base + j];
                if (!(fj.func_flags & (16u | 64u))) {
                    if (emit_text_inline) {
                        match = true;
                    } else {
                        uint8_t fsec = __ldg(&env.syms[fj.sym_id].section);
                        if (fsec >= SEC_FIRST_CUSTOM && (uint32_t)(fsec - SEC_FIRST_CUSTOM) < nc) {
                            match = true;
                        }
                    }
                }
            }
            if (!__syncthreads_or(match ? 1 : 0)) continue;
            // Compact matching indices into s_dr_pos[0..m_tot-1] (already dead until Step 4!)
            uint32_t m_tot = 0u;
            uint32_t m_ex = elf_block_exc_sum_256(match ? 1u : 0u, s_warp, m_tot);
            if (match) s_dr_pos[m_ex] = j;
            __syncthreads();
            for (uint32_t mi = 0u; mi < m_tot; mi++) {
                const FuncJob& fj = d_jobs[fs_base + s_dr_pos[mi]];
                uint8_t fsec = __ldg(&env.syms[fj.sym_id].section);
                bool is_cust = (fsec >= SEC_FIRST_CUSTOM && (uint32_t)(fsec - SEC_FIRST_CUSTOM) < nc);
                uint32_t base_sec_off = is_cust ? s_csec_off[fsec - SEC_FIRST_CUSTOM] : s_text_off;
                elf_copy_block(out + base_sec_off + fj.text_sec_off, d_code_arena + fj.code_off, fj.code_len);

                uint32_t rcnt = fj.reloc_count;
                if (rcnt > 0u) {
                    uint32_t rbase_off = is_cust ? s_crela_off[fsec - SEC_FIRST_CUSTOM] : s_relat_off;
                    uint32_t rsec_off = (uint32_t)fj.error_code;
                    Elf64_Rela_Dev* rdst = (Elf64_Rela_Dev*)(out + rbase_off) + rsec_off;
                    for (uint32_t k = tid; k < rcnt; k += 256u) {
                        const RelocRec rr = d_reloc_arena[fj.reloc_off + k];
                        uint32_t esym = 0u; int64_t add = 0;
                        elf_resolve_reloc(rr, sym_map, esym, add);
                        elf_write_rela_64(rdst, k, (uint64_t)(fj.text_sec_off + rr.offset),
                                          ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                    }
                    if (is_cust && tid == 0u) {
                        uint32_t cidx = fsec - SEC_FIRST_CUSTOM;
                        uint32_t end_p = rsec_off + rcnt;
                        if (end_p > s_crpos[cidx]) s_crpos[cidx] = end_p;
                    }
                }
            }
            __syncthreads();
        }
    }

    // 4. 256-Thread Parallel .rela.data & Custom Data Section Relocations
    uint32_t ndr = env.num_data_relocs;
    Elf64_Rela_Dev* rdata = (Elf64_Rela_Dev*)(out + s_relad_off);
    if (nc == 0u) {
        // Direct O(1) index parallel path (100% of zlib/SQLite/FFmpeg!)
        for (uint32_t k = tid; k < ndr; k += 256u) {
            const RelocRec rr = env.data_relocs[k];
            uint32_t esym = 0u; int64_t add = 0;
            elf_resolve_reloc(rr, sym_map, esym, add);
            elf_write_rela_64(rdata, k, (uint64_t)rr.offset,
                              ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
        }
    } else if (ndr > 0u) {
        uint32_t rdpos = 0u;
        for (uint32_t base = 0u; base < ndr; base += 256u) {
            uint32_t k = base + tid;
            uint8_t cidx = 0xFFu;
            bool is_std = false;
            RelocRec rr{};
            if (k < ndr) {
                rr = env.data_relocs[k];
                if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) {
                    cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                } else {
                    is_std = true;
                }
            }
            int any_cust = __syncthreads_or(cidx != 0xFFu);
            uint32_t std_tot = 0u;
            uint32_t std_ex = elf_block_exc_sum_256(is_std ? 1u : 0u, s_warp, std_tot);
            __syncthreads();
            if (any_cust) {
                s_dr_cidx[tid] = cidx;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t cn = (ndr - base < 256u) ? (ndr - base) : 256u;
                    for (uint32_t m = 0u; m < cn; m++) {
                        uint8_t ci = s_dr_cidx[m];
                        if (ci != 0xFFu) s_dr_pos[m] = s_crpos[ci]++;
                    }
                }
                __syncthreads();
            }
            if (k < ndr) {
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add);
                if (is_std) {
                    elf_write_rela_64(rdata, rdpos + std_ex, (uint64_t)rr.offset,
                                      ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                } else {
                    Elf64_Rela_Dev* rcd = (Elf64_Rela_Dev*)(out + s_crela_off[cidx]);
                    elf_write_rela_64(rcd, s_dr_pos[tid], (uint64_t)rr.offset,
                                      ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                }
            }
            rdpos += std_tot;
            __syncthreads();
        }
    }

    // 5. Vectorized 128-bit Block Copy of .rodata, .data, and Custom Data Items
    //    Small cdata_items (<= 64B, e.g. initcalls/ksymtab ptrs) copy 1-thread-per-item in 256-thread parallel!
    elf_copy_block(out + s_rodata_off, env.rodata, env.rodata_size);
    elf_copy_block(out + s_data_off,   env.data,   env.data_size);
    uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                   ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
    if (ncd > 0u) {
        for (uint32_t base = 0u; base < ncd; base += 256u) {
            uint32_t m = base + tid;
            bool is_big = false;
            if (m < ncd) {
                const CustomDataItem it = env.cdata_items[m];
                if (it.sec_idx < nc && it.data_off != UINT32_MAX && !env.custom_secs[it.sec_idx].is_nobits) {
                    if (it.size <= 64u) {
                        uint8_t* dst_p = out + s_csec_off[it.sec_idx] + it.sec_off;
                        const uint8_t* src_p = env.data + it.data_off;
                        if (it.size == 8u && ((((uintptr_t)dst_p | (uintptr_t)src_p) & 7u) == 0u)) {
                            *reinterpret_cast<uint64_t*>(dst_p) = *reinterpret_cast<const uint64_t*>(src_p);
                        } else {
                            for (uint32_t b = 0u; b < it.size; b++) dst_p[b] = src_p[b];
                        }
                    } else {
                        is_big = true;
                    }
                }
            }
            if (__syncthreads_or(is_big ? 1 : 0)) {
                uint32_t b_tot = 0u;
                uint32_t b_ex = elf_block_exc_sum_256(is_big ? 1u : 0u, s_warp, b_tot);
                if (is_big) s_dr_pos[b_ex] = m;
                __syncthreads();
                for (uint32_t bi = 0u; bi < b_tot; bi++) {
                    const CustomDataItem& it = env.cdata_items[s_dr_pos[bi]];
                    elf_copy_block(out + s_csec_off[it.sec_idx] + it.sec_off, env.data + it.data_off, it.size);
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================
// Stage 2B: Global 82-SM 1-Warp-Per-Function Code Copy & .rela.text Emission!
// Launched as <<<min((num_jobs + 3) / 4, 65535), 128>>> (4 warps/block = 1 warp/func)
// ============================================================
static __global__ void k_elf_emit_funcs(
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    uint32_t num_jobs,
    const uint8_t* __restrict__ d_code_arena,
    const RelocRec* __restrict__ d_reloc_arena,
    const ElfOutputDesc* __restrict__ d_out,
    uint8_t* __restrict__ d_elf_buf,
    const uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    const uint8_t* __restrict__ d_skip_tu = nullptr)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t w_stride = gridDim.x * 4u;
    for (uint32_t j = blockIdx.x * 4u + (threadIdx.x >> 5); j < num_jobs; j += w_stride) {
        const FuncJob fj = d_jobs[j];
        if (fj.func_flags & (16u | 64u)) continue;
        uint32_t tu = fj.tu_id;
        if (d_skip_tu && d_skip_tu[tu]) continue;
        const ElfOutputDesc eo = d_out[tu];
        if (eo.out_size == 0u) continue;
        const TuEnv& env = d_envs[tu];
        if (__ldg(&env.syms[fj.sym_id].section) != SEC_TEXT) continue; // custom exec handled in Stage 2A

        uint8_t* out = d_elf_buf + eo.out_off;

        // Coalesced 32-lane machine code copy into .text
        elf_copy_warp(out + eo.text_off + fj.text_sec_off,
                      d_code_arena + fj.code_off, fj.code_len, lane);

        // Coalesced 32-lane .rela.text emission (3x STG.E.64 per Rela!)
        uint32_t rcnt = fj.reloc_count;
        if (rcnt > 0u) {
            uint32_t rsec_off = (uint32_t)fj.error_code;
            Elf64_Rela_Dev* rdst = (Elf64_Rela_Dev*)(out + eo.relat_off) + rsec_off;
            const uint32_t* sym_map = d_sym_to_elf_all + (size_t)tu * max_syms_per_tu;
            for (uint32_t k = lane; k < rcnt; k += 32u) {
                const RelocRec rr = d_reloc_arena[fj.reloc_off + k];
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add);
                elf_write_rela_64(rdst, k, (uint64_t)(fj.text_sec_off + rr.offset),
                                  ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
            }
        }
    }
}

// ============================================================
// Direct VramObjView Emission Kernels (Task G)
// Emits compact host-bound structured metadata (VramViewSecDesc, VramViewSymDesc,
// VramViewRelaDesc, shstrtab, strtab) and packs raw section payloads directly
// into VramLinkArena VRAM slabs (0 bytes payload D2H, 0 ELF64 header overhead!).
// ============================================================
static __global__ void k_view_layout_tus(
    uint32_t num_tus,
    const TuEnv* __restrict__ d_envs,
    const ElfOutputDesc* __restrict__ d_out,
    const uint8_t* __restrict__ d_tu_is_view,
    arch_d::GpuViewTuLayout* __restrict__ d_vlayouts)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;

    arch_d::GpuViewTuLayout vl{};
    if (d_tu_is_view && !d_tu_is_view[tu]) {
        d_vlayouts[tu] = vl;
        return;
    }
    const ElfOutputDesc eo = d_out[tu];
    if (eo.out_size == 0u) {
        d_vlayouts[tu] = vl;
        return;
    }
    const TuEnv& env = d_envs[tu];
    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    uint32_t ro_al = (eo.pad != 0u) ? (1u << (eo.pad & 0xFu)) : 16u;
    uint32_t da_al = (eo.pad != 0u) ? (1u << ((eo.pad >> 4) & 0xFu)) : 16u;

    uint32_t shstr_sz = 26u; // "\0.text\0.rodata\0.data\0.bss\0"
    uint32_t tot_relas = eo.text_reloc_count + eo.data_reloc_count;
    uint32_t cur = eo.text_size;
    cur = ((cur + ro_al - 1u) & ~(ro_al - 1u)) + env.rodata_size;
    cur = ((cur + da_al - 1u) & ~(da_al - 1u)) + env.data_size;
    for (uint32_t c = 0u; c < nc; c++) {
        const CustomSecRec& cs = env.custom_secs[c];
        shstr_sz += cs.name_len + 1u;
        tot_relas += cs.reloc_cnt;
        if (!cs.is_nobits) {
            uint32_t al = cs.align;
            if (al < 16u) al = 16u;
            if (al > 4096u) al = 4096u;
            cur = ((cur + al - 1u) & ~(al - 1u)) + cs.size;
        }
    }
    cur = (cur + 15u) & ~15u;

    vl.num_secs         = 5u + nc;
    vl.num_syms         = eo.sym_total_cnt;
    vl.sym_local_cnt    = eo.sym_local_cnt;
    vl.num_relas        = tot_relas;
    vl.shstr_size       = shstr_sz;
    vl.strtab_size      = eo.strtab_size;
    vl.payload_size     = cur;
    vl.text_payload_off = 0u;
    vl.active           = 1u;
    d_vlayouts[tu]      = vl;
}

static __global__ void k_view_emit_tus(
    uint32_t num_tus,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const uint8_t* __restrict__ d_code_arena,
    const RelocRec* __restrict__ d_reloc_arena,
    const char* __restrict__ d_src,
    const ElfOutputDesc* __restrict__ d_out,
    const arch_d::GpuViewTuLayout* __restrict__ d_vlayouts,
    uint8_t* __restrict__ d_payload_buf,
    VramViewSecDesc* __restrict__ d_secs,
    VramViewSymDesc* __restrict__ d_syms,
    VramViewRelaDesc* __restrict__ d_relas,
    char* __restrict__ d_shstrtab,
    char* __restrict__ d_strtab,
    uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    uint32_t allow_compact_kept)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    const arch_d::GpuViewTuLayout vl = d_vlayouts[tu];
    if (!vl.active) return;

    uint32_t tid = threadIdx.x;
    const TuDesc& td = d_tus[tu];
    const TuEnv& env = d_envs[tu];
    const ElfOutputDesc eo = d_out[tu];

    uint8_t* p_out = (d_payload_buf && vl.payload_size > 0u) ? (d_payload_buf + vl.payload_base) : nullptr;
    VramViewSecDesc*  vsecs  = d_secs + vl.sec_base;
    VramViewSymDesc*  vsyms  = d_syms + vl.sym_base;
    VramViewRelaDesc* vrelas = d_relas + vl.rela_base;
    char* shstr  = d_shstrtab + vl.shstr_base;
    char* strtab = d_strtab + vl.str_base;
    uint32_t* sym_map = d_sym_to_elf_all + (size_t)tu * max_syms_per_tu;

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_rodata_off, s_data_off;
    __shared__ uint32_t s_csec_off[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_crela_idx[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_crpos[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_relad_idx;
    __shared__ uint8_t  s_dr_cidx[256];
    __shared__ uint32_t s_dr_pos[256];
    __shared__ uint32_t s_kept[ELF_KEPT_SMEM_CAP];

    uint32_t s_ro_al2 = (eo.pad != 0u) ? (1u << (eo.pad & 0xFu)) : 16u;
    uint32_t s_da_al2 = (eo.pad != 0u) ? (1u << ((eo.pad >> 4) & 0xFu)) : 16u;
    uint32_t s_bs_al2 = (eo.pad != 0u) ? (1u << ((eo.pad >> 8) & 0xFu)) : 16u;
    uint32_t n_kept   = (eo.pad != 0u) ? ((eo.pad >> 12) & 0xFFFFu) : 0xFFFFu;
    bool use_compact_kept = (allow_compact_kept != 0u) && (n_kept != 0xFFFFu) && (n_kept <= ELF_KEPT_SMEM_CAP);
    if (use_compact_kept) {
        for (uint32_t k = tid; k < n_kept; k += 256u) {
            s_kept[k] = sym_map[k];
        }
    }
    __syncthreads();

    // 1. Thread 0 emits section descriptors, shstrtab, and section symbols 0 .. 4+nc
    if (tid == 0u) {
        auto align_n = [](uint32_t v, uint32_t a) -> uint32_t { return (v + a - 1u) & ~(a - 1u); };
        uint32_t cur = eo.text_size;
        s_rodata_off = align_n(cur, s_ro_al2); cur = s_rodata_off + env.rodata_size;
        s_data_off   = align_n(cur, s_da_al2); cur = s_data_off + env.data_size;
        s_relad_idx  = eo.text_reloc_count;
        uint32_t rcur = eo.text_reloc_count + eo.data_reloc_count;

        const char base_shstr[] = "\0.text\0.rodata\0.data\0.bss";
        for (uint32_t k = 0u; k < 26u; k++) shstr[k] = base_shstr[k];
        uint32_t shpos = 26u;

        vsecs[0] = {0u, 0u, 0u, 0u, 0ULL, 0ULL, 0ULL, 0ULL, nullptr};
        vsecs[1] = {1u,  5u, 1u, 0u, 6ULL, eo.text_size,    16ULL,    0ULL,
                    (p_out && eo.text_size > 0u) ? p_out : nullptr};
        vsecs[2] = {7u,  7u, 1u, 0u, 2ULL, env.rodata_size, s_ro_al2, s_rodata_off,
                    (p_out && env.rodata_size > 0u) ? (p_out + s_rodata_off) : nullptr};
        vsecs[3] = {15u, 5u, 1u, 0u, 3ULL, env.data_size,   s_da_al2, s_data_off,
                    (p_out && env.data_size > 0u) ? (p_out + s_data_off) : nullptr};
        vsecs[4] = {21u, 4u, 8u, 0u, 3ULL, env.bss_size,    s_bs_al2, 0ULL, nullptr};

        for (uint32_t c = 0u; c < nc; c++) {
            const CustomSecRec& cs = env.custom_secs[c];
            const char* cnm = tu_str_ptr(env, d_src, cs.name_off);
            uint32_t noff = shpos;
            for (uint32_t k = 0u; k < cs.name_len; k++) shstr[shpos++] = cnm[k];
            shstr[shpos++] = '\0';

            uint32_t shtype = cs.is_nobits ? 8u : 1u;
            if (!cs.is_nobits && cs.name_len >= 11u) {
                if (dev_streq(cnm, 11u, ".init_array", 11u) && (cs.name_len == 11u || cnm[11] == '.')) {
                    shtype = 14u;
                } else if (dev_streq(cnm, 11u, ".fini_array", 11u) && (cs.name_len == 11u || cnm[11] == '.')) {
                    shtype = 15u;
                }
            }
            uint64_t shflags = cs.is_exec ? 6ULL : (cs.is_write ? 3ULL : 2ULL);
            if (cs.is_tls) shflags |= elf64::SHF_TLS;
            uint64_t shalign = cs.align ? (uint64_t)cs.align : 1ULL;

            uint32_t coff = 0u;
            const uint8_t* cdptr = nullptr;
            if (!cs.is_nobits) {
                uint32_t al = cs.align;
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                cur = align_n(cur, al);
                coff = cur;
                cur += cs.size;
                if (p_out && cs.size > 0u) cdptr = p_out + coff;
            }
            s_csec_off[c] = coff;
            s_crela_idx[c] = rcur;
            s_crpos[c] = 0u;
            rcur += cs.reloc_cnt;

            vsecs[5u + c] = {noff, cs.name_len, shtype, 0u, shflags, cs.size, shalign, coff, cdptr};
        }

        vsyms[0] = {0u, 0u, 0u, 0u, 0u, 0u, {0, 0, 0}, 0ULL, 0ULL};
        for (uint16_t sec = 1u; sec < (uint16_t)(5u + nc); sec++) {
            vsyms[sec] = {0u, 0u, sec, elf64::STB_LOCAL, elf64::STT_SECTION, 0u, {0, 0, 0}, 0ULL, 0ULL};
        }
    }
    __syncthreads();

    // 2. 256-Thread Parallel VramViewSymDesc + strtab + sym_map
    uint32_t nsyms = env.num_syms;
    uint32_t loc_cur = 5u + nc;
    uint32_t glb_cur = eo.sym_local_cnt;
    uint32_t str_cur = 1u;

    auto emit_one_sym = [&](uint32_t i, uint32_t eidx, uint32_t name_idx,
                            uint32_t name_off_sel, uint32_t nlen, uint8_t kind, bool is_local) {
        const SymRec& s = env.syms[i];
        sym_map[i] = eidx;

        const char* nm = tu_str_ptr(env, d_src, name_off_sel);
        char* dst_s = strtab + name_idx;
        for (uint32_t k = 0u; k < nlen; k++) dst_s[k] = __ldg(nm + k);
        dst_s[nlen] = '\0';

        uint8_t is_def  = __ldg(&s.is_defined);
        uint8_t is_weak = __ldg(&s.is_weak);
        uint8_t sec     = __ldg(&s.section);
        uint8_t sym_fl  = __ldg(&s.sym_flags);
        uint8_t bind = is_local ? elf64::STB_LOCAL : (is_weak ? elf64::STB_WEAK : elf64::STB_GLOBAL);
        uint8_t stt  = (sym_fl & SYMF_TLS)
                       ? elf64::STT_TLS
                       : (is_def ? ((kind == SYM_FUNC) ? elf64::STT_FUNC : elf64::STT_OBJECT) : elf64::STT_NOTYPE);
        uint16_t shndx = ELF_SHN_UNDEF;
        if (is_def) {
            if (sec >= 1u && sec <= 4u) shndx = sec;
            else if (sec == SEC_COMMON) shndx = 0xfff2u; // SHN_COMMON
            else if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) shndx = sec;
        }
        uint64_t st_val = is_def ? (uint64_t)s.val : 0ULL;
        uint64_t st_sz  = 0ULL;
        if (is_def && kind == SYM_VAR && s.type_id < env.num_types) {
            uint32_t tsz = __ldg(&env.types[s.type_id].size);
            if (tsz == 0u && __ldg(&env.types[s.type_id].kind) == TY_ARRAY) {
                uint32_t btid = __ldg(&env.types[s.type_id].base);
                if (btid < env.num_types) tsz = __ldg(&env.types[btid].size);
            }
            st_sz = (uint64_t)tsz;
        }
        uint8_t st_other = is_local ? 0u : sym_vis_effective_stv(s, env.compile_flags);

        vsyms[eidx] = {name_idx, nlen, shndx, bind, stt, st_other, {0, 0, 0}, st_val, st_sz};
    };

    if (use_compact_kept) {
        for (uint32_t base = 0u; base < n_kept; base += 256u) {
            uint32_t k_idx = base + tid;
            bool keep = (k_idx < n_kept);
            bool is_local = false;
            uint32_t i = 0u, nlen = 0u, name_off_sel = 0u;
            uint8_t kind = 0u;
            if (keep) {
                i = s_kept[k_idx];
                const SymRec& s = env.syms[i];
                kind = __ldg(&s.kind);
                is_local = (__ldg(&s.linkage) == LINK_STATIC);
                uint32_t alen = __ldg(&s.asm_name_len);
                if (alen > 0u) { name_off_sel = __ldg(&s.asm_name_off); nlen = alen; }
                else           { name_off_sel = __ldg(&s.name_off);     nlen = __ldg(&s.name_len); }
            }
            uint32_t packed_in = keep ? (is_local ? (1u << 16) : 1u) : 0u;
            uint32_t slen_in   = keep ? (nlen + 1u) : 0u;
            uint32_t packed_tot = 0u, str_tot = 0u;
            uint32_t packed_ex = elf_block_exc_sum_256(packed_in, s_warp, packed_tot);
            __syncthreads();
            uint32_t str_ex = elf_block_exc_sum_256(slen_in, s_warp, str_tot);
            __syncthreads();
            if (keep) {
                uint32_t eidx = is_local ? (loc_cur + (packed_ex >> 16)) : (glb_cur + (packed_ex & 0xFFFFu));
                emit_one_sym(i, eidx, str_cur + str_ex, name_off_sel, nlen, kind, is_local);
            }
            loc_cur += (packed_tot >> 16);
            glb_cur += (packed_tot & 0xFFFFu);
            str_cur += str_tot;
        }
    } else {
        for (uint32_t base = 0u; base < nsyms; base += 256u) {
            uint32_t i = base + tid;
            bool keep = false, is_local = false;
            uint32_t nlen = 0u, name_off_sel = 0u;
            uint8_t kind = 0u;
            if (i < nsyms) {
                const SymRec& s = env.syms[i];
                kind = __ldg(&s.kind);
                if (elf_should_keep_sym(s)) {
                    keep = true;
                    is_local = (__ldg(&s.linkage) == LINK_STATIC);
                    uint32_t alen = __ldg(&s.asm_name_len);
                    if (alen > 0u) { name_off_sel = __ldg(&s.asm_name_off); nlen = alen; }
                    else           { name_off_sel = __ldg(&s.name_off);     nlen = __ldg(&s.name_len); }
                }
            }
            uint32_t packed_in = keep ? (is_local ? (1u << 16) : 1u) : 0u;
            uint32_t slen_in   = keep ? (nlen + 1u) : 0u;
            uint32_t packed_tot = 0u, str_tot = 0u;
            uint32_t packed_ex = elf_block_exc_sum_256(packed_in, s_warp, packed_tot);
            __syncthreads();
            uint32_t str_ex = elf_block_exc_sum_256(slen_in, s_warp, str_tot);
            __syncthreads();
            if (i < nsyms) {
                if (!keep) {
                    sym_map[i] = 0u;
                } else {
                    uint32_t eidx = is_local ? (loc_cur + (packed_ex >> 16)) : (glb_cur + (packed_ex & 0xFFFFu));
                    emit_one_sym(i, eidx, str_cur + str_ex, name_off_sel, nlen, kind, is_local);
                }
            }
            loc_cur += (packed_tot >> 16);
            glb_cur += (packed_tot & 0xFFFFu);
            str_cur += str_tot;
        }
    }
    __syncthreads();

    // 3. Emit custom-exec functions (payload + VramViewRelaDesc)
    if (eo.has_cust_exec) {
        uint32_t fc = td.func_count;
        uint32_t fs_base = td.func_start;
        for (uint32_t base = 0u; base < fc; base += 256u) {
            uint32_t j = base + tid;
            bool match = false;
            if (j < fc) {
                const FuncJob& fj = d_jobs[fs_base + j];
                if (!(fj.func_flags & (16u | 64u))) {
                    uint8_t fsec = __ldg(&env.syms[fj.sym_id].section);
                    if (fsec >= SEC_FIRST_CUSTOM && (uint32_t)(fsec - SEC_FIRST_CUSTOM) < nc) {
                        match = true;
                    }
                }
            }
            if (!__syncthreads_or(match ? 1 : 0)) continue;
            uint32_t m_tot = 0u;
            uint32_t m_ex = elf_block_exc_sum_256(match ? 1u : 0u, s_warp, m_tot);
            if (match) s_dr_pos[m_ex] = j;
            __syncthreads();
            for (uint32_t mi = 0u; mi < m_tot; mi++) {
                const FuncJob& fj = d_jobs[fs_base + s_dr_pos[mi]];
                uint8_t fsec = __ldg(&env.syms[fj.sym_id].section);
                uint32_t cidx = fsec - SEC_FIRST_CUSTOM;
                if (p_out && fj.code_len > 0u) {
                    elf_copy_block(p_out + s_csec_off[cidx] + fj.text_sec_off, d_code_arena + fj.code_off, fj.code_len);
                }
                uint32_t rcnt = fj.reloc_count;
                if (rcnt > 0u) {
                    uint32_t rsec_off = (uint32_t)fj.error_code;
                    VramViewRelaDesc* rdst = vrelas + s_crela_idx[cidx] + rsec_off;
                    for (uint32_t k = tid; k < rcnt; k += 256u) {
                        const RelocRec rr = d_reloc_arena[fj.reloc_off + k];
                        uint32_t esym = 0u; int64_t add = 0;
                        elf_resolve_reloc(rr, sym_map, esym, add);
                        rdst[k] = {(uint32_t)fsec, esym, rr.type, 0u, (uint64_t)(fj.text_sec_off + rr.offset), add};
                    }
                    if (tid == 0u) {
                        uint32_t end_p = rsec_off + rcnt;
                        if (end_p > s_crpos[cidx]) s_crpos[cidx] = end_p;
                    }
                }
            }
            __syncthreads();
        }
    }

    // 4. 256-Thread Parallel .rela.data & Custom Data Relocations
    uint32_t ndr = env.num_data_relocs;
    VramViewRelaDesc* rdata = vrelas + s_relad_idx;
    if (nc == 0u) {
        for (uint32_t k = tid; k < ndr; k += 256u) {
            const RelocRec rr = env.data_relocs[k];
            uint32_t esym = 0u; int64_t add = 0;
            elf_resolve_reloc(rr, sym_map, esym, add);
            rdata[k] = {ELF_SEC_DATA, esym, rr.type, 0u, (uint64_t)rr.offset, add};
        }
    } else if (ndr > 0u) {
        uint32_t rdpos = 0u;
        for (uint32_t base = 0u; base < ndr; base += 256u) {
            uint32_t k = base + tid;
            uint8_t cidx = 0xFFu;
            bool is_std = false;
            RelocRec rr{};
            if (k < ndr) {
                rr = env.data_relocs[k];
                if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) {
                    cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                } else {
                    is_std = true;
                }
            }
            int any_cust = __syncthreads_or(cidx != 0xFFu);
            uint32_t std_tot = 0u;
            uint32_t std_ex = elf_block_exc_sum_256(is_std ? 1u : 0u, s_warp, std_tot);
            __syncthreads();
            if (any_cust) {
                s_dr_cidx[tid] = cidx;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t cn = (ndr - base < 256u) ? (ndr - base) : 256u;
                    for (uint32_t m = 0u; m < cn; m++) {
                        uint8_t ci = s_dr_cidx[m];
                        if (ci != 0xFFu) s_dr_pos[m] = s_crpos[ci]++;
                    }
                }
                __syncthreads();
            }
            if (k < ndr) {
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add);
                if (is_std) {
                    rdata[rdpos + std_ex] = {ELF_SEC_DATA, esym, rr.type, 0u, (uint64_t)rr.offset, add};
                } else {
                    VramViewRelaDesc* rcd = vrelas + s_crela_idx[cidx];
                    rcd[s_dr_pos[tid]] = {5u + (uint32_t)cidx, esym, rr.type, 0u, (uint64_t)rr.offset, add};
                }
            }
            rdpos += std_tot;
            __syncthreads();
        }
    }

    // 5. Vectorized Payload Copy of .rodata, .data, and Custom Data Items directly into VRAM payload slab!
    if (p_out) {
        elf_copy_block(p_out + s_rodata_off, env.rodata, env.rodata_size);
        elf_copy_block(p_out + s_data_off,   env.data,   env.data_size);
        uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                       ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
        if (ncd > 0u) {
            for (uint32_t base = 0u; base < ncd; base += 256u) {
                uint32_t m = base + tid;
                bool is_big = false;
                if (m < ncd) {
                    const CustomDataItem it = env.cdata_items[m];
                    if (it.sec_idx < nc && it.data_off != UINT32_MAX && !env.custom_secs[it.sec_idx].is_nobits) {
                        if (it.size <= 64u) {
                            uint8_t* dst_p = p_out + s_csec_off[it.sec_idx] + it.sec_off;
                            const uint8_t* src_p = env.data + it.data_off;
                            if (it.size == 8u && ((((uintptr_t)dst_p | (uintptr_t)src_p) & 7u) == 0u)) {
                                *reinterpret_cast<uint64_t*>(dst_p) = *reinterpret_cast<const uint64_t*>(src_p);
                            } else {
                                for (uint32_t b = 0u; b < it.size; b++) dst_p[b] = src_p[b];
                            }
                        } else {
                            is_big = true;
                        }
                    }
                }
                if (__syncthreads_or(is_big ? 1 : 0)) {
                    uint32_t b_tot = 0u;
                    uint32_t b_ex = elf_block_exc_sum_256(is_big ? 1u : 0u, s_warp, b_tot);
                    if (is_big) s_dr_pos[b_ex] = m;
                    __syncthreads();
                    for (uint32_t bi = 0u; bi < b_tot; bi++) {
                        const CustomDataItem& it = env.cdata_items[s_dr_pos[bi]];
                        elf_copy_block(p_out + s_csec_off[it.sec_idx] + it.sec_off, env.data + it.data_off, it.size);
                    }
                    __syncthreads();
                }
            }
        }
    }
}

static __global__ void k_view_emit_funcs(
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    uint32_t num_jobs,
    const uint8_t* __restrict__ d_code_arena,
    const RelocRec* __restrict__ d_reloc_arena,
    const arch_d::GpuViewTuLayout* __restrict__ d_vlayouts,
    uint8_t* __restrict__ d_payload_buf,
    VramViewRelaDesc* __restrict__ d_relas,
    const uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t w_stride = gridDim.x * 4u;
    for (uint32_t j = blockIdx.x * 4u + (threadIdx.x >> 5); j < num_jobs; j += w_stride) {
        const FuncJob fj = d_jobs[j];
        if (fj.func_flags & (16u | 64u)) continue;
        uint32_t tu = fj.tu_id;
        const arch_d::GpuViewTuLayout vl = d_vlayouts[tu];
        if (!vl.active) continue;
        const TuEnv& env = d_envs[tu];
        if (__ldg(&env.syms[fj.sym_id].section) != SEC_TEXT) continue;

        if (d_payload_buf && fj.code_len > 0u) {
            elf_copy_warp(d_payload_buf + vl.payload_base + vl.text_payload_off + fj.text_sec_off,
                          d_code_arena + fj.code_off, fj.code_len, lane);
        }

        uint32_t rcnt = fj.reloc_count;
        if (rcnt > 0u) {
            uint32_t rsec_off = (uint32_t)fj.error_code;
            VramViewRelaDesc* rdst = d_relas + vl.rela_base + rsec_off;
            const uint32_t* sym_map = d_sym_to_elf_all + (size_t)tu * max_syms_per_tu;
            for (uint32_t k = lane; k < rcnt; k += 32u) {
                const RelocRec rr = d_reloc_arena[fj.reloc_off + k];
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add);
                rdst[k] = {ELF_SEC_TEXT, esym, rr.type, 0u, (uint64_t)(fj.text_sec_off + rr.offset), add};
            }
        }
    }
}

namespace arch_d {

void launch_elf_layout_tus(
    uint32_t num_tus,
    const TuDesc* d_tus,
    TuEnv* d_envs,
    FuncJob* d_jobs,
    uint32_t num_jobs,
    const RelocRec* d_reloc_arena,
    const char* d_src,
    ElfOutputDesc* d_out,
    uint32_t* d_tu_elf_sizes,
    uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu)
{
    k_elf_layout_tus<<<num_tus, 256>>>(
        d_tus, num_tus, d_envs, d_jobs, num_jobs, d_reloc_arena, d_src, d_out, d_tu_elf_sizes,
        d_sym_to_elf_all, max_syms_per_tu);
}

void launch_elf_emit_tus(
    uint32_t num_tus,
    const TuDesc* d_tus,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const char* d_src,
    ElfOutputDesc* d_out,
    const uint32_t* d_tu_elf_offs,
    uint8_t* d_elf_buf,
    uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    uint32_t emit_text_inline,
    const uint8_t* d_skip_tu)
{
    static std::once_flag s_emit_once;
    std::call_once(s_emit_once, []() {
        if (gpu_dev_info().cc_major >= 7) {
            cudaFuncSetAttribute(k_elf_emit_tus, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
    });
    k_elf_emit_tus<<<num_tus, 256>>>(
        d_tus, num_tus, d_envs, d_jobs, d_code_arena, d_reloc_arena,
        d_src, d_out, d_tu_elf_offs, d_elf_buf, d_sym_to_elf_all, max_syms_per_tu, emit_text_inline, d_skip_tu);
}

void launch_elf_emit_funcs(
    uint32_t num_jobs,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const ElfOutputDesc* d_out,
    uint8_t* d_elf_buf,
    const uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    const uint8_t* d_skip_tu)
{
    if (num_jobs == 0u) return;
    uint32_t fg = (num_jobs + 3u) / 4u;
    if (fg > 65535u) fg = 65535u;
    k_elf_emit_funcs<<<fg, 128>>>(
        d_envs, d_jobs, num_jobs, d_code_arena, d_reloc_arena,
        d_out, d_elf_buf, d_sym_to_elf_all, max_syms_per_tu, d_skip_tu);
}

void launch_view_layout_tus(
    uint32_t num_tus,
    const TuEnv* d_envs,
    const ElfOutputDesc* d_out,
    const uint8_t* d_tu_is_view,
    GpuViewTuLayout* d_vlayouts)
{
    if (num_tus == 0u) return;
    uint32_t grd = (num_tus + 63u) / 64u;
    k_view_layout_tus<<<grd, 64>>>(num_tus, d_envs, d_out, d_tu_is_view, d_vlayouts);
}

void launch_view_emit_tus(
    uint32_t num_tus,
    const TuDesc* d_tus,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const char* d_src,
    const ElfOutputDesc* d_out,
    const GpuViewTuLayout* d_vlayouts,
    uint8_t* d_payload_buf,
    VramViewSecDesc* d_secs,
    VramViewSymDesc* d_syms,
    VramViewRelaDesc* d_relas,
    char* d_shstrtab,
    char* d_strtab,
    uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    uint32_t allow_compact_kept)
{
    if (num_tus == 0u) return;
    static std::once_flag s_vemit_once;
    std::call_once(s_vemit_once, []() {
        if (gpu_dev_info().cc_major >= 7) {
            cudaFuncSetAttribute(k_view_emit_tus, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
    });
    k_view_emit_tus<<<num_tus, 256>>>(
        num_tus, d_tus, d_envs, d_jobs, d_code_arena, d_reloc_arena, d_src, d_out, d_vlayouts,
        d_payload_buf, d_secs, d_syms, d_relas, d_shstrtab, d_strtab,
        d_sym_to_elf_all, max_syms_per_tu, allow_compact_kept);
}

void launch_view_emit_funcs(
    uint32_t num_jobs,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const uint8_t* d_code_arena,
    const RelocRec* d_reloc_arena,
    const GpuViewTuLayout* d_vlayouts,
    uint8_t* d_payload_buf,
    VramViewRelaDesc* d_relas,
    const uint32_t* d_sym_to_elf_all,
    uint32_t max_syms_per_tu)
{
    if (num_jobs == 0u) return;
    uint32_t fg = (num_jobs + 3u) / 4u;
    if (fg > 65535u) fg = 65535u;
    k_view_emit_funcs<<<fg, 128>>>(
        d_envs, d_jobs, num_jobs, d_code_arena, d_reloc_arena, d_vlayouts,
        d_payload_buf, d_relas, d_sym_to_elf_all, max_syms_per_tu);
}

} // namespace arch_d
