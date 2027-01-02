#include "linker/gpu_linker.hpp"
#include "core/dev_utils.cuh"
#include <cuda_runtime.h>
#include <cstring>

namespace gpu_linker {

namespace {

__device__ __forceinline__ bool dev_sym_names_equal(
    const uint8_t*    d_blob,
    const GpuObjMeta* d_objs,
    const GpuInSym&   a,
    const GpuInSym&   b)
{
    if (a.name_hash != b.name_hash || a.name_len != b.name_len) return false;
    const char* pa = reinterpret_cast<const char*>(
        d_blob + d_objs[a.obj_idx].buf_off + d_objs[a.obj_idx].strtab_off + a.name_off);
    const char* pb = reinterpret_cast<const char*>(
        d_blob + d_objs[b.obj_idx].buf_off + d_objs[b.obj_idx].strtab_off + b.name_off);
    for (uint32_t i = 0; i < a.name_len; i++) {
        if (pa[i] != pb[i]) return false;
    }
    return true;
}

// Determine whether an input symbol participates in the global symbol table
__device__ __forceinline__ bool dev_is_global_sym(const GpuInSym& s) {
    if (s.st_bind == elf64::STB_LOCAL) return false;
    if (s.name_len == 0 || s.name_hash == 0ULL) return false;
    if (s.st_type == elf64::STT_SECTION || s.st_type == STT_FILE) return false;
    return true;
}

// Compute symbol priority rank:
//   5 = Strong Defined (in live section or SHN_ABS)
//   4 = Weak Defined (in live section or SHN_ABS)
//   3 = COMMON (SHN_COMMON)
//   2 = Strong Undefined (SHN_UNDEF + STB_GLOBAL)
//   1 = Weak Undefined (SHN_UNDEF + STB_WEAK)
__device__ __forceinline__ uint32_t dev_sym_rank(
    const GpuInSym&   s,
    const GpuObjMeta& obj,
    const uint8_t*    d_sec_live)
{
    if (s.st_shndx_full == elf64::SHN_UNDEF) {
        return (s.st_bind == elf64::STB_WEAK) ? 1u : 2u;
    }
    if (s.st_shndx_full == SHN_COMMON) {
        return 3u;
    }
    if (s.st_shndx_full == SHN_ABS) {
        return (s.st_bind == elf64::STB_WEAK) ? 4u : 5u;
    }
    // Check if defining section was discarded (e.g. duplicate COMDAT)
    if (s.st_shndx_full < obj.num_secs && d_sec_live[obj.sec_base + s.st_shndx_full] == 0) {
        // Symbol in discarded COMDAT section acts as undefined reference
        return (s.st_bind == elf64::STB_WEAK) ? 1u : 2u;
    }
    return (s.st_bind == elf64::STB_WEAK) ? 4u : 5u;
}

// Kernel 1: Lock-free parallel open-addressing hash table insertion using 32-bit atomicCAS!
// Because d_in_syms and d_blob are completely immutable during this kernel, storing
// the canonical in_sym_idx via atomicCAS is 100% race-free and deterministic per slot.
__global__ void k_ht_insert_syms(
    const uint8_t*    d_blob,
    const GpuObjMeta* d_objs,
    const GpuInSym*   d_in_syms,
    uint32_t          total_syms,
    uint32_t*         d_ht_owner, // [ht_cap], initialized to INVALID_U32
    uint32_t          ht_mask,
    uint32_t*         d_sym_to_slot)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_syms) return;

    const GpuInSym& s = d_in_syms[i];
    if (!dev_is_global_sym(s)) {
        d_sym_to_slot[i] = INVALID_U32;
        return;
    }

    uint32_t slot = (uint32_t)(s.name_hash & (uint64_t)ht_mask);
    while (true) {
        uint32_t prev = atomicCAS(&d_ht_owner[slot], INVALID_U32, i);
        if (prev == INVALID_U32) {
            d_sym_to_slot[i] = slot;
            return;
        }
        if (dev_sym_names_equal(d_blob, d_objs, d_in_syms[prev], s)) {
            d_sym_to_slot[i] = slot;
            return;
        }
        slot = (slot + 1u) & ht_mask;
    }
}

// Kernel 2: Assign compact global symbol IDs [0 .. num_global_syms - 1] to occupied HT slots
__global__ void k_ht_compact_slots(
    const uint32_t* d_ht_owner,
    uint32_t        ht_cap,
    uint32_t*       d_slot_to_gid,
    uint32_t*       d_gid_count)
{
    uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= ht_cap) return;

    if (d_ht_owner[slot] != INVALID_U32) {
        uint32_t gid = atomicAdd(d_gid_count, 1u);
        d_slot_to_gid[slot] = gid;
    } else {
        d_slot_to_gid[slot] = INVALID_U32;
    }
}

__device__ __forceinline__ uint32_t dev_vis_constrain_rank(uint8_t st_other) {
    uint8_t v = st_other & 3u;
    if (v == 0u) return 0u; // STV_DEFAULT
    if (v == 3u) return 1u; // STV_PROTECTED
    if (v == 2u) return 2u; // STV_HIDDEN
    return 3u;              // STV_INTERNAL
}

__device__ __forceinline__ uint8_t dev_rank_to_vis(uint32_t r) {
    if (r == 3u) return STV_INTERNAL;
    if (r == 2u) return STV_HIDDEN;
    if (r == 1u) return STV_PROTECTED;
    return STV_DEFAULT;
}

// Kernel 3: Write back global_sym_idx to d_in_syms[] and compute per-global winning priority key!
__global__ void k_resolve_priority(
    const GpuObjMeta* d_objs,
    GpuInSym*         d_in_syms,
    uint32_t          total_syms,
    const uint32_t*   d_sym_to_slot,
    const uint32_t*   d_slot_to_gid,
    const uint8_t*    d_sec_live,
    unsigned long long* d_best_key,
    unsigned long long* d_common_size,
    unsigned long long* d_common_align,
    uint32_t*           d_vis_rank)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_syms) return;

    uint32_t slot = d_sym_to_slot[i];
    if (slot == INVALID_U32) {
        d_in_syms[i].global_sym_idx = -1;
        return;
    }
    uint32_t gid = d_slot_to_gid[slot];
    d_in_syms[i].global_sym_idx = (int32_t)gid;

    const GpuInSym& s = d_in_syms[i];
    uint32_t vrank = dev_vis_constrain_rank(s.st_other);
    if (vrank != 0u) atomicMax(&d_vis_rank[gid], vrank);

    uint32_t rank = dev_sym_rank(s, d_objs[s.obj_idx], d_sec_live);
    // Higher rank wins; among equal rank, smaller flat sym index (earlier object in link order) wins!
    unsigned long long key = ((unsigned long long)rank << 32) | (unsigned long long)(0xFFFFFFFFu - i);
    atomicMax(&d_best_key[gid], key);

    if (rank == 3u) {
        atomicMax(&d_common_size[gid],  (unsigned long long)s.st_size);
        atomicMax(&d_common_align[gid], (unsigned long long)(s.st_value > 0 ? s.st_value : 1ULL));
    }
}

// Kernel 4: Initialize d_global_syms[] cleanly before winners commit
__global__ void k_init_global_syms(GpuGlobalSym* d_gsyms, uint32_t num_gsyms) {
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= num_gsyms) return;
    GpuGlobalSym z;
    memset(&z, 0, sizeof(z));
    z.name_obj_idx        = INVALID_U32;
    z.def_obj_idx         = INVALID_U32;
    z.def_in_sec_idx      = INVALID_U32;
    z.def_sym_idx         = INVALID_U32;
    z.dso_idx             = INVALID_U32;
    z.dup_obj_idx         = INVALID_U32;
    z.first_ref_reloc_idx = INVALID_U32;
    d_gsyms[g] = z;
}

// Kernel 5: Unique winning symbol commits definition into d_global_syms[gid];
// any competing strong definition records dup_obj_idx for multiple-definition diagnostics!
__global__ void k_commit_winners(
    const GpuObjMeta*         d_objs,
    const GpuInSym*           d_in_syms,
    uint32_t                  total_syms,
    const uint8_t*            d_sec_live,
    const unsigned long long* d_best_key,
    const unsigned long long* d_common_size,
    const unsigned long long* d_common_align,
    GpuGlobalSym*             d_gsyms)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_syms) return;

    const GpuInSym& s = d_in_syms[i];
    if (s.global_sym_idx < 0) return;
    uint32_t gid = (uint32_t)s.global_sym_idx;

    const GpuObjMeta& obj = d_objs[s.obj_idx];
    uint32_t rank = dev_sym_rank(s, obj, d_sec_live);
    unsigned long long key = ((unsigned long long)rank << 32) | (unsigned long long)(0xFFFFFFFFu - i);

    if (key == d_best_key[gid]) {
        GpuGlobalSym& g = d_gsyms[gid];
        g.name_hash    = s.name_hash;
        g.name_obj_idx = s.obj_idx;
        g.name_off     = s.name_off;
        g.name_len     = s.name_len;
        g.st_type      = s.st_type;
        g.st_bind      = s.st_bind;

        if (rank == 5u || rank == 4u) {
            g.state       = (rank == 5u) ? SYM_STRONG_DEF : SYM_WEAK_DEF;
            g.def_obj_idx = s.obj_idx;
            g.def_sym_idx = i;
            g.st_value    = s.st_value;
            g.st_size     = s.st_size;
            if (s.st_shndx_full == SHN_ABS) {
                g.def_in_sec_idx = INVALID_U32;
                g.is_abs         = 1;
            } else {
                g.def_in_sec_idx = obj.sec_base + s.st_shndx_full;
                g.is_abs         = 0;
            }
            if (s.st_type == elf64::STT_TLS) g.flags |= GSYM_IS_TLS;
            if (s.st_type == STT_GNU_IFUNC)  g.flags |= GSYM_IS_IFUNC;
        } else if (rank == 3u) {
            g.state          = SYM_COMMON;
            g.def_obj_idx    = s.obj_idx;
            g.def_in_sec_idx = INVALID_U32;
            g.def_sym_idx    = i;
            g.st_value       = (uint64_t)d_common_align[gid]; // alignment!
            g.st_size        = (uint64_t)d_common_size[gid];
            g.st_type        = elf64::STT_OBJECT;
        } else {
            g.state          = (rank == 1u) ? SYM_WEAK_UNDEF : SYM_UNDEF;
            g.def_obj_idx    = INVALID_U32;
            g.def_in_sec_idx = INVALID_U32;
            g.def_sym_idx    = INVALID_U32;
            g.st_value       = 0;
            g.st_size        = 0;
        }
    }
}

// Kernel 5b: Separate pass for duplicate strong-definition flagging (strictly after commit to avoid struct races!)
__global__ void k_flag_duplicates(
    const GpuObjMeta*         d_objs,
    const GpuInSym*           d_in_syms,
    uint32_t                  total_syms,
    const uint8_t*            d_sec_live,
    const unsigned long long* d_best_key,
    GpuGlobalSym*             d_gsyms)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_syms) return;

    const GpuInSym& s = d_in_syms[i];
    if (s.global_sym_idx < 0) return;
    uint32_t gid = (uint32_t)s.global_sym_idx;

    uint32_t rank = dev_sym_rank(s, d_objs[s.obj_idx], d_sec_live);
    if (rank != 5u) return;

    unsigned long long key = ((unsigned long long)rank << 32) | (unsigned long long)(0xFFFFFFFFu - i);
    if (key != d_best_key[gid]) {
        atomicMin(&d_gsyms[gid].dup_obj_idx, s.obj_idx);
    }
}

// Kernel 6: Classify all live relocations in parallel -> mark referenced symbols,
// PLT / GOT / GOTTPOFF / COPY / ADDR_TAKEN flags, and record first referencing reloc!
__global__ void k_classify_reloc_refs(
    const GpuRelocWork* d_relocs,
    uint32_t            total_relocs,
    const uint8_t*      d_sec_live,
    GpuInSym*           d_in_syms,
    uint32_t*           d_gsym_flag_bits, // [num_gsyms], atomicOr-safe 32-bit flags
    uint32_t*           d_gsym_first_ref, // [num_gsyms], atomicMin-safe
    uint32_t*           d_local_flag_bits)// [total_syms], atomicOr-safe for local GOT/GOTTPOFF
{
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total_relocs) return;

    const GpuRelocWork& w = d_relocs[r];
    if (w.r_type == R_X86_64_NONE) return;
    if (w.target_in_sec_idx == INVALID_U32 || d_sec_live[w.target_in_sec_idx] == 0) return;
    if (w.in_sym_idx == INVALID_U32) return;

    const GpuInSym& sym = d_in_syms[w.in_sym_idx];
    uint32_t rt = w.r_type;

    bool is_got_reloc = (rt == R_X86_64_GOTPCREL || rt == R_X86_64_GOTPCRELX ||
                         rt == R_X86_64_REX_GOTPCRELX || rt == R_X86_64_GOT32 ||
                         rt == R_X86_64_GOT64 || rt == R_X86_64_GOTPCREL64);
    bool is_gottpoff  = (rt == R_X86_64_GOTTPOFF);
    bool is_plt_reloc = (rt == R_X86_64_PLT32 || rt == R_X86_64_PLTOFF64);
    bool is_direct_addr = (rt == R_X86_64_64 || rt == R_X86_64_PC32 || rt == R_X86_64_32 ||
                           rt == R_X86_64_32S || rt == R_X86_64_PC64 ||
                           rt == R_X86_64_16 || rt == R_X86_64_PC16 ||
                           rt == R_X86_64_8  || rt == R_X86_64_PC8);

    if (sym.global_sym_idx < 0) {
        // Local symbol: check if it needs a GOT or GOTTPOFF slot
        uint32_t lbits = 0;
        if (is_got_reloc) lbits |= 1u;
        if (is_gottpoff)  lbits |= 2u;
        if (lbits != 0) atomicOr(&d_local_flag_bits[w.in_sym_idx], lbits);
        return;
    }

    uint32_t gid = (uint32_t)sym.global_sym_idx;
    uint32_t bits = GSYM_REFERENCED;
    if (is_got_reloc)   bits |= GSYM_NEEDS_GOT;
    if (is_gottpoff)    bits |= GSYM_NEEDS_GOTTPOFF;
    if (is_plt_reloc)   bits |= GSYM_NEEDS_PLT;
    if (is_direct_addr) bits |= GSYM_ADDR_TAKEN;

    atomicOr(&d_gsym_flag_bits[gid], bits);
    atomicMin(&d_gsym_first_ref[gid], r);
}

// Kernel 7: Merge atomic flag bits & merged visibility into GpuGlobalSym and GpuInSym cleanly
__global__ void k_apply_ref_flags(
    GpuGlobalSym*   d_gsyms,
    const uint32_t* d_gsym_flag_bits,
    const uint32_t* d_gsym_first_ref,
    const uint32_t* d_vis_rank,
    uint32_t        num_gsyms)
{
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= num_gsyms) return;
    d_gsyms[g].flags |= (uint8_t)(d_gsym_flag_bits[g] & 0xFFu);
    d_gsyms[g].first_ref_reloc_idx = d_gsym_first_ref[g];
    d_gsyms[g].st_other = dev_rank_to_vis(d_vis_rank[g]);
}

__global__ void k_apply_local_flags(
    GpuInSym*       d_in_syms,
    const uint32_t* d_local_flag_bits,
    uint32_t        total_syms)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_syms) return;
    uint32_t lb = d_local_flag_bits[i];
    if (lb != 0) d_in_syms[i].local_flags = (uint8_t)(lb & 0xFFu);
}

} // namespace

void GpuSymResolveOutput::release_device() {
    if (d_global_syms) {
        cudaFree(d_global_syms);
        d_global_syms = nullptr;
    }
}

bool gpu_sym_resolve_all(
    const uint8_t*       d_obj_blob,
    GpuIndexOutput&      idx,
    const uint8_t*       h_sec_live_mask,
    GpuSymResolveOutput& out,
    std::string&         err_msg)
{
    out.release_device();
    out.num_global_syms = 0;
    out.h_global_syms.clear();

    uint32_t total_syms   = idx.total_syms;
    uint32_t total_secs   = idx.total_secs;
    uint32_t total_relocs = idx.total_relocs;
    if (total_syms == 0) return true;

    // Hash table capacity: next power of 2 >= 4 * total_syms (load factor <= 0.25 -> ~1.1 probes avg!)
    uint32_t ht_cap = 256u;
    while (ht_cap < total_syms * 4u) ht_cap <<= 1u;
    uint32_t ht_mask = ht_cap - 1u;

    uint32_t*           d_ht_owner       = nullptr;
    uint32_t*           d_sym_to_slot    = nullptr;
    uint32_t*           d_slot_to_gid    = nullptr;
    uint32_t*           d_gid_count      = nullptr;
    uint8_t*            d_sec_live       = nullptr;
    unsigned long long* d_best_key       = nullptr;
    unsigned long long* d_common_size    = nullptr;
    unsigned long long* d_common_align   = nullptr;
    uint32_t*           d_vis_rank       = nullptr;
    uint32_t*           d_gsym_flag_bits = nullptr;
    uint32_t*           d_gsym_first_ref = nullptr;
    uint32_t*           d_local_flags    = nullptr;

    cudaError_t ce = cudaSuccess;
    auto cleanup_tmps = [&]() {
        if (d_ht_owner)       cudaFree(d_ht_owner);
        if (d_sym_to_slot)    cudaFree(d_sym_to_slot);
        if (d_slot_to_gid)    cudaFree(d_slot_to_gid);
        if (d_gid_count)      cudaFree(d_gid_count);
        if (d_sec_live)       cudaFree(d_sec_live);
        if (d_best_key)       cudaFree(d_best_key);
        if (d_common_size)    cudaFree(d_common_size);
        if (d_common_align)   cudaFree(d_common_align);
        if (d_vis_rank)       cudaFree(d_vis_rank);
        if (d_gsym_flag_bits) cudaFree(d_gsym_flag_bits);
        if (d_gsym_first_ref) cudaFree(d_gsym_first_ref);
        if (d_local_flags)    cudaFree(d_local_flags);
    };
    auto fail = [&](const char* where) -> bool {
        cleanup_tmps();
        out.release_device();
        err_msg = std::string("gpu_sym_resolve: ") + where + ": " + cudaGetErrorString(ce);
        return false;
    };

    if ((ce = cudaMalloc(&d_ht_owner,    ht_cap * sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_ht_owner");
    if ((ce = cudaMalloc(&d_sym_to_slot, total_syms * sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_sym_to_slot");
    if ((ce = cudaMalloc(&d_slot_to_gid, ht_cap * sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_slot_to_gid");
    if ((ce = cudaMalloc(&d_gid_count,   sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_gid_count");
    if ((ce = cudaMalloc(&d_sec_live,    (total_secs > 0 ? total_secs : 1u))) != cudaSuccess) return fail("malloc d_sec_live");

    if ((ce = cudaMemset(d_ht_owner, 0xFF, ht_cap * sizeof(uint32_t))) != cudaSuccess) return fail("memset d_ht_owner");
    if ((ce = cudaMemset(d_gid_count, 0, sizeof(uint32_t))) != cudaSuccess) return fail("memset d_gid_count");
    if (total_secs > 0) {
        if ((ce = cudaMemcpy(d_sec_live, h_sec_live_mask, total_secs, cudaMemcpyHostToDevice)) != cudaSuccess)
            return fail("H2D d_sec_live");
    }

    // 1. Insert all non-local symbols into GPU lock-free hash table
    k_ht_insert_syms<<<(total_syms + 255u) / 256u, 256>>>(
        d_obj_blob, idx.d_objs, idx.d_in_syms, total_syms, d_ht_owner, ht_mask, d_sym_to_slot);
    if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_ht_insert_syms");

    // 2. Compact occupied slots to global_sym_idx [0 .. num_global_syms-1]
    k_ht_compact_slots<<<(ht_cap + 255u) / 256u, 256>>>(
        d_ht_owner, ht_cap, d_slot_to_gid, d_gid_count);
    if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_ht_compact_slots");

    uint32_t num_gsyms = 0;
    if ((ce = cudaMemcpy(&num_gsyms, d_gid_count, sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return fail("D2H d_gid_count");
    out.num_global_syms = num_gsyms;

    if (num_gsyms > 0) {
        if ((ce = cudaMalloc(&out.d_global_syms, num_gsyms * sizeof(GpuGlobalSym))) != cudaSuccess) return fail("malloc d_global_syms");
        if ((ce = cudaMalloc(&d_best_key,        num_gsyms * sizeof(unsigned long long))) != cudaSuccess) return fail("malloc d_best_key");
        if ((ce = cudaMalloc(&d_common_size,     num_gsyms * sizeof(unsigned long long))) != cudaSuccess) return fail("malloc d_common_size");
        if ((ce = cudaMalloc(&d_common_align,    num_gsyms * sizeof(unsigned long long))) != cudaSuccess) return fail("malloc d_common_align");
        if ((ce = cudaMalloc(&d_vis_rank,        num_gsyms * sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_vis_rank");
        if ((ce = cudaMalloc(&d_gsym_flag_bits,  num_gsyms * sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_gsym_flag_bits");
        if ((ce = cudaMalloc(&d_gsym_first_ref,  num_gsyms * sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_gsym_first_ref");
        if ((ce = cudaMalloc(&d_local_flags,     total_syms * sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_local_flags");

        if ((ce = cudaMemset(d_best_key,       0, num_gsyms * sizeof(unsigned long long))) != cudaSuccess) return fail("memset d_best_key");
        if ((ce = cudaMemset(d_common_size,    0, num_gsyms * sizeof(unsigned long long))) != cudaSuccess) return fail("memset d_common_size");
        if ((ce = cudaMemset(d_common_align,   0, num_gsyms * sizeof(unsigned long long))) != cudaSuccess) return fail("memset d_common_align");
        if ((ce = cudaMemset(d_vis_rank,       0, num_gsyms * sizeof(uint32_t))) != cudaSuccess) return fail("memset d_vis_rank");
        if ((ce = cudaMemset(d_gsym_flag_bits, 0, num_gsyms * sizeof(uint32_t))) != cudaSuccess) return fail("memset d_gsym_flag_bits");
        if ((ce = cudaMemset(d_gsym_first_ref, 0xFF, num_gsyms * sizeof(uint32_t))) != cudaSuccess) return fail("memset d_gsym_first_ref");
        if ((ce = cudaMemset(d_local_flags,    0, total_syms * sizeof(uint32_t))) != cudaSuccess) return fail("memset d_local_flags");

        // 3. Priority resolution (Strong > Weak > COMMON > StrongUndef > WeakUndef) + visibility merge
        k_resolve_priority<<<(total_syms + 255u) / 256u, 256>>>(
            idx.d_objs, idx.d_in_syms, total_syms, d_sym_to_slot, d_slot_to_gid,
            d_sec_live, d_best_key, d_common_size, d_common_align, d_vis_rank);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_resolve_priority");

        // 4. Initialize & commit winners + flag duplicates
        k_init_global_syms<<<(num_gsyms + 255u) / 256u, 256>>>(out.d_global_syms, num_gsyms);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_init_global_syms");

        k_commit_winners<<<(total_syms + 255u) / 256u, 256>>>(
            idx.d_objs, idx.d_in_syms, total_syms, d_sec_live,
            d_best_key, d_common_size, d_common_align, out.d_global_syms);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_commit_winners");

        k_flag_duplicates<<<(total_syms + 255u) / 256u, 256>>>(
            idx.d_objs, idx.d_in_syms, total_syms, d_sec_live,
            d_best_key, out.d_global_syms);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_flag_duplicates");

        // 5. Classify all live relocations -> reference / GOT / PLT / GOTTPOFF / ADDR_TAKEN
        if (total_relocs > 0) {
            k_classify_reloc_refs<<<(total_relocs + 255u) / 256u, 256>>>(
                idx.d_relocs, total_relocs, d_sec_live, idx.d_in_syms,
                d_gsym_flag_bits, d_gsym_first_ref, d_local_flags);
            if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_classify_reloc_refs");
        }

        k_apply_ref_flags<<<(num_gsyms + 255u) / 256u, 256>>>(
            out.d_global_syms, d_gsym_flag_bits, d_gsym_first_ref, d_vis_rank, num_gsyms);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_apply_ref_flags");

        k_apply_local_flags<<<(total_syms + 255u) / 256u, 256>>>(
            idx.d_in_syms, d_local_flags, total_syms);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_apply_local_flags");

        // Copy global symbols and updated d_in_syms (with global_sym_idx & local_flags) back to host
        out.h_global_syms.resize(num_gsyms);
        if ((ce = cudaMemcpy(out.h_global_syms.data(), out.d_global_syms,
                             num_gsyms * sizeof(GpuGlobalSym), cudaMemcpyDeviceToHost)) != cudaSuccess)
            return fail("D2H d_global_syms");
        if ((ce = cudaMemcpy(idx.h_in_syms.data(), idx.d_in_syms,
                             total_syms * sizeof(GpuInSym), cudaMemcpyDeviceToHost)) != cudaSuccess)
            return fail("D2H d_in_syms");
    }

    cleanup_tmps();
    return true;
}

} // namespace gpu_linker
