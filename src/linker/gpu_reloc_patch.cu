#include "linker/gpu_linker.hpp"
#include "core/dev_utils.cuh"
#include <cuda_runtime.h>
#include <climits>
#include <cstring>

namespace gpu_linker {

namespace {

static constexpr uint32_t MAX_RELOC_ERRS = 256u;

// Safe unaligned little-endian stores (immune to CUDA misaligned-address faults!)
__device__ __forceinline__ void dev_store_u8(uint8_t* p, uint8_t v) {
    p[0] = v;
}
__device__ __forceinline__ void dev_store_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}
__device__ __forceinline__ void dev_store_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
__device__ __forceinline__ void dev_store_u64(uint8_t* p, uint64_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    p[4] = (uint8_t)((v >> 32) & 0xFFu);
    p[5] = (uint8_t)((v >> 40) & 0xFFu);
    p[6] = (uint8_t)((v >> 48) & 0xFFu);
    p[7] = (uint8_t)((v >> 56) & 0xFFu);
}

__device__ __forceinline__ void record_reloc_err(
    GpuRelocErr* d_errs,
    uint32_t*    d_err_cnt,
    uint32_t     reloc_idx,
    uint32_t     err_kind,
    uint64_t     computed_val,
    uint64_t     site_vaddr)
{
    uint32_t slot = atomicAdd(d_err_cnt, 1u);
    if (slot < MAX_RELOC_ERRS) {
        d_errs[slot].reloc_idx    = reloc_idx;
        d_errs[slot].err_kind     = err_kind;
        d_errs[slot].computed_val = computed_val;
        d_errs[slot].site_vaddr   = site_vaddr;
    }
}

// Kernel 1: Fill executable segment range with 0x90 (NOP) so alignment gaps between
// .init/.fini/.text fragments execute cleanly without hitting 0x0000!
__global__ void k_fill_rx_nop(uint8_t* d_out, uint64_t rx_start, uint64_t rx_end) {
    uint64_t len = (rx_end > rx_start) ? (rx_end - rx_start) : 0ULL;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint8_t* base = d_out + rx_start;

    // 16-byte vectorized uint4 NOP fill where aligned
    uint64_t vec_start = (rx_start + 15ULL) & ~15ULL;
    uint64_t vec_end   = rx_end & ~15ULL;
    if (vec_end > vec_start) {
        uint64_t head = vec_start - rx_start;
        for (uint64_t i = idx; i < head; i += stride) base[i] = 0x90u;

        uint64_t nvec = (vec_end - vec_start) >> 4;
        uint4* vdst = reinterpret_cast<uint4*>(d_out + vec_start);
        uint4 nop4 = make_uint4(0x90909090u, 0x90909090u, 0x90909090u, 0x90909090u);
        for (uint64_t v = idx; v < nvec; v += stride) vdst[v] = nop4;

        uint64_t tail_off = vec_end - rx_start;
        for (uint64_t i = tail_off + idx; i < len; i += stride) base[i] = 0x90u;
    } else {
        for (uint64_t i = idx; i < len; i += stride) base[i] = 0x90u;
    }
}

// Kernel 2: 82-SM parallel uint4 (128-bit) vectorized section scatter!
// Each CTA processes one (or grid-strided) live PROGBITS input section, copying
// bytes directly from d_obj_blob into d_out_image at peak VRAM bandwidth.
__global__ void k_scatter_sections_vec128(
    const uint8_t*    d_blob,
    const GpuObjMeta* d_objs,
    const GpuInSec*   d_in_secs,
    uint32_t          total_secs,
    uint8_t*          d_out,
    uint64_t          out_size)
{
    for (uint32_t si = blockIdx.x; si < total_secs; si += gridDim.x) {
        const GpuInSec& sec = d_in_secs[si];
        if (sec.merged_sec_idx == INVALID_U32) continue;
        if (sec.sh_type == elf64::SHT_NOBITS) continue;
        if (sec.sh_size == 0 || sec.out_file_off == INVALID_U64) continue;

        const GpuObjMeta& obj = d_objs[sec.obj_idx];
        if (sec.sh_offset + sec.sh_size > obj.buf_size) continue;
        if (sec.out_file_off + sec.sh_size > out_size) continue;

        const uint8_t* src = d_blob + obj.buf_off + sec.sh_offset;
        uint8_t*       dst = d_out + sec.out_file_off;
        uint64_t       n   = sec.sh_size;

        uintptr_t sa = reinterpret_cast<uintptr_t>(src);
        uintptr_t da = reinterpret_cast<uintptr_t>(dst);

        if ((sa & 15u) == (da & 15u) && n >= 32ULL) {
            uint64_t head = (16ULL - (sa & 15ULL)) & 15ULL;
            for (uint64_t i = threadIdx.x; i < head; i += blockDim.x) dst[i] = src[i];

            uint64_t nvec = (n - head) >> 4;
            const uint4* vsrc = reinterpret_cast<const uint4*>(src + head);
            uint4*       vdst = reinterpret_cast<uint4*>(dst + head);
            for (uint64_t v = threadIdx.x; v < nvec; v += blockDim.x) vdst[v] = vsrc[v];

            uint64_t tail_start = head + (nvec << 4);
            for (uint64_t i = tail_start + threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
        } else if ((sa & 3u) == (da & 3u) && n >= 16ULL) {
            uint64_t head = (4ULL - (sa & 3ULL)) & 3ULL;
            for (uint64_t i = threadIdx.x; i < head; i += blockDim.x) dst[i] = src[i];

            uint64_t nw = (n - head) >> 2;
            const uint32_t* wsrc = reinterpret_cast<const uint32_t*>(src + head);
            uint32_t*       wdst = reinterpret_cast<uint32_t*>(dst + head);
            for (uint64_t w = threadIdx.x; w < nw; w += blockDim.x) wdst[w] = wsrc[w];

            uint64_t tail_start = head + (nw << 2);
            for (uint64_t i = tail_start + threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
        } else {
            for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
        }
    }
}

// Kernel 3: Parallel x86_64 relocation patching across ALL live relocations!
__global__ void k_patch_relocs(
    const GpuObjMeta*   d_objs,
    const GpuInSec*     d_in_secs,
    const GpuInSym*     d_in_syms,
    const GpuGlobalSym* d_gsyms,
    const GpuRelocWork* d_relocs,
    uint32_t            total_relocs,
    GpuPatchParams      params,
    uint8_t*            d_out,
    uint32_t*           d_patched_cnt,
    uint32_t*           d_relax_cnt,
    GpuRelocErr*        d_errs,
    uint32_t*           d_err_cnt)
{
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total_relocs) return;

    const GpuRelocWork& w = d_relocs[r];
    if (w.r_type == R_X86_64_NONE) return;
    if (w.target_in_sec_idx == INVALID_U32 || w.in_sym_idx == INVALID_U32) return;

    const GpuInSec& tsec = d_in_secs[w.target_in_sec_idx];
    if (tsec.merged_sec_idx == INVALID_U32 || tsec.sh_type == elf64::SHT_NOBITS ||
        tsec.out_file_off == INVALID_U64) {
        return;
    }

    const bool is_non_alloc = ((tsec.sh_flags & elf64::SHF_ALLOC) == 0);

    uint64_t P       = tsec.out_vaddr + w.r_offset;
    uint64_t out_off = tsec.out_file_off + w.r_offset;
    int64_t  A       = w.r_addend;

    // Resolve symbol value S, PLT L, GOT G, GOTTPOFF GT, size, and static-def flag
    const GpuInSym& sym = d_in_syms[w.in_sym_idx];
    uint64_t S        = 0;
    uint64_t L        = 0;
    uint64_t G        = 0;
    uint64_t GT       = 0;
    uint64_t sym_size = 0;
    bool is_static_def          = false;
    bool is_tls                 = false;
    bool sym_undef_or_discarded = false;

    if (sym.global_sym_idx < 0) {
        // Local symbol
        sym_size = sym.st_size;
        G        = sym.local_got_vaddr;
        GT       = sym.local_gottpoff_vaddr;
        if (sym.st_shndx_full == SHN_ABS) {
            S = sym.st_value;
            L = S;
            is_static_def = true;
        } else if (sym.st_shndx_full == elf64::SHN_UNDEF) {
            S = 0;
            L = 0;
            is_static_def = false;
            sym_undef_or_discarded = true;
        } else {
            const GpuObjMeta& obj = d_objs[sym.obj_idx];
            if (sym.st_shndx_full < obj.num_secs) {
                const GpuInSec& dsec = d_in_secs[obj.sec_base + sym.st_shndx_full];
                if (dsec.merged_sec_idx == INVALID_U32) {
                    S = 0;
                    L = 0;
                    is_static_def = false;
                    sym_undef_or_discarded = true;
                } else {
                    S = dsec.out_vaddr + sym.st_value;
                    L = S;
                    is_tls = (sym.st_type == elf64::STT_TLS) || ((dsec.sh_flags & elf64::SHF_TLS) != 0);
                    is_static_def = !is_tls && (sym.st_type != STT_GNU_IFUNC);
                }
            } else {
                sym_undef_or_discarded = true;
            }
        }
    } else {
        // Global symbol
        const GpuGlobalSym& g = d_gsyms[sym.global_sym_idx];
        sym_size = g.st_size;
        G        = g.got_vaddr;
        GT       = g.gottpoff_vaddr;
        is_tls   = (g.flags & GSYM_IS_TLS) != 0;
        bool is_ifunc = (g.flags & GSYM_IS_IFUNC) != 0;

        if (g.state == SYM_UNDEF) {
            if (!is_non_alloc) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_UNDEF_SYM, 0, P);
                return;
            }
            S = 0;
            L = 0;
            sym_undef_or_discarded = true;
        } else if (g.state == SYM_DYNAMIC) {
            if (g.copy_vaddr != 0)     S = g.copy_vaddr;
            else if (g.plt_vaddr != 0) S = g.plt_vaddr;
            else {
                S = 0;
                if (is_non_alloc) sym_undef_or_discarded = true;
            }
            L = (g.plt_vaddr != 0) ? g.plt_vaddr : S;
            is_static_def = false;
        } else if (g.state == SYM_WEAK_UNDEF) {
            S = 0;
            L = 0;
            is_static_def = false;
            sym_undef_or_discarded = true;
        } else {
            // SYM_STRONG_DEF, SYM_WEAK_DEF, SYM_COMMON, SYM_SYNTHETIC
            S = (is_ifunc && g.plt_vaddr != 0) ? g.plt_vaddr : g.resolved_vaddr;
            L = (g.plt_vaddr != 0) ? g.plt_vaddr : S;
            is_static_def = !is_tls && !is_ifunc && (g.is_preemptible == 0);
        }
    }

    auto check_oob = [&](uint64_t width) -> bool {
        if (w.r_offset + width > tsec.sh_size || out_off + width > params.out_image_size) {
            record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OOB_OFFSET, out_off, P);
            return true;
        }
        return false;
    };

    uint8_t* dst = d_out + out_off;
    uint64_t GOT = params.got_base_vaddr;

    // For non-SHF_ALLOC (.debug_*) sections referencing undefined or discarded symbols,
    // write 0 cleanly without error or overflow (matches GNU ld / lld DWARF semantics).
    if (is_non_alloc && sym_undef_or_discarded) {
        switch (w.r_type) {
            case R_X86_64_64:
            case R_X86_64_PC64:
            case R_X86_64_DTPOFF64:
            case R_X86_64_TPOFF64:
            case R_X86_64_SIZE64:
                if (check_oob(8)) return;
                dev_store_u64(dst, 0ULL);
                break;
            case R_X86_64_32:
            case R_X86_64_32S:
            case R_X86_64_PC32:
            case R_X86_64_PLT32:
            case R_X86_64_DTPOFF32:
            case R_X86_64_TPOFF32:
            case R_X86_64_SIZE32:
                if (check_oob(4)) return;
                dev_store_u32(dst, 0u);
                break;
            case R_X86_64_16:
            case R_X86_64_PC16:
                if (check_oob(2)) return;
                dev_store_u16(dst, 0u);
                break;
            case R_X86_64_8:
            case R_X86_64_PC8:
                if (check_oob(1)) return;
                dev_store_u8(dst, 0u);
                break;
            default:
                break;
        }
        atomicAdd(d_patched_cnt, 1u);
        return;
    }

    switch (w.r_type) {
        case R_X86_64_64: {
            if (check_oob(8)) return;
            uint64_t val = (uint64_t)((int64_t)S + A);
            if (params.is_et_dyn && !is_non_alloc && sym.global_sym_idx >= 0) {
                const GpuGlobalSym& g = d_gsyms[sym.global_sym_idx];
                if ((g.state == SYM_DYNAMIC && g.copy_vaddr == 0) || g.is_preemptible != 0) {
                    val = 0ULL;
                }
            }
            dev_store_u64(dst, val);
            break;
        }
        case R_X86_64_PC32: {
            if (check_oob(4)) return;
            int64_t val = (int64_t)S + A - (int64_t)P;
            if (val < INT32_MIN || val > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)val);
            break;
        }
        case R_X86_64_PLT32: {
            if (check_oob(4)) return;
            int64_t val = (int64_t)L + A - (int64_t)P;
            if (val < INT32_MIN || val > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)val);
            break;
        }
        case R_X86_64_GOT32: {
            if (check_oob(4)) return;
            if (G == 0) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_MISSING_GOT, 0, P);
                return;
            }
            int64_t val = (int64_t)G + A - (int64_t)GOT;
            if (val < INT32_MIN || val > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_32S, (uint64_t)val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)val);
            break;
        }
        case R_X86_64_GOTPCREL: {
            if (check_oob(4)) return;
            if (G == 0) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_MISSING_GOT, 0, P);
                return;
            }
            int64_t val = (int64_t)G + A - (int64_t)P;
            if (val < INT32_MIN || val > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)val);
            break;
        }
        case R_X86_64_GOTPCRELX:
        case R_X86_64_REX_GOTPCRELX: {
            if (check_oob(4)) return;
            bool relaxed = false;
            if (params.relax_got && is_static_def && w.r_offset >= 2 && out_off >= 2) {
                uint8_t op    = d_out[out_off - 2];
                uint8_t modrm = d_out[out_off - 1];
                // Relax `mov sym@GOTPCREL(%rip), %reg` (0x8b /r with mod=00, rm=101) -> `lea` (0x8d)
                if (op == 0x8bu && (modrm & 0xc7u) == 0x05u) {
                    int64_t direct = (int64_t)S + A - (int64_t)P;
                    if (direct >= INT32_MIN && direct <= INT32_MAX) {
                        d_out[out_off - 2] = 0x8du;
                        dev_store_u32(dst, (uint32_t)(int32_t)direct);
                        atomicAdd(d_relax_cnt, 1u);
                        relaxed = true;
                    }
                }
            }
            if (!relaxed) {
                if (G == 0) {
                    record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_MISSING_GOT, 0, P);
                    return;
                }
                int64_t val = (int64_t)G + A - (int64_t)P;
                if (val < INT32_MIN || val > INT32_MAX) {
                    record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P);
                    return;
                }
                dev_store_u32(dst, (uint32_t)(int32_t)val);
            }
            break;
        }
        case R_X86_64_32: {
            if (check_oob(4)) return;
            uint64_t val = (uint64_t)((int64_t)S + A);
            if (val > 0xFFFFFFFFULL) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_32, val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)val);
            break;
        }
        case R_X86_64_32S: {
            if (check_oob(4)) return;
            int64_t val = (int64_t)S + A;
            if (val < INT32_MIN || val > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_32S, (uint64_t)val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)val);
            break;
        }
        case R_X86_64_16: {
            if (check_oob(2)) return;
            uint64_t val = (uint64_t)((int64_t)S + A);
            if (val > 0xFFFFULL) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_16, val, P);
                return;
            }
            dev_store_u16(dst, (uint16_t)val);
            break;
        }
        case R_X86_64_PC16: {
            if (check_oob(2)) return;
            int64_t val = (int64_t)S + A - (int64_t)P;
            if (val < -32768LL || val > 32767LL) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_16, (uint64_t)val, P);
                return;
            }
            dev_store_u16(dst, (uint16_t)(int16_t)val);
            break;
        }
        case R_X86_64_8: {
            if (check_oob(1)) return;
            uint64_t val = (uint64_t)((int64_t)S + A);
            if (val > 0xFFULL) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_8, val, P);
                return;
            }
            dev_store_u8(dst, (uint8_t)val);
            break;
        }
        case R_X86_64_PC8: {
            if (check_oob(1)) return;
            int64_t val = (int64_t)S + A - (int64_t)P;
            if (val < -128LL || val > 127LL) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_8, (uint64_t)val, P);
                return;
            }
            dev_store_u8(dst, (uint8_t)(int8_t)val);
            break;
        }
        case R_X86_64_DTPOFF64: {
            if (check_oob(8)) return;
            int64_t dtpoff = (int64_t)(S - params.tls_vaddr) + A;
            dev_store_u64(dst, (uint64_t)dtpoff);
            break;
        }
        case R_X86_64_DTPOFF32: {
            if (check_oob(4)) return;
            int64_t dtpoff = (int64_t)(S - params.tls_vaddr) + A;
            if (dtpoff < INT32_MIN || dtpoff > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_32S, (uint64_t)dtpoff, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)dtpoff);
            break;
        }
        case R_X86_64_TPOFF64: {
            if (check_oob(8)) return;
            int64_t tpoff = (int64_t)(S - params.tls_vaddr) - (int64_t)params.tls_block_size + A;
            dev_store_u64(dst, (uint64_t)tpoff);
            break;
        }
        case R_X86_64_GOTTPOFF: {
            if (check_oob(4)) return;
            if (GT == 0) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_MISSING_TLS, 0, P);
                return;
            }
            int64_t val = (int64_t)GT + A - (int64_t)P;
            if (val < INT32_MIN || val > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)val);
            break;
        }
        case R_X86_64_TPOFF32: {
            if (check_oob(4)) return;
            int64_t tpoff = (int64_t)(S - params.tls_vaddr) - (int64_t)params.tls_block_size + A;
            if (tpoff < INT32_MIN || tpoff > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_32S, (uint64_t)tpoff, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)tpoff);
            break;
        }
        case R_X86_64_PC64: {
            if (check_oob(8)) return;
            int64_t val = (int64_t)S + A - (int64_t)P;
            dev_store_u64(dst, (uint64_t)val);
            break;
        }
        case R_X86_64_GOTOFF64: {
            if (check_oob(8)) return;
            int64_t val = (int64_t)S + A - (int64_t)GOT;
            dev_store_u64(dst, (uint64_t)val);
            break;
        }
        case R_X86_64_GOTPC32: {
            if (check_oob(4)) return;
            int64_t val = (int64_t)GOT + A - (int64_t)P;
            if (val < INT32_MIN || val > INT32_MAX) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_PC32, (uint64_t)val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)(int32_t)val);
            break;
        }
        case R_X86_64_GOT64: {
            if (check_oob(8)) return;
            if (G == 0) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_MISSING_GOT, 0, P);
                return;
            }
            dev_store_u64(dst, (uint64_t)((int64_t)G + A - (int64_t)GOT));
            break;
        }
        case R_X86_64_GOTPCREL64: {
            if (check_oob(8)) return;
            if (G == 0) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_MISSING_GOT, 0, P);
                return;
            }
            dev_store_u64(dst, (uint64_t)((int64_t)G + A - (int64_t)P));
            break;
        }
        case R_X86_64_GOTPC64: {
            if (check_oob(8)) return;
            dev_store_u64(dst, (uint64_t)((int64_t)GOT + A - (int64_t)P));
            break;
        }
        case R_X86_64_PLTOFF64: {
            if (check_oob(8)) return;
            dev_store_u64(dst, (uint64_t)((int64_t)L + A - (int64_t)GOT));
            break;
        }
        case R_X86_64_SIZE32: {
            if (check_oob(4)) return;
            uint64_t val = (uint64_t)((int64_t)sym_size + A);
            if (val > 0xFFFFFFFFULL) {
                record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_OVERFLOW_32, val, P);
                return;
            }
            dev_store_u32(dst, (uint32_t)val);
            break;
        }
        case R_X86_64_SIZE64: {
            if (check_oob(8)) return;
            dev_store_u64(dst, (uint64_t)((int64_t)sym_size + A));
            break;
        }
        default: {
            record_reloc_err(d_errs, d_err_cnt, r, RELOC_ERR_UNSUPPORTED, w.r_type, P);
            return;
        }
    }

    atomicAdd(d_patched_cnt, 1u);
}

} // namespace

bool gpu_scatter_and_patch(
    const uint8_t*                   d_obj_blob,
    const GpuIndexOutput&            idx,
    const GpuSymResolveOutput&       symres,
    const std::vector<GpuInSec>&     h_in_secs_laid_out,
    const std::vector<GpuInSym>&     h_in_syms_updated,
    const std::vector<GpuGlobalSym>& h_global_syms_resolved,
    const GpuPatchParams&            params,
    uint64_t                         rx_file_start,
    uint64_t                         rx_file_end,
    std::vector<uint8_t>&            h_out_image,
    GpuPatchStats&                   patch_stats,
    std::string&                     err_msg)
{
    patch_stats = GpuPatchStats{};
    if (params.out_image_size == 0) return true;

    uint8_t*     d_out         = nullptr;
    uint32_t*    d_patched_cnt = nullptr;
    uint32_t*    d_relax_cnt   = nullptr;
    uint32_t*    d_err_cnt     = nullptr;
    GpuRelocErr* d_errs        = nullptr;

    cudaError_t ce = cudaSuccess;
    auto cleanup = [&]() {
        if (d_out)         cudaFree(d_out);
        if (d_patched_cnt) cudaFree(d_patched_cnt);
        if (d_relax_cnt)   cudaFree(d_relax_cnt);
        if (d_err_cnt)     cudaFree(d_err_cnt);
        if (d_errs)        cudaFree(d_errs);
    };
    auto fail = [&](const char* where) -> bool {
        cleanup();
        err_msg = std::string("gpu_reloc_patch: ") + where + ": " + cudaGetErrorString(ce);
        return false;
    };

    // Upload updated layout tables (in_secs with out_vaddr/out_file_off, in_syms with local GOT, global_syms with resolved_vaddr/PLT/GOT/COPY)
    if (!h_in_secs_laid_out.empty()) {
        if ((ce = cudaMemcpy(idx.d_in_secs, h_in_secs_laid_out.data(),
                             h_in_secs_laid_out.size() * sizeof(GpuInSec),
                             cudaMemcpyHostToDevice)) != cudaSuccess)
            return fail("H2D d_in_secs");
    }
    if (!h_in_syms_updated.empty()) {
        if ((ce = cudaMemcpy(idx.d_in_syms, h_in_syms_updated.data(),
                             h_in_syms_updated.size() * sizeof(GpuInSym),
                             cudaMemcpyHostToDevice)) != cudaSuccess)
            return fail("H2D d_in_syms");
    }
    if (!h_global_syms_resolved.empty() && symres.d_global_syms) {
        if ((ce = cudaMemcpy(symres.d_global_syms, h_global_syms_resolved.data(),
                             h_global_syms_resolved.size() * sizeof(GpuGlobalSym),
                             cudaMemcpyHostToDevice)) != cudaSuccess)
            return fail("H2D d_global_syms");
    }

    // Allocate output ELF image in VRAM (zero-initialized, with 0x90 NOP fill on RX code segment)
    if ((ce = cudaMalloc(&d_out, (size_t)params.out_image_size)) != cudaSuccess) return fail("malloc d_out");
    if ((ce = cudaMemset(d_out, 0, (size_t)params.out_image_size)) != cudaSuccess) return fail("memset d_out");

    if (rx_file_end > rx_file_start && rx_file_end <= params.out_image_size) {
        int sm_cnt = gpu_dev_info().sm_count;
        uint32_t grid = (uint32_t)(sm_cnt * 4);
        k_fill_rx_nop<<<grid, 256>>>(d_out, rx_file_start, rx_file_end);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_fill_rx_nop");
    }

    // 82-SM parallel uint4 vectorized section scatter
    if (idx.total_secs > 0) {
        int sm_cnt = gpu_dev_info().sm_count;
        uint32_t max_blocks = (uint32_t)(sm_cnt * 8);
        uint32_t grid = (idx.total_secs < max_blocks) ? idx.total_secs : max_blocks;
        k_scatter_sections_vec128<<<grid, 256>>>(
            d_obj_blob, idx.d_objs, idx.d_in_secs, idx.total_secs, d_out, params.out_image_size);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_scatter_sections_vec128");
    }

    // Parallel relocation patching across ALL relocations
    if ((ce = cudaMalloc(&d_patched_cnt, sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_patched_cnt");
    if ((ce = cudaMalloc(&d_relax_cnt,   sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_relax_cnt");
    if ((ce = cudaMalloc(&d_err_cnt,     sizeof(uint32_t))) != cudaSuccess) return fail("malloc d_err_cnt");
    if ((ce = cudaMalloc(&d_errs,        MAX_RELOC_ERRS * sizeof(GpuRelocErr))) != cudaSuccess) return fail("malloc d_errs");

    if ((ce = cudaMemset(d_patched_cnt, 0, sizeof(uint32_t))) != cudaSuccess) return fail("memset d_patched_cnt");
    if ((ce = cudaMemset(d_relax_cnt,   0, sizeof(uint32_t))) != cudaSuccess) return fail("memset d_relax_cnt");
    if ((ce = cudaMemset(d_err_cnt,     0, sizeof(uint32_t))) != cudaSuccess) return fail("memset d_err_cnt");
    if ((ce = cudaMemset(d_errs,        0, MAX_RELOC_ERRS * sizeof(GpuRelocErr))) != cudaSuccess) return fail("memset d_errs");

    if (!params.skip_relocs && idx.total_relocs > 0) {
        k_patch_relocs<<<(idx.total_relocs + 255u) / 256u, 256>>>(
            idx.d_objs, idx.d_in_secs, idx.d_in_syms, symres.d_global_syms,
            idx.d_relocs, idx.total_relocs, params, d_out,
            d_patched_cnt, d_relax_cnt, d_errs, d_err_cnt);
        if ((ce = cudaGetLastError()) != cudaSuccess) return fail("k_patch_relocs");
    }

    // Read back stats, errors, and patched image
    uint32_t h_err_cnt = 0;
    if ((ce = cudaMemcpy(&patch_stats.num_relocs_patched,  d_patched_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("D2H d_patched_cnt");
    if ((ce = cudaMemcpy(&patch_stats.num_got_relaxations, d_relax_cnt,   sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("D2H d_relax_cnt");
    if ((ce = cudaMemcpy(&h_err_cnt, d_err_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("D2H d_err_cnt");

    if (h_err_cnt > 0) {
        uint32_t n = (h_err_cnt < MAX_RELOC_ERRS) ? h_err_cnt : MAX_RELOC_ERRS;
        patch_stats.errors.resize(n);
        if ((ce = cudaMemcpy(patch_stats.errors.data(), d_errs, n * sizeof(GpuRelocErr), cudaMemcpyDeviceToHost)) != cudaSuccess)
            return fail("D2H d_errs");
    }

    h_out_image.resize((size_t)params.out_image_size);
    if ((ce = cudaMemcpy(h_out_image.data(), d_out, (size_t)params.out_image_size, cudaMemcpyDeviceToHost)) != cudaSuccess)
        return fail("D2H d_out");

    cleanup();
    return true;
}

} // namespace gpu_linker
