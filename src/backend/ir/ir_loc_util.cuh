#pragma once
#include "core/dbg_ir.hpp"
#include <cstdint>

namespace arch_d {

// Propagate d_ir_loc across idx_map[0..old_n] (with idx_map[old_n] == new_n) via a scratch
// buffer tmp_loc[0..new_n) (e.g., reinterpret_cast<uint32_t*>(wsc.buf) after ops copy),
// then copy into dst_loc[0..new_n) in 32-lane parallel. Safe even when dst_loc == src_loc!
__device__ __forceinline__ void ir_loc_remap_via_tmp(
    const uint32_t* __restrict__ src_loc,
    uint32_t* __restrict__ dst_loc,
    uint32_t* __restrict__ tmp_loc,
    uint32_t old_n,
    uint32_t new_n,
    const uint16_t* __restrict__ idx_map,
    uint32_t lane)
{
    if (!src_loc || !dst_loc || !tmp_loc || new_n == 0u) return;
    if (lane == 0u) {
        for (uint32_t k = 0u; k < new_n; k++) tmp_loc[k] = 0u;
        uint32_t pend_pe = 0u;
        uint32_t last_valid = 0u;
        for (uint32_t i = 0u; i < old_n; i++) {
            uint32_t lv = src_loc[i];
            uint32_t base_lv = lv & ~DBG_LOC_PROLOGUE_END;
            if (base_lv != 0u) last_valid = base_lv;
            uint32_t pe = (lv & DBG_LOC_PROLOGUE_END) | pend_pe;
            uint32_t s = (uint32_t)idx_map[i];
            uint32_t e = (uint32_t)idx_map[i + 1u];
            if (s > new_n) s = new_n;
            if (e > new_n) e = new_n;
            uint32_t use_lv = (base_lv != 0u) ? base_lv : last_valid;
            if (s < e) {
                tmp_loc[s] = use_lv | pe;
                pend_pe = 0u;
                for (uint32_t k = s + 1u; k < e; k++) tmp_loc[k] = use_lv;
            } else if (s > e && s < new_n) {
                if (tmp_loc[s] == 0u) {
                    tmp_loc[s] = use_lv | pe;
                    pend_pe = 0u;
                } else if (pe != 0u) {
                    pend_pe = DBG_LOC_PROLOGUE_END;
                }
            } else if (pe != 0u) {
                pend_pe = DBG_LOC_PROLOGUE_END;
            }
        }
        uint32_t cur = 0u;
        for (uint32_t k = 0u; k < new_n; k++) {
            if (tmp_loc[k] != 0u) cur = tmp_loc[k] & ~DBG_LOC_PROLOGUE_END;
            else if (cur != 0u) tmp_loc[k] = cur;
        }
        if (pend_pe != 0u) {
            for (uint32_t k = 0u; k < new_n; k++) {
                if (tmp_loc[k] != 0u) { tmp_loc[k] |= DBG_LOC_PROLOGUE_END; break; }
            }
        }
    }
    __syncwarp();
    for (uint32_t k = lane; k < new_n; k += 32u) dst_loc[k] = tmp_loc[k];
    __syncwarp();
}

// Strict in-place left-to-right compaction (idx_map[i] <= i and idx_map[i+1] - idx_map[i] <= 1)
__device__ __forceinline__ void ir_loc_compact_inplace(
    uint32_t* __restrict__ loc,
    uint32_t old_n,
    uint32_t new_n,
    const uint16_t* __restrict__ idx_map,
    uint32_t lane)
{
    if (!loc || new_n == 0u || new_n > old_n) return;
    if (lane == 0u) {
        uint32_t pend_pe = 0u;
        for (uint32_t i = 0u; i < old_n; i++) {
            uint32_t lv = loc[i];
            uint32_t s = (uint32_t)idx_map[i];
            uint32_t e = (uint32_t)idx_map[i + 1u];
            if (s < e && s < new_n) {
                loc[s] = lv | pend_pe;
                pend_pe = 0u;
            } else if ((lv & DBG_LOC_PROLOGUE_END) != 0u) {
                pend_pe = DBG_LOC_PROLOGUE_END;
            }
        }
        if (pend_pe != 0u) {
            loc[new_n - 1u] |= DBG_LOC_PROLOGUE_END;
        }
    }
    __syncwarp();
}

// Proportional fallback when a pass transforms IR without a monotonic idx_map
// (e.g., DFA jump threading or multi-pass SIMD vectorization): preserves prologue & prologue_end.
__device__ __forceinline__ void ir_loc_copy_approx(
    const uint32_t* __restrict__ src_loc,
    uint32_t* __restrict__ dst_loc,
    uint32_t* __restrict__ tmp_loc,
    uint32_t old_n,
    uint32_t new_n,
    uint32_t lane)
{
    if (!src_loc || !dst_loc || old_n == 0u || new_n == 0u) return;
    uint32_t pe_idx = UINT32_MAX;
    if (lane == 0u) {
        for (uint32_t i = 0u; i < old_n; i++) {
            if ((src_loc[i] & DBG_LOC_PROLOGUE_END) != 0u) { pe_idx = i; break; }
        }
    }
    pe_idx = __shfl_sync(0xFFFFFFFFu, pe_idx, 0);
    if (src_loc != dst_loc) {
        for (uint32_t k = lane; k < new_n; k += 32u) {
            uint32_t oi = (k < old_n && (pe_idx == UINT32_MAX || k <= pe_idx))
                          ? k
                          : (uint32_t)(((uint64_t)k * (uint64_t)old_n) / (uint64_t)new_n);
            if (oi >= old_n) oi = old_n - 1u;
            uint32_t lv = src_loc[oi] & ~DBG_LOC_PROLOGUE_END;
            if (pe_idx != UINT32_MAX && k == pe_idx) lv |= DBG_LOC_PROLOGUE_END;
            dst_loc[k] = lv;
        }
        __syncwarp();
        return;
    }
    if (tmp_loc) {
        for (uint32_t k = lane; k < new_n; k += 32u) {
            uint32_t oi = (k < old_n && (pe_idx == UINT32_MAX || k <= pe_idx))
                          ? k
                          : (uint32_t)(((uint64_t)k * (uint64_t)old_n) / (uint64_t)new_n);
            if (oi >= old_n) oi = old_n - 1u;
            uint32_t lv = src_loc[oi] & ~DBG_LOC_PROLOGUE_END;
            if (pe_idx != UINT32_MAX && k == pe_idx) lv |= DBG_LOC_PROLOGUE_END;
            tmp_loc[k] = lv;
        }
        __syncwarp();
        for (uint32_t k = lane; k < new_n; k += 32u) dst_loc[k] = tmp_loc[k];
        __syncwarp();
    }
}

} // namespace arch_d
