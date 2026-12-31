#pragma once
// GPU runtime selection. The sources are written in the CUDA dialect; this header is the only
// place that knows which runtime they are built against:
//
//   CUDA  nvcc, or clang++ -x cuda          NVIDIA (sm_XX)
//   HIP   hipcc, or clang++ -x hip          AMD ROCm (gfxNNNN)
#if defined(__HIP__) || defined(__HIPCC__)
#define GPUCC_HIP 1
#else
#define GPUCC_HIP 0
#endif

#if !GPUCC_HIP

#include <cuda_runtime.h>

#else // GPUCC_HIP

// HIP's own *_sync warp builtins address the whole hardware wavefront (64-bit masks, 64 lanes on
// GCN/CDNA). gpucc's kernels are written for 32-lane warps, so the logical-warp versions below
// replace them.
#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>

// ---- Runtime API ------------------------------------------------------------------------------
#define cudaError_t                 hipError_t
#define cudaSuccess                 hipSuccess
#define cudaGetErrorString          hipGetErrorString
#define cudaDeviceProp              hipDeviceProp_t
#define cudaGetDevice               hipGetDevice
#define cudaGetDeviceProperties     hipGetDeviceProperties
#define cudaDeviceSynchronize       hipDeviceSynchronize
#define cudaDeviceSetLimit          hipDeviceSetLimit
#define cudaLimitStackSize          hipLimitStackSize
#define cudaMemGetInfo              hipMemGetInfo
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor

#define cudaMalloc                  hipMalloc
#define cudaFree                    hipFree
#define cudaMallocHost              hipHostMalloc
#define cudaFreeHost                hipHostFree
#define cudaHostRegister            hipHostRegister
#define cudaHostUnregister          hipHostUnregister
#define cudaHostRegisterDefault     hipHostRegisterDefault
#define cudaMemset                  hipMemset
#define cudaMemsetAsync             hipMemsetAsync
#define cudaMemcpy                  hipMemcpy
#define cudaMemcpyAsync             hipMemcpyAsync
#define cudaMemcpyHostToDevice      hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost      hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice    hipMemcpyDeviceToDevice

#define cudaStream_t                hipStream_t
#define cudaStreamCreateWithFlags   hipStreamCreateWithFlags
#define cudaStreamNonBlocking       hipStreamNonBlocking
#define cudaStreamSynchronize       hipStreamSynchronize
#define cudaStreamWaitEvent         hipStreamWaitEvent

#define cudaEvent_t                 hipEvent_t
#define cudaEventCreate             hipEventCreate
#define cudaEventCreateWithFlags    hipEventCreateWithFlags
#define cudaEventDisableTiming      hipEventDisableTiming
#define cudaEventRecord             hipEventRecord
#define cudaEventSynchronize        hipEventSynchronize
#define cudaEventElapsedTime        hipEventElapsedTime
#define cudaEventDestroy            hipEventDestroy

// The second __launch_bounds__ argument is blocks per SM on NVIDIA. HIP forwards it as waves per
// execution unit, a register budget the allocator then spills to meet. Different unit: drop it.
#undef __launch_bounds__
#define __launch_bounds__(max_threads, ...) __attribute__((amdgpu_flat_work_group_size(1, max_threads)))

// The L1 / shared-memory carveout is an NVIDIA cache-partitioning hint; LDS is not carved out of a cache.
enum { cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1 };
template <typename KernelT>
inline void cudaFuncSetAttribute(KernelT, int, int) {}

// ---- 32-lane logical warps --------------------------------------------------------------------
// A logical warp is threads [32k, 32k+32) of a block, exactly as on NVIDIA. On a 32-lane wavefront
// it is the wavefront; on a 64-lane wavefront two logical warps share one wavefront and
// `__lane_id() & 32` selects the half. Lanes of the other half never contribute: ballots are
// shifted and truncated to the own half, shuffles are confined to it by `width == 32`.
// Masks are accepted for source compatibility; like CUDA, only lanes executing the call take part.
__device__ __forceinline__ unsigned int gpucc_warp_ballot(int pred) {
    return (unsigned int)(__builtin_amdgcn_ballot_w64(pred != 0) >> (__lane_id() & 32u));
}

template <typename MaskT>
__device__ __forceinline__ unsigned int __ballot_sync(MaskT mask, int pred) {
    return gpucc_warp_ballot(pred) & (unsigned int)mask;
}

template <typename MaskT>
__device__ __forceinline__ int __any_sync(MaskT mask, int pred) {
    return __ballot_sync(mask, pred) != 0u;
}

template <typename MaskT>
__device__ __forceinline__ int __all_sync(MaskT mask, int pred) {
    return __ballot_sync(mask, !pred) == 0u;
}

template <typename MaskT, typename T>
__device__ __forceinline__ T __shfl_sync(MaskT, T var, int src_lane, int width = 32) {
    return (T)__shfl(var, src_lane, width);
}

template <typename MaskT, typename T>
__device__ __forceinline__ T __shfl_up_sync(MaskT, T var, unsigned int delta, int width = 32) {
    return (T)__shfl_up(var, delta, width);
}

template <typename MaskT, typename T>
__device__ __forceinline__ T __shfl_down_sync(MaskT, T var, unsigned int delta, int width = 32) {
    return (T)__shfl_down(var, delta, width);
}

template <typename MaskT, typename T>
__device__ __forceinline__ T __shfl_xor_sync(MaskT, T var, int lane_mask, int width = 32) {
    return (T)__shfl_xor(var, lane_mask, width);
}

template <typename MaskT, typename T>
__device__ inline unsigned int __match_any_sync(MaskT mask, T value) {
    unsigned int same = 0u;
    for (int lane = 0; lane < 32; lane++) {
        same |= (unsigned int)(__shfl(value, lane, 32) == value) << lane;
    }
    return same & __ballot_sync(mask, 1); // drop lanes that are not executing
}

// Lanes of a wavefront run in lockstep, so there is nothing to wait for at run time. The compiler
// still has to treat the call as a point all lanes reach together: the wave barrier is a convergent
// no-op that keeps it from duplicating or threading the block, which would let other lanes read
// shared memory before lane 0 has written it.
__device__ __forceinline__ void __syncwarp() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
}

template <typename MaskT>
__device__ __forceinline__ void __syncwarp(MaskT) { __syncwarp(); }

// Spin-wait backoff hint; S_SLEEP counts in units of 64 clocks, not nanoseconds.
__device__ __forceinline__ void __nanosleep(unsigned int) { __builtin_amdgcn_s_sleep(8); }

// CUDA's per-byte compare: 0xff in every byte where a and b are equal, 0x00 elsewhere.
__device__ __forceinline__ unsigned int __vcmpeq4(unsigned int a, unsigned int b) {
    const unsigned int x = a ^ b, lo7 = 0x7f7f7f7fu;
    const unsigned int zero_hi = ~(((x & lo7) + lo7) | x | lo7); // 0x80 in each zero byte of x
    return (zero_hi >> 7) * 0xffu;
}

#endif // GPUCC_HIP
