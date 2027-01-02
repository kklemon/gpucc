#pragma once
// CUB (CUDA) or hipCUB (HIP, backed by rocPRIM) under the single namespace `cub`.
#include "gpu_backend.cuh"

#if GPUCC_HIP
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#else
#include <cub/cub.cuh>
#endif
