#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <type_traits>
#define GPUCC_HOST_BACKEND
#ifndef __device__
#define __device__
#define __host__
#define __forceinline__ inline
#endif
#include "../common.cuh"
#include "../gpu_ir.cuh"

namespace gpucc {
using Bytes = std::vector<uint8_t>;

struct FunctionRange {
    uint32_t first, count;
};
static_assert(sizeof(IrOp) == 16 && sizeof(RelocRec) == 16);

struct ObjectData;
struct UnitIR {
    std::vector<IrOp> ops;
    std::vector<FunctionRange> functions;
    std::shared_ptr<ObjectData> data;
    const uint32_t* offsets = nullptr;
    const uint32_t* records = nullptr;
    const uint8_t* code = nullptr;
    const RelocRec* relocations = nullptr;
    Bytes assemble(const char* source);
};

// Backends fill the same SoA. A host worker may leave gaps between TUs.
struct Batch {
    TokenStreamSoA ts{};
    std::vector<TuDesc> units;
    std::vector<char> source;
    std::vector<uint8_t> kind;
    std::vector<uint32_t> off, len, match;
    std::vector<uint64_t> value;
    std::vector<uint16_t> flags;

    void layout(const std::vector<size_t>& sizes, unsigned copies);
    void host_storage();
    void lex_cpu(size_t index);
    void finish_metal(size_t index);
    void index_tokens(size_t index);
    void verify(size_t index) const;
};

struct CompileStats {
    uint32_t functions = 0, assembled = 0;
    bool external = false;
};
Bytes compile(const TokenStreamSoA& ts, TuDesc td, uint32_t flags, UnitIR* ir, CompileStats& stats);

#ifdef __APPLE__
struct PpPlan;
class MetalBackend {
    struct Impl;
    Impl* impl;
public:
    explicit MetalBackend(Batch& batch);
    ~MetalBackend();
    MetalBackend(const MetalBackend&) = delete;
    MetalBackend& operator=(const MetalBackend&) = delete;
    size_t prepare(bool index);
    double preprocess(const std::vector<PpPlan>& plans, std::vector<size_t>& sizes, unsigned copies, size_t& allocations);
    double lower(std::vector<UnitIR>& units, size_t& allocations);
    double run();
};
#endif
} // namespace gpucc
