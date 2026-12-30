#pragma once

#include <cstdint>
#include <string>
#include <vector>
#define GPUCC_HOST_BACKEND
#ifndef __device__
#define __device__
#define __host__
#define __forceinline__ inline
#endif
#include "../common.cuh"

namespace gpucc {
using Bytes = std::vector<uint8_t>;

// Backends fill the same SoA. A host worker may leave gaps between TUs.
struct Batch {
    TokenStreamSoA ts{};
    std::vector<TuDesc> units;
    std::vector<char> source;
    std::vector<uint8_t> kind;
    std::vector<uint32_t> off, len, match;
    std::vector<uint64_t> value;
    std::vector<uint16_t> flags;

    void init(const std::vector<std::string>& sources);
    void host_storage();
    void lex_cpu(size_t index);
    void finish_metal(size_t index);
    void index_tokens(size_t index);
    void verify(size_t index) const;
};

Bytes compile(const TokenStreamSoA& ts, TuDesc td, uint32_t flags);

#ifdef __APPLE__
class MetalLexer {
    struct Impl;
    Impl* impl;
public:
    explicit MetalLexer(Batch& batch);
    ~MetalLexer();
    MetalLexer(const MetalLexer&) = delete;
    MetalLexer& operator=(const MetalLexer&) = delete;
    double run();
};
#endif
} // namespace gpucc
