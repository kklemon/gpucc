#pragma once
#ifndef GPUCC_METAL_SHADER
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace gpucc {
#endif

// Indices are local to a translation unit. Each candidate sees the bucket
// head at its use site, so later definitions cannot shadow earlier uses.
struct PpPiece {
    uint32_t off, len, head, epoch, unit;
};
struct PpDefinition {
    uint32_t name, len, body, size, until, next;
};
struct PpBase {
    uint32_t bytes, defs;
};
enum : uint32_t { REPLAY_WIDTH = 16384 };
enum : uint32_t { TILE_TOKENS = 16, COMPACT_LANES = 4 };
enum : uint8_t { PENDING_LITERAL = 255 };
struct SavedToken {
    uint64_t value;
    uint32_t off, len, match;
    uint16_t flags;
    uint8_t kind, pad;
};
struct PpSkip {
#ifdef GPUCC_METAL_SHADER
    device const SavedToken* data;
#else
    uint64_t data;
#endif
    uint32_t piece, length, tokens;
#ifdef GPUCC_METAL_SHADER
    atomic_uint mismatch;
#else
    uint32_t mismatch;
#endif
};
// The batch limit of fewer than 2^30 pieces leaves two bits for the lane.
enum : uint32_t { PP_LANES = 4 };
enum : uint32_t { PP_LITERAL = 0xffffffffu, PP_HOLE = 0xfffffffeu, PP_SHARED = 0xfffffffdu };

#ifndef GPUCC_METAL_SHADER
constexpr size_t PP_POOL_SIZE = 64u << 20;
struct TokenPrefix;
struct PpPlan {
    // PP_SHARED spans address the request's immutable expansion text.
    std::shared_ptr<char> pool;
    std::string bytes;
    std::vector<PpPiece> pieces;
    std::vector<PpDefinition> defs;
    size_t bound = 0;
    uint32_t header_bytes = 0;
    size_t candidates = 0;
    size_t expansions = 0, reused = 0, reused_bytes = 0, retained = 0;
    std::string render() const;
};

// A cached plan lives through finish(). The lexer hint belongs only to
// this submission and can point into a different cache on every rebuild.
struct PpInput {
    PpPlan local;
    const PpPlan* cached = nullptr;
    const TokenPrefix* replay = nullptr;
    const PpPlan& plan() const { return cached ? *cached : local; }
};

struct NativeTarget {
    std::string macros;
    std::vector<std::string> system_dirs, framework_dirs;
};

class HeaderCache {
public:
    struct Impl;
    HeaderCache();
    ~HeaderCache();
    using Parallel = std::function<void(size_t, std::function<void(size_t)>)>;
    void begin(const std::vector<std::string>& options, const std::string& root,
               const std::string& profile, bool check, size_t plan_budget, const NativeTarget* target);
    bool pending() const;
    bool validate(const Parallel& parallel);
    bool warm() const;
    void lookup(const std::string& path, PpInput& input, const std::vector<std::string>& options);
    void plan(const std::string& path, PpInput& input, std::string& diagnostics,
              const std::vector<std::string>& options = {});
    void finish(bool success);
    size_t headers() const;
    size_t hits() const;
    size_t plan_hits() const;
    size_t plan_bytes() const;
private:
    std::unique_ptr<Impl> impl;
};
} // namespace gpucc
#endif
