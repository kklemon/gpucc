#pragma once
#ifndef GPUCC_METAL_SHADER
#include <cstdint>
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
enum : uint32_t { PP_LITERAL = 0xffffffffu, PP_HOLE = 0xfffffffeu };

#ifndef GPUCC_METAL_SHADER
struct PpPlan {
    std::string bytes;
    std::vector<PpPiece> pieces;
    std::vector<PpDefinition> defs;
    size_t bound = 0;
    uint32_t header_bytes = 0;
    size_t candidates = 0;
    size_t expansions = 0, reused = 0, reused_bytes = 0;
    std::string render() const;
};

class HeaderCache {
public:
    struct Impl;
    HeaderCache();
    ~HeaderCache();
    void begin(const std::vector<std::string>& options, const std::string& root = {},
               const std::string& profile = {}, bool check = false);
    void plan(const std::string& path, PpPlan& out, std::string& diagnostics,
              const std::vector<std::string>& options = {});
    void finish();
    size_t headers() const;
    size_t hits() const;
private:
    std::unique_ptr<Impl> impl;
};
} // namespace gpucc
#endif
