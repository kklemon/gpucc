#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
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

struct TuEnv;
namespace gpucc {
using Bytes = std::vector<uint8_t>;
Bytes assemble_text(const std::string& source, const char* target);

bool write_darwin_archive(int fd, const std::vector<std::string>& names, const std::vector<Bytes>& objects);
std::vector<std::string_view> elf_definitions(const Bytes& object);

struct FunctionRange {
    uint32_t first, count;
};
static_assert(sizeof(IrOp) == 16 && sizeof(RelocRec) == 16);

// Each SIMD group contributes at most 32*16 code bytes and 32
// relocations. The exclusive scan of group totals uses full-width offsets.
struct LocalOffset { uint16_t code, relocs; };
struct GroupOffset { uint32_t code, relocs; };
static_assert(sizeof(LocalOffset) == 4 && sizeof(GroupOffset) == 8);

struct ObjectData;
struct UnitIR {
    // A worker can write the next batch into this unit's previous disjoint
    // slice. On a first build or a size change use the host vector.
    std::vector<IrOp> spill;
    IrOp* mapped = nullptr;
    uint32_t capacity = 0, count = 0, tokens = 0;
    void reset(uint32_t token_count);
    void append(const IrOp* ops, uint32_t n);
    void detach();
    std::vector<FunctionRange> functions;
    std::shared_ptr<ObjectData> data;
    uint32_t base = 0;
    const LocalOffset* local = nullptr;
    const GroupOffset* groups = nullptr;
    GroupOffset offset(uint32_t index) const {
        auto i = base + index;
        auto g = groups[i/32];
        return {g.code + local[i].code, g.relocs + local[i].relocs};
    }
    const uint8_t* code = nullptr;
    const RelocRec* relocations = nullptr;
    void prepare_elf();
    Bytes assemble(const char* source);
};

// Backends fill the same SoA. A host worker may leave gaps between TUs.
struct Batch {
    bool unicode_literals = false;
    TokenStreamSoA ts{};
    std::vector<TuDesc> units;
    std::vector<char> source;
    std::vector<uint8_t> kind;
    std::vector<uint32_t> off, len, match;
    std::vector<uint64_t> value;
    std::vector<uint16_t> flags;

    void layout(const std::vector<size_t>& sizes, unsigned copies);
    void host_storage();
    void lex_cpu(size_t index, uint32_t bytes = 0, uint32_t tokens = 0);
    void finish_metal(size_t index, uint32_t tokens = 0);
    void index_tokens(size_t index, uint32_t tokens = 0);
    void verify(size_t index) const;
};

// Token arrays use TU-local byte offsets and delimiter links.
struct SavedToken;
struct TokenPrefix {
    std::string bytes;
    std::shared_ptr<SavedToken> storage;
    size_t capacity = 0;
    uint32_t count = 0;
    // Only the coordinator updates this between batches.
    mutable bool replayed = false;
#ifdef __APPLE__
    // A no-copy view of the same pages, created on first Metal use.
    mutable std::shared_ptr<struct ReplayBuffer> buffer;
#endif
    void save(const TokenStreamSoA&, const TuDesc&, uint32_t count);
    void restore(const TokenStreamSoA&, const TuDesc&) const;
};
struct CompileStats {
    uint32_t functions = 0, assembled = 0;
    uint32_t shared_tokens = 0;
    std::weak_ptr<const TokenPrefix> prefix;
    bool external = false, state_hit = false;
};
struct Workspace;
class DeclCache {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    DeclCache();
    ~DeclCache();
    void begin(size_t token_budget, size_t state_budget);
    size_t bytes() const;
    size_t token_bytes() const;
    size_t state_bytes() const;
    bool restore(const std::string&, const TokenStreamSoA&, const TuDesc&, Workspace&,
                 TuEnv&, uint32_t&, std::vector<uint32_t>&);
    void save(const std::string&, const TuDesc&, const Workspace&, const TuEnv&,
              uint32_t, const std::vector<uint32_t>&);
    void parse(const TokenStreamSoA&, TuDesc&, Workspace&, TuEnv&, uint32_t, CompileStats&);
};
Bytes compile(const TokenStreamSoA& ts, TuDesc td, uint32_t flags, UnitIR* ir, CompileStats& stats,
              DeclCache* cache = nullptr, uint32_t header_bytes = 0, const std::string* state_key = nullptr);

struct ArmSyntax;
struct MetalStats {
    size_t allocations = 0, submissions = 0;
    double wait_ms = 0;
    bool pp_fused = false, arm_declarations = false;
    const uint32_t* arm_shapes = nullptr;
    bool grammar = false;
    const ArmSyntax* syntax = nullptr;
    size_t declarations = 0, statements = 0, expressions = 0, resolved = 0;
#ifdef __APPLE__
    std::shared_ptr<struct MetalPrefetch> prefetch;
#endif
    std::vector<uint32_t> replay;
};

#ifdef __APPLE__
struct PpInput;
struct ArmBatch;
struct ArmPlan;
struct MachPacket;
using StagePlans = std::function<void(std::function<void(size_t)>)>;
struct LowerStats {
    double gpu_ms, stage_ms;
    size_t ops, staged;
};
class MetalBackend {
    struct Impl;
    Impl* impl;
public:
    explicit MetalBackend(Batch& batch);
    ~MetalBackend();
    MetalBackend(const MetalBackend&) = delete;
    MetalBackend& operator=(const MetalBackend&) = delete;
    void prefetch(MetalStats& stats, bool arm64 = false);
    size_t prepare(bool index);
    double preprocess(const std::vector<PpInput>& plans, std::vector<size_t>& sizes, unsigned copies,
                      bool allow_fusion, MetalStats& stats, const StagePlans& stage);
    void map_ir(std::vector<UnitIR>& units);
    void map_arm(ArmBatch&, const ArmPlan&, size_t wide, MetalStats&);
    double arm_write(std::vector<MachPacket>& packets, Bytes* objects, bool check, MetalStats& stats);
    double arm_compile(ArmBatch& batch, MetalStats& stats, const std::function<void()>& work);
    LowerStats lower(std::vector<UnitIR>& units, MetalStats& stats, const std::function<void()>& work);
    double run(MetalStats& stats, const std::function<void()>& work);
};
#endif
} // namespace gpucc
