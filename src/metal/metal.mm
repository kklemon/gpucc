#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include "compiler.hpp"
#include "arm64.hpp"
#include "arm64_macho.hpp"
#include "preprocess.hpp"

namespace gpucc {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using std::runtime_error;

struct ReplayBuffer { Buffer buffer; };
// A request may fail during host preprocessing, before it submits the
// front end on this queue. Drain even then, before the next request.
struct MetalPrefetch {
    id<MTLCommandBuffer> command;
    ~MetalPrefetch() { [command waitUntilCompleted]; }
};
static_assert(sizeof(PpSkip) == 24);
struct MetalBackend::Impl {
    Batch& batch;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Pipeline reset, reduce, carry, snap, count, prefix, add, compact, indexBlocks, mergeBlocks, encodeX86, lowerX86;
    Buffer src, kind, off, len, flags, val, ranges, ol, starts, dfa, links, spans, error;
    Pipeline ppResolve, ppEmit, checkPrefix, reservePrefix, restorePrefix;
    Buffer ppPieces, ppBases, ppBytes, ppDefs, ppSkips, ppPool;
    std::vector<Buffer> views;
    std::vector<uint32_t> replayUnits;
    std::vector<uint32_t> ends;
    Pipeline prefixPair, addPair;
    id<MTLLibrary> library;
    Pipeline armWriter;
    Buffer machJobs, machTiles, machInput, machOutput;
    Pipeline armScopes, armGrammar, armBind;
    Buffer armReach, armHeads, armSyntax, armRelations;
    Pipeline armLower, armLeaf, armFlow[2]{}, armDeclarations, armPack, armCopy, armTree, armTypeNames;
    Buffer armArena, armOffsets, armCounts, armGaps, armJobs, armOutput, armFlowJobs, armFlowOutput, armBlocks, armTrees, armTypeTiles, armNames;
    Buffer armSignatures, armRefs, armSites, armWords, armRecords, armFields;
    Buffer instructions, code, relocs, raw, rawRecords, local;
    struct Scan {
        std::vector<Buffer> levels;
        std::vector<uint32_t> sizes;
        Buffer input() const { return levels[0]; }
        Buffer total() const { return levels[sizes.size()-1]; }
    } tokens, positions, groups, scopes;

    std::chrono::steady_clock::time_point last_front{};
    size_t allocations = 0;
    void reserve(Buffer __strong& b, size_t bytes) {
        if (b.length >= bytes) return;
        // Bound extra capacity for large batches and avoid reallocating on
        // every small edit to a file.
        size_t page = bytes < (1 << 20) ? 16384 : 1 << 20;
        size_t rounded = (bytes + page - 1) & ~(page - 1);
        b = [device newBufferWithLength:rounded options:MTLResourceStorageModeShared];
        if (!b) throw runtime_error("Metal buffer allocation failed");
        ++allocations;
    }

    explicit Impl(Batch& b) : batch(b) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) throw runtime_error("no Metal device");
        queue = [device newCommandQueue];
        unsigned long size = 0;
        auto bytes = getsectiondata(&_mh_execute_header, "__TEXT", "__gpucc", &size);
        if (!bytes || !size) throw runtime_error("missing embedded Metal library");
        auto data = dispatch_data_create(bytes, size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithData:data error:&err];
        if (!lib) throw runtime_error(err.localizedDescription.UTF8String);
        library = lib;
        ppResolve = pipeline(@"pp_resolve");
        ppEmit = pipeline(@"pp_emit");
        checkPrefix = pipeline(@"check_prefix");
        reservePrefix = pipeline(@"reserve_prefix");
        restorePrefix = pipeline(@"restore_prefix");
        snap = pipeline(@"snap");
        reduce = pipeline(@"reduce_tiles");
        carry = pipeline(@"carry_dfa");
        count = pipeline(@"count_tokens");
        prefix = pipeline(@"prefix");
        add = pipeline(@"add_prefix");
        prefixPair = pipeline(@"prefix_pair");
        addPair = pipeline(@"add_prefix_pair");
        compact = pipeline(@"compact");
        reset = pipeline(@"reset_index");
        indexBlocks = pipeline(@"index_blocks");
        mergeBlocks = pipeline(@"merge_blocks");
        encodeX86 = pipeline(@"encode_x86");
        lowerX86 = pipeline(@"lower_x86");
    }

    Pipeline pipeline(NSString* name) {
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) throw runtime_error("missing Metal kernel");
        NSError* error = nil;
        auto ps = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!ps) throw runtime_error(error.localizedDescription.UTF8String);
        if (ps.threadExecutionWidth != 32 || ps.maxTotalThreadsPerThreadgroup < 256)
            throw runtime_error("expected Apple GPU with 32-lane SIMD and 256-thread groups");
        return ps;
    }

    void token_storage(size_t tokens, bool index) {
        auto& t = batch.ts;
        // Round to whole MiB of token kinds, matching reserve(). This
        // keeps all arrays at the same high-water mark across requests.
        constexpr size_t quantum = 1u << 20;
        size_t n = std::min<size_t>(t.src_cap, (tokens + quantum - 1) & ~(quantum - 1));
        t.cap_tokens = n;
        if (index) {
            reserve(links, n*4);
            reserve(spans, ((n+63)/64) * 5 * sizeof(uint32_t));
            reserve(error, 4);
            t.d_match = static_cast<uint32_t*>(links.contents);
        }
        reserve(kind, n); reserve(off, n*4); reserve(len, n*4);
        reserve(flags, n*2); reserve(val, n*8);
        t.d_kind = static_cast<uint8_t*>(kind.contents);
        t.d_off = static_cast<uint32_t*>(off.contents);
        t.d_len = static_cast<uint32_t*>(len.contents);
        t.d_flags = static_cast<uint16_t*>(flags.contents);
        t.d_val = static_cast<uint64_t*>(val.contents);
    }

    size_t prepare(bool index) {
        allocations = 0;
        auto& t = batch.ts;
        size_t n = t.src_cap;
        reserve(src, n);
        t.d_src = static_cast<char*>(src.contents);
        // Estimate one token per four bytes. Small batches use the
        // full bound. Dense input can grow the buffers after the scan.
        token_storage(std::max((n+3)/4, size_t(kind.length)), index);
        uint32_t chunks = (t.src_size + 31) / 32;
        reserve(starts, chunks*4);
        reserve(dfa, chunks*4);
        reserve(ranges, chunks*8);
        reserve(ol, size_t(chunks)*TILE_TOKENS*4);
        prepare_scan(tokens, chunks);
        return allocations;
    }

    void prepare_scan(Scan& work, uint32_t chunks, size_t stride = 4) {
        auto& sizes = work.sizes;
        auto& levels = work.levels;
        sizes.clear();
        for (;;) {
            if (levels.size() == sizes.size()) levels.push_back(nil);
            reserve(levels[sizes.size()], chunks * stride);
            sizes.push_back(chunks);
            if (sizes.size() > 1 && chunks == 1) break;
            chunks = (chunks + 255) / 256;
        }
    }

    static void dispatch(id<MTLComputeCommandEncoder> enc, Pipeline p, uint32_t n,
                         std::initializer_list<Buffer> buffers) {
        [enc setComputePipelineState:p];
        unsigned index = 0;
        for (Buffer b : buffers) {
            if (b) [enc setBuffer:b offset:0 atIndex:index];
            ++index;
        }
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void scan(id<MTLComputeCommandEncoder> enc, Scan& work, bool pair = false) {
        auto& sizes = work.sizes;
        auto& levels = work.levels;
        for (size_t i = 0; i+1 < sizes.size(); ++i) {
            [enc setBytes:&sizes[i] length:4 atIndex:2];
            dispatch(enc, pair ? prefixPair : prefix, sizes[i+1]*256, {levels[i], levels[i+1]});
        }
        for (size_t i = sizes.size()-2; i > 0; --i)
            dispatch(enc, pair ? addPair : add, sizes[i-1], {levels[i-1], levels[i]});
    }

    // Run only independent host work here. Even on a host exception
    // drain the queue before a daemon request can reuse these buffers.
    static void submit(id<MTLCommandBuffer> cmd, MetalStats& stats,
                       const std::function<void()>& work = {}) {
        [cmd commit];
        ++stats.submissions;
        try {
            if (work) work();
        } catch (...) {
            [cmd waitUntilCompleted];
            throw;
        }
        auto start = std::chrono::steady_clock::now();
        [cmd waitUntilCompleted];
        stats.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        if (!cmd || cmd.status != MTLCommandBufferStatusCompleted)
            throw runtime_error(cmd.error ? cmd.error.localizedDescription.UTF8String : "Metal dispatch failed");
    }

    void encode_pp(id<MTLComputeCommandEncoder> enc) {
        uint32_t n = positions.sizes[0];
        dispatch(enc, ppResolve, n, {ppPieces, ppBases, ppBytes, ppDefs, positions.input()});
        scan(enc, positions);
        dispatch(enc, ppEmit, n*PP_LANES, {ppPieces, ppBases, ppBytes, positions.input(), src, ppPool ?: ppBytes});
    }

    // The exclusive scan locates the terminator (or .i hole) after each
    // unit. Read it once, after the command using the expansion completes.
    uint32_t finish_pp(size_t bound, std::vector<size_t>* sizes) {
        auto offsets = static_cast<const uint32_t*>(positions.input().contents);
        auto pieces = static_cast<const PpPiece*>(ppPieces.contents);
        uint32_t total = *static_cast<const uint32_t*>(positions.total().contents);
        if (total > bound) throw runtime_error("invalid Metal preprocessing length");
        uint32_t start = 0;
        for (size_t i = 0; i < ends.size(); ++i) {
            uint32_t end = offsets[ends[i]], hole = pieces[ends[i]].len;
            if (end < start || end >= total || !hole || hole > total - end)
                throw runtime_error("invalid Metal preprocessing offsets");
            if (sizes) {
                (*sizes)[i] = end - start + hole - 1;
            } else {
                auto& td = batch.units[i];
                td.pp_off = start;
                td.pp_len = end - start;
            }
            start = end + hole;
        }
        if (start != total) throw runtime_error("invalid Metal preprocessing total");
        return total;
    }

    double preprocess(const std::vector<PpInput>& plans, std::vector<size_t>& sizes,
                      unsigned copies, bool allow_fusion, MetalStats& stats, const StagePlans& stage) {
        @autoreleasepool {
            allocations = 0;
            size_t count = plans.size(), bytes = 0, defs = 0, bound = 0;
            for (size_t i = 0; i < plans.size(); ++i) {
                auto& p = plans[i].plan();
                if (p.pool && ppPool.contents != p.pool.get()) {
                    auto pages = p.pool;
                    ppPool = [device newBufferWithBytesNoCopy:pages.get()
                        length:PP_POOL_SIZE options:MTLResourceStorageModeShared
                        deallocator:^(void*, NSUInteger){ (void)pages; }];
                    if (!ppPool) throw runtime_error("cannot map shared header text");
                    ++allocations;
                }
                count += p.pieces.size();
                bytes += p.bytes.size();
                defs += p.defs.size();
                bound += (p.pieces.empty() ? sizes[i] : p.bound) + 1;
                if (count >= (1u<<30) || bytes > UINT32_MAX || defs > UINT32_MAX ||
                    bound >= (1u<<30)/copies)
                    throw runtime_error("split native preprocessor batch below 1 GiB");
            }
            // Each bucket tracks the largest possible replacement so even
            // a Bloom false positive fits. Reuse the lexer input allocation.
            reserve(src, bound*copies + 16);
            reserve(ppPieces, count*sizeof(PpPiece));
            reserve(ppBases, plans.size()*sizeof(PpBase));
            // Literal-only and empty sources still need valid buffer bindings.
            reserve(ppBytes, std::max<size_t>(1, bytes));
            reserve(ppDefs, std::max<size_t>(1, defs)*sizeof(PpDefinition));
            prepare_scan(positions, count);
            auto pieces = static_cast<PpPiece*>(ppPieces.contents);
            auto bases = static_cast<PpBase*>(ppBases.contents);
            auto text = static_cast<char*>(ppBytes.contents);
            auto macros = static_cast<PpDefinition*>(ppDefs.contents);
            // Assign disjoint output ranges before copying the plans.
            // A large kernel batch can contain hundreds of MiB of text.
            uint32_t n = 0, b = 0, m = 0;
            ends.resize(plans.size());
            for (uint32_t i = 0; i < plans.size(); ++i) {
                auto& p = plans[i].plan();
                bases[i] = {b, m};
                b += p.bytes.size();
                m += p.defs.size();
                n += p.pieces.size();
                ends[i] = n;
                uint32_t hole = p.pieces.empty() ? sizes[i]+1 : 1;
                pieces[n++] = {0, hole, PP_HOLE, 0, i};
            }
            std::vector<size_t> lengths(plans.size());
            auto copy_plan = [&](size_t i) {
                const auto& p = plans[i].plan();
                if (p.pieces.empty()) return;
                memcpy(text+bases[i].bytes, p.bytes.data(), p.bytes.size());
                if (!p.defs.empty()) memcpy(macros+bases[i].defs, p.defs.data(), p.defs.size()*sizeof(PpDefinition));
                size_t offset = ends[i] - p.pieces.size(), min_bytes = 0;
                for (auto piece : p.pieces) {
                    // A replaced identifier includes two spaces.
                    min_bytes += piece.head >= PP_SHARED ? piece.len : std::min(piece.len, 2u);
                    piece.unit = i;
                    pieces[offset++] = piece;
                }
                lengths[i] = min_bytes;
            };
            if (plans.size() > 1 && bytes >= (1u<<20)) stage(copy_plan);
            else for (size_t i = 0; i < plans.size(); ++i) copy_plan(i);
            size_t minimum = plans.size(); // one terminator per unit
            for (auto length : lengths) minimum += length;
            stats.allocations += allocations;
            // A large redefined macro can inflate its bucket's bound.
            // Limit speculative lexer storage to 2x the minimum or at
            // most 1 MiB of additional source, whichever allows more.
            if (allow_fusion && bound <= std::max(minimum * 2, minimum + (1u << 20))) {
                stats.pp_fused = true;
                views.clear();
                replayUnits.clear();
                for (uint32_t i = 0; i < plans.size(); ++i) {
                    auto* snapshot = plans[i].replay;
                    if (!snapshot || ![device supportsFamily:MTLGPUFamilyMetal3]) continue;
                    if (!snapshot->buffer) {
                        auto view = std::make_shared<ReplayBuffer>();
                        auto pages = snapshot->storage;
                        view->buffer = [device newBufferWithBytesNoCopy:pages.get()
                            length:snapshot->capacity options:MTLResourceStorageModeShared
                            deallocator:^(void*, NSUInteger){ (void)pages; }];
                        if (!view->buffer) continue;
                        snapshot->buffer = std::move(view);
                        ++allocations;
                    }
                    Buffer buffer = snapshot->buffer->buffer;
                    if (views.empty()) {
                        reserve(ppSkips, plans.size()*sizeof(PpSkip));
                        stats.replay.resize(plans.size());
                    }
                    auto p = static_cast<PpSkip*>(ppSkips.contents);
                    p[views.size()] = {buffer.gpuAddress, i ? ends[i-1]+1 : 0,
                                       uint32_t(snapshot->bytes.size()), snapshot->count, 0};
                    views.push_back(buffer);
                    replayUnits.push_back(i);
                }
                stats.allocations = allocations;
                // Dispatch for a conservative capacity. The lexer reads
                // the exact byte count from the final scan level.
                for (size_t i = 0; i < plans.size(); ++i) sizes[i] = plans[i].plan().bound;
                return 0;
            }
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            encode_pp(enc);
            [enc endEncoding];
            submit(cmd, stats);
            finish_pp(bound, &sizes);
            return (cmd.GPUEndTime - cmd.GPUStartTime)*1000;
        }
    }

    // Assign disjoint slices in the retained Metal input buffer. A batch
    // can reuse its layout even after a different batch used this storage.
    void map_ir(std::vector<UnitIR>& units) {
        auto* input = static_cast<IrOp*>(instructions.contents);
        size_t available = instructions.length / sizeof(IrOp);
        size_t base = 0;
        for (auto& u : units) {
            u.mapped = nullptr;
            if (u.capacity && base + u.capacity <= available) {
                u.mapped = input + base;
                u.base = base;
            }
            base += u.capacity;
        }
    }

    LowerStats lower(std::vector<UnitIR>& units, MetalStats& stats, const std::function<void()>& work) {
        @autoreleasepool {
            auto begin = std::chrono::steady_clock::now();
            size_t n = 0;
            bool packed = true;
            for (auto& u : units) {
                if (u.count && (!u.mapped || u.base != n)) packed = false;
                n += u.count;
            }
            if (!n) { work(); return {}; }
            if (n >= (1ull<<28)) throw runtime_error("too many IR instructions in batch");
            size_t before = allocations;
            // An edit may shift all subsequent units. Rescue any live
            // slices before reallocating or writing overlapping regions.
            if (!packed) {
                for (auto& u : units) u.detach();
                reserve(instructions, n*sizeof(IrOp));
            }
            reserve(code, n*16);
            reserve(raw, n*16);
            reserve(rawRecords, n*sizeof(RelocRec));
            reserve(relocs, n*sizeof(RelocRec));
            uint32_t blocks = (n+32)/32;
            reserve(local, blocks*32*sizeof(LocalOffset));
            prepare_scan(groups, blocks, sizeof(GroupOffset));
            stats.allocations += allocations - before;
            auto* input = static_cast<IrOp*>(instructions.contents);
            auto* offsets = static_cast<const LocalOffset*>(local.contents);
            auto* totals = static_cast<const GroupOffset*>(groups.input().contents);
            auto* output = static_cast<const uint8_t*>(code.contents);
            auto* relocations = static_cast<const RelocRec*>(relocs.contents);
            size_t base = 0;
            for (auto& u : units) {
                u.mapped = input + base;
                u.capacity = u.count;
                if (!packed && u.count) memcpy(u.mapped, u.spill.data(), u.count*sizeof(IrOp));
                u.code = output;
                u.relocations = relocations;
                u.base = base;
                u.local = offsets;
                u.groups = totals;
                base += u.count;
            }
            double stage = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-begin).count();
            *static_cast<uint32_t*>(error.contents) = UINT32_MAX;
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            uint32_t count = n;
            [enc setBytes:&count length:4 atIndex:6];
            dispatch(enc, encodeX86, blocks*32, {instructions, raw, rawRecords, local, groups.input(), error});
            scan(enc, groups, true);
            [enc setBytes:&count length:4 atIndex:7];
            dispatch(enc, lowerX86, n, {instructions, local, groups.input(), code,
                                       relocs, raw, rawRecords, nil, error});
            [enc endEncoding];
            submit(cmd, stats, work);
            if (*static_cast<uint32_t*>(error.contents) != UINT32_MAX)
                throw runtime_error("invalid IR or instruction overflow in Metal lowering");
            return {(cmd.GPUEndTime - cmd.GPUStartTime)*1000, stage, n, packed ? 0 : n};
        }
    }

    void grammar(id<MTLComputeCommandEncoder> enc, MetalStats& stats) {
        if (!armScopes) armScopes = pipeline(@"arm_scope_tiles");
        if (!armGrammar) armGrammar = pipeline(@"arm_grammar");
        if (!armBind) armBind = pipeline(@"arm_bind_names");
        size_t before = allocations;
        size_t capacity = batch.ts.cap_tokens;
        uint32_t tiles = uint32_t((capacity+31)/32);
        prepare_scan(scopes,tiles,8);
        reserve(armReach,tiles*4ull);
        reserve(armHeads,tiles*16ull);
        reserve(armSyntax,capacity*sizeof(ArmSyntax));
        reserve(armRelations,tiles*16ull);
        dispatch(enc,armScopes,tiles*32,{kind,links,tokens.total(),scopes.input(),armReach,armHeads});
        scan(enc,scopes,true);
        dispatch(enc,armGrammar,tiles*32,{kind,links,tokens.total(),scopes.input(),armReach,armHeads,val,armSyntax});
        dispatch(enc,armBind,tiles*32,{kind,tokens.total(),val,armHeads,armSyntax,src,off,len,armRelations});
        stats.syntax = static_cast<const ArmSyntax*>(armSyntax.contents);
        stats.allocations += allocations-before;
    }

    double run(MetalStats& stats, const std::function<void()>& work) {
        @autoreleasepool {
            auto& t = batch.ts;
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            const bool fuse = stats.pp_fused;
            if (fuse) encode_pp(enc);
            Buffer length = fuse ? positions.total() : nil;
            if (!fuse) [enc setBytes:&t.src_size length:4 atIndex:2];
            dispatch(enc, reduce, tokens.sizes[0], {src, dfa, length});
            for (uint32_t stride = 32; stride <= tokens.sizes[0]; stride *= 32) {
                [enc setBytes:&stride length:4 atIndex:1];
                dispatch(enc, carry, tokens.sizes[0]/stride, {dfa});
            }
            dispatch(enc, snap, tokens.sizes[0], {src, starts, length, dfa});
            if (fuse && !views.empty()) {
                for (Buffer view : views) [enc useResource:view usage:MTLResourceUsageRead];
                dispatch(enc, checkPrefix, views.size()*REPLAY_WIDTH, {ppSkips, positions.input(), src});
                dispatch(enc, reservePrefix, views.size()*REPLAY_WIDTH, {ppSkips, positions.input(), starts, ol});
            }
            if (!fuse) [enc setBytes:&t.src_size length:4 atIndex:3];
            uint32_t unicode = batch.unicode_literals;
            [enc setBytes:&unicode length:4 atIndex:6];
            dispatch(enc, count, tokens.sizes[0], {src, ranges, tokens.input(), length, ol, starts});
            scan(enc, tokens);
            if (t.d_match && !stats.prefetch)
                *static_cast<uint32_t*>(error.contents) = UINT32_MAX;
            if (stats.arm_declarations && !armDeclarations)
                armDeclarations = pipeline(@"arm_declarations");
            auto encode_output = [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBytes:&t.cap_tokens length:4 atIndex:12];
                [enc setBytes:&unicode length:4 atIndex:11];
                dispatch(enc, compact, tokens.sizes[0]*COMPACT_LANES,
                         {src, ranges, tokens.input(), length, kind, off, len, flags, ol, val, tokens.total()});
                if (t.d_match) {
                    uint32_t blocks = (t.cap_tokens + 63)/64;
                    auto total = tokens.total();
                    dispatch(enc, indexBlocks, blocks, {kind, links, spans, total, error});
                    for (uint32_t stride = 1; stride < blocks; stride *= 8) {
                        [enc setBytes:&stride length:4 atIndex:5];
                        dispatch(enc, mergeBlocks, (blocks+8*stride-1)/(8*stride), {kind, links, spans, total, error});
                    }
                }
                if (fuse && !views.empty())
                    dispatch(enc, restorePrefix, views.size()*REPLAY_WIDTH, {ppSkips, positions.input(),
                             tokens.input(), kind, off, len, flags, val, links});
                if (stats.arm_declarations) {
                    // One word per token pair fits in the retired token
                    // tiles. The shader checks capacity before reusing ol.
                    static_assert(TILE_TOKENS >= 16);
                    reserve(armGaps, ((size_t(t.cap_tokens)+31)/32)*sizeof(uint32_t));
                    dispatch(enc, armDeclarations, t.cap_tokens, {src,kind,off,len,links,tokens.total(),ol,armGaps});
                    stats.arm_shapes = static_cast<const uint32_t*>(ol.contents);
                    if (stats.grammar) grammar(enc,stats);
                }
            };
            encode_output(enc);
            [enc endEncoding];
            submit(cmd, stats, work);
            double elapsed = (cmd.GPUEndTime - cmd.GPUStartTime)*1000;
            if (stats.prefetch) {
                auto init = stats.prefetch->command;
                // The front end ran on the same queue. Drain the earlier
                // command before inspecting its completion status.
                [init waitUntilCompleted];
                stats.prefetch->command = nil;
                stats.prefetch.reset();
                if (init.status != MTLCommandBufferStatusCompleted)
                    throw runtime_error("Metal buffer prefetch failed");
                elapsed += (init.GPUEndTime - init.GPUStartTime)*1000;
            }
            t.total_tokens = *static_cast<uint32_t*>(tokens.total().contents);
            if (t.total_tokens > t.src_size) throw runtime_error("invalid token count");
            if (t.total_tokens > t.cap_tokens) {
                // The scan is exact. All output kernels check capacity
                // before writing, so reuse the ranges and packed scratch.
                // Do not rerun preprocessing or the overlapping host job.
                size_t before = allocations;
                token_storage(t.total_tokens + 16, t.d_match != nullptr);
                stats.allocations += allocations - before;
                auto retry = [queue commandBuffer];
                auto output = [retry computeCommandEncoder];
                if (!fuse) [output setBytes:&t.src_size length:4 atIndex:3];
                if (fuse)
                    for (Buffer view : views) [output useResource:view usage:MTLResourceUsageRead];
                encode_output(output);
                [output endEncoding];
                submit(retry, stats);
                elapsed += (retry.GPUEndTime - retry.GPUStartTime)*1000;
            }
            last_front = std::chrono::steady_clock::now();
            views.clear();
            if (fuse && !stats.replay.empty()) {
                auto p = static_cast<PpSkip*>(ppSkips.contents);
                for (size_t i = 0; i < replayUnits.size(); ++i)
                    if (!p[i].mismatch) stats.replay[replayUnits[i]] = p[i].tokens;
            }
            if (fuse) {
                t.src_size = finish_pp(t.src_size, nullptr);
                memset(t.d_src + t.src_size, 0, 16);
            }

            if (t.d_match) {
                auto* root = static_cast<const uint32_t*>(spans.contents);
                auto bad = *static_cast<const uint32_t*>(error.contents);
                bad = std::min(bad, std::min(root[0], root[2]));
                if (bad != UINT32_MAX)
                    throw runtime_error("unbalanced delimiter at byte " + std::to_string(t.d_off[bad]));
            }
            if (stats.syntax) {
                auto* counts = static_cast<const uint32_t*>(armRelations.contents);
                for (size_t i = 0; i < (size_t(t.total_tokens)+31)/32; ++i) {
                    stats.declarations += counts[4*i];
                    stats.statements += counts[4*i+1];
                    stats.expressions += counts[4*i+2];
                    stats.resolved += counts[4*i+3];
                }
            }
            uint32_t start = 0;
            for (auto& td : batch.units) {
                uint32_t end = std::upper_bound(t.d_off + start, t.d_off + t.total_tokens,
                                                td.pp_off + td.pp_len) - t.d_off;
                if (end == start || t.d_kind[end-1] != TK_EOF || t.d_off[end-1] != td.pp_off + td.pp_len)
                    throw runtime_error("missing TU terminator");
                td.tok_start = start;
                td.tok_count = end - start;
                start = end;
            }
            return elapsed;
        }
    }
};

MetalBackend::MetalBackend(Batch& b) { @autoreleasepool { impl = new Impl(b); } }
MetalBackend::~MetalBackend() { delete impl; }
void MetalBackend::map_arm(ArmBatch& batch, const ArmPlan& plan, size_t wide, MetalStats& stats) {
    @autoreleasepool {
        auto& p = *impl;
        size_t before = p.allocations;
        // Keep a valid binding even when the current job has no call
        // signatures, global references or record declarations.
        auto map = [&](Buffer __strong& buffer, auto& input, size_t count) {
            p.reserve(buffer, (count+1)*sizeof(*input.ptr));
            input.ptr = static_cast<decltype(input.ptr)>(buffer.contents);
        };
        map(p.armJobs, batch.leaves, batch.leaf_count);
        map(p.armFlowJobs, batch.flow, wide);
        map(p.armSignatures, batch.signatures, plan.targets);
        map(p.armRefs, batch.refs, plan.bindings);
        map(p.armRecords, batch.records, plan.records);
        map(p.armFields, batch.fields, plan.fields);
        stats.allocations += p.allocations-before;
    }
}

double MetalBackend::arm_compile(ArmBatch& batch, MetalStats& stats, const std::function<void()>& work) {
    @autoreleasepool {
        auto& p = *impl;
        if (!p.armLower) p.armLower = p.pipeline(@"arm_lower");
        if (batch.leaf_count && !p.armLeaf) p.armLeaf = p.pipeline(@"arm_leaf");
        bool split = !batch.blocks.empty();
        if (batch.gpu_flow && !p.armFlow[split]) p.armFlow[split] = p.pipeline(split ? @"arm_block_flow" : @"arm_flow");
        size_t before = p.allocations;
        if (!batch.type_tiles.empty()) {
            if (!p.armTypeNames) p.armTypeNames = p.pipeline(@"arm_type_names");
            p.reserve(p.armTypeTiles,batch.type_tiles.size()*sizeof(ArmTypeTile));
            memcpy(p.armTypeTiles.contents,batch.type_tiles.data(),batch.type_tiles.size()*sizeof(ArmTypeTile));
            p.reserve(p.armNames,size_t(p.batch.ts.total_tokens)*sizeof(uint32_t));
        }
        if (!batch.trees.empty()) {
            if (!p.armTree) p.armTree = p.pipeline(@"arm_tree");
            p.reserve(p.armTrees,batch.trees.size()*sizeof(uint32_t));
            memcpy(p.armTrees.contents,batch.trees.data(),batch.trees.size()*sizeof(uint32_t));
        }
        if (batch.pack_statements && !p.armPack) {
            p.armPack = p.pipeline(@"arm_pack_statements");
            p.armCopy = p.pipeline(@"arm_copy_statements");
        }
        auto cmd = [p.queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (batch.leaf_count) {
            p.reserve(p.armOutput, batch.leaf_count*sizeof(ArmCode));
            p.dispatch(enc, p.armLeaf, batch.leaf_count, {p.src, p.kind, p.off, p.len, p.armJobs, p.armOutput});
            batch.compact = static_cast<const ArmCode*>(p.armOutput.contents);
        }
        if (batch.gpu_flow) {
            p.reserve(p.armFlowOutput, batch.gpu_flow*sizeof(ArmFlowCode));
            p.reserve(p.armSites, (batch.site_count+batch.block_sites)*sizeof(ArmCall));
            p.reserve(p.armWords, (batch.word_count+batch.block_words)*sizeof(uint32_t));
            if (!batch.type_tiles.empty())
                p.dispatch(enc,p.armTypeNames,batch.type_tiles.size()*256,
                           {p.src,p.kind,p.off,p.len,p.armFlowJobs,p.armRefs,p.armTypeTiles,p.armNames});
            [enc setBuffer:(batch.type_tiles.empty() ? p.armGaps : p.armNames) offset:0 atIndex:16];
            [enc setBuffer:p.armGaps offset:0 atIndex:14];
            [enc setBuffer:p.val offset:0 atIndex:15];
            // The fragment pass and owner pass use different lane indices.
            // Reserve the maximum slice needed by each lane in either pass.
            uint32_t slots = std::min<size_t>(ARM_WAVE,batch.blocks.size()+batch.gpu_flow);
            p.reserve(p.armOffsets,slots*sizeof(uint32_t));
            auto* sizes = static_cast<uint32_t*>(p.armOffsets.contents);
            std::fill_n(sizes,slots,0u);
            auto include = [&](size_t index, size_t owner) {
                auto& slot = sizes[index%ARM_WAVE];
                slot = std::max(slot,ArmScratch(batch.flow[owner].scratch).words());
            };
            for (size_t i = 0; i < batch.blocks.size(); ++i) include(i,batch.blocks[i].owner);
            uint32_t shortest = UINT32_MAX, longest = 0;
            for (size_t i = 0; i < batch.gpu_flow; ++i) {
                const auto& job = batch.flow[i];
                include(i+(job.blocks ? 0 : batch.blocks.size()),i);
                auto length = job.range.end-job.range.first;
                shortest = std::min(shortest,length);
                longest = std::max(longest,length);
            }
            uint32_t next = 0;
            for (size_t i = 0; i < slots; ++i) {
                auto size = sizes[i];
                sizes[i] = next;
                next += size;
            }
            batch.scratch_bytes = next*sizeof(uint32_t);
            p.reserve(p.armArena,batch.scratch_bytes);
            [enc setBuffer:p.armArena offset:0 atIndex:18];
            [enc setBuffer:p.armOffsets offset:0 atIndex:19];
            uint32_t indexed = batch.syntax != nullptr;
            [enc setBuffer:(indexed ? p.armSyntax : p.val) offset:0 atIndex:21];
            [enc setBytes:&indexed length:4 atIndex:22];
            // Mixing long, unrelated functions serializes divergent
            // grammar paths. Keep dense groups for trees and uniform
            // definitions. Short jobs also benefit from packing, while
            // large mixed batches can fill the device with one lane.
            auto dispatchFlow = [&](uint32_t count) {
                uint32_t width = 32;
                if (batch.trees.size() != batch.gpu_flow && (split || shortest != longest)) {
                    if (count <= 2048) width = 1;
                    else if (count <= 4096) width = 2;
                    else if (count <= 8192) width = 4;
                    else if (longest <= 96) width = count <= 16384 ? 8 : 16;
                    else width = count <= 24576 ? 4 : 1;
                }
                [enc setBytes:&width length:sizeof(width) atIndex:17];
                for (uint32_t base = 0; base < count; base += ARM_WAVE) {
                    uint32_t last = std::min<uint32_t>(count-base,ARM_WAVE)-1;
                    [enc setBytes:&base length:4 atIndex:20];
                    p.dispatch(enc,p.armFlow[split],(last/width)*32+last%width+1,
                               {p.src,p.kind,p.off,p.len,p.armFlowJobs,p.armFlowOutput,
                                p.armSignatures,p.armRefs,p.armSites,p.armWords,
                                p.armRecords,p.armFields,split ? p.armBlocks : nil});
                }
            };
            if (!split) dispatchFlow(batch.gpu_flow);
            else {
                p.reserve(p.armBlocks, batch.blocks.size()*sizeof(ArmBlock));
                memcpy(p.armBlocks.contents,batch.blocks.data(),batch.blocks.size()*sizeof(ArmBlock));
                // The first pass also handles functions with no split.
                // Only owners run in the second pass. Closed groups can
                // defer their final word copies to parallel lanes.
                for (uint32_t phase : {uint32_t(batch.blocks.size()),0u}) {
                    [enc setBytes:&phase length:4 atIndex:13];
                    dispatchFlow(phase+batch.gpu_flow);
                    if (phase && !batch.trees.empty())
                        p.dispatch(enc,p.armTree,batch.trees.size()*256,
                                   {p.src,p.kind,p.off,p.len,p.armFlowJobs,p.armBlocks,
                                    p.armRefs,p.armWords,p.armTrees,p.links,p.armNames});
                    if (batch.pack_statements) {
                        if (phase) p.dispatch(enc,p.armPack,batch.blocks.size(),{p.armBlocks,p.armFlowJobs});
                        else p.dispatch(enc,p.armCopy,batch.blocks.size(),{p.armBlocks,p.armFlowJobs,p.armWords});
                    }
                }
            }
            batch.extended = static_cast<const ArmFlowCode*>(p.armFlowOutput.contents);
            batch.sites = static_cast<const ArmCall*>(p.armSites.contents);
            batch.words = static_cast<const uint32_t*>(p.armWords.contents);
        }
        uint32_t simple = batch.leaf_count;
        size_t groups = batch.gpu_flow+simple;
        p.reserve(p.armCounts,groups*2*sizeof(uint32_t));
        [enc setBytes:&simple length:4 atIndex:5];
        // A bound but unused argument must still have a valid buffer.
        p.dispatch(enc,p.armLower,groups*32,{simple ? p.armOutput : p.val,
                   batch.gpu_flow ? p.armFlowJobs : p.val,batch.gpu_flow ? p.armFlowOutput : p.val,
                   batch.gpu_flow ? p.armWords : p.val,p.armCounts});
        [enc endEncoding];
        stats.allocations += p.allocations-before;
        p.submit(cmd, stats, work);
        auto* counts = static_cast<const uint32_t*>(p.armCounts.contents);
        for (size_t i = 0; i < groups; ++i) {
            batch.ir_ops += counts[2*i];
            batch.ir_literals += counts[2*i+1];
        }
        if (batch.syntax) for (size_t i = 0; i < batch.gpu_flow; ++i) {
            batch.confirmed += batch.extended[i].confirmed;
            batch.indexed += batch.extended[i].indexed;
        }
        if (!batch.type_tiles.empty()) {
            auto* tiles = static_cast<const ArmTypeTile*>(p.armTypeTiles.contents);
            for (size_t i = 0; i < batch.type_tiles.size(); ++i) batch.type_candidates += tiles[i].count;
        }
        if (!batch.blocks.empty()) {
            auto* data = static_cast<const ArmBlock*>(p.armBlocks.contents);
            for (size_t i = 0; i < batch.blocks.size(); ++i) if (data[i].consumed) {
                ++batch.parallel_blocks;
                if (data[i].mode == ARM_TREE) {
                    ++batch.tree_blocks;
                    batch.tree_operators += data[i].leaves-1;
                }
                batch.list_blocks += data[i].mode == ARM_LIST;
                batch.expression_blocks += data[i].mode == ARM_EXPRESSION;
                batch.scattered_blocks += data[i & ~size_t(31)].destination != 0;
                batch.parallel_tokens += data[i].end-data[i].first;
            }
        }
        return (cmd.GPUEndTime - cmd.GPUStartTime)*1000;
    }
}

double MetalBackend::arm_write(std::vector<MachPacket>& packets, Bytes* objects,
                               bool check, MetalStats& stats) {
    @autoreleasepool {
        auto& p = *impl;
        if (!p.armWriter) p.armWriter = p.pipeline(@"arm_macho");
        size_t before = p.allocations;
        size_t input = 0, output = 0, groups = 0;
        auto checked = MachImage::checked;
        for (auto& packet : packets) {
            auto& j = packet.job;
            j.base = checked(input);
            j.output = checked(output);
            j.nsects = checked(packet.sections.size());
            j.nsyms = checked(packet.symbols.size());
            j.nfixups = checked(packet.fixups.size());
            j.ncopies = checked(packet.copies.size());
            auto add = [&](const auto& rows) {
                uint32_t offset = checked(input-j.base);
                input += rows.size()*sizeof(rows[0]);
                return offset;
            };
            j.sections = add(packet.sections);
            j.symbols = add(packet.symbols);
            j.fixups = add(packet.fixups);
            j.copies = add(packet.copies);
            j.pool = add(packet.pool);
            input = (input+3) & ~size_t(3);
            output += j.length;
            size_t work = std::max({packet.symbols.size(),packet.fixups.size(),packet.copies.size()*32});
            j.lanes = uint32_t(std::clamp<size_t>((work+255)/256,1,128))*256;
            groups += j.lanes/256;
        }
        p.reserve(p.machJobs,packets.size()*sizeof(MachJob));
        p.reserve(p.machTiles,groups*sizeof(MachTile));
        p.reserve(p.machInput,checked(input));
        p.reserve(p.machOutput,checked(output));
        auto jobs = static_cast<MachJob*>(p.machJobs.contents);
        auto tiles = static_cast<MachTile*>(p.machTiles.contents);
        for (size_t i = 0; i < packets.size(); ++i) {
            auto& packet = packets[i];
            auto& j = packet.job;
            jobs[i] = j;
            for (uint32_t first = 0; first < j.lanes; first += 256)
                *tiles++ = {uint32_t(i),first};
            auto base = static_cast<uint8_t*>(p.machInput.contents)+j.base;
            auto stage = [&](uint32_t offset, const auto& rows) {
                if (!rows.empty()) memcpy(base+offset,rows.data(),rows.size()*sizeof(rows[0]));
            };
            stage(j.sections,packet.sections);
            stage(j.symbols,packet.symbols);
            stage(j.fixups,packet.fixups);
            stage(j.copies,packet.copies);
            stage(j.pool,packet.pool);
        }
        auto cmd = [p.queue commandBuffer];
        auto clear = [cmd blitCommandEncoder];
        [clear fillBuffer:p.machOutput range:NSMakeRange(0,output) value:0];
        [clear endEncoding];
        auto enc = [cmd computeCommandEncoder];
        p.dispatch(enc,p.armWriter,checked(groups*256),{p.machJobs,p.machTiles,p.machInput,
                   p.armOutput ?: p.src,p.armWords ?: p.src,p.machOutput});
        [enc endEncoding];
        stats.allocations += p.allocations-before;
        p.submit(cmd,stats);
        for (size_t i = 0; i < packets.size(); ++i) {
            auto& j = packets[i].job;
            auto data = static_cast<const uint8_t*>(p.machOutput.contents)+j.output;
            auto& object = objects[i];
            if (check) {
                if (object.size() != j.length) throw runtime_error("ARM64 Mach-O size mismatch");
                auto pos = std::mismatch(object.begin(),object.end(),data).first;
                if (pos != object.end())
                    throw runtime_error("ARM64 Mach-O mismatch in unit "+std::to_string(i)+
                                        " at byte "+std::to_string(pos-object.begin()));
            }
            object.assign(data,data+j.length);
        }
        return (cmd.GPUEndTime-cmd.GPUStartTime)*1000;
    }
}

void MetalBackend::prefetch(MetalStats& stats, bool arm64) {
    // After an idle interval the first dispatch using large buffers can
    // stall before GPU execution. Request them during index initialization.
    // Only prepare a real build, with no submissions between requests.
    if (!impl->error || impl->src.length < (32u<<20) ||
        std::chrono::steady_clock::now()-impl->last_front < std::chrono::milliseconds(500)) return;
    @autoreleasepool {
        auto cmd = [impl->queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        for (Buffer b : {impl->kind, impl->off, impl->len, impl->flags, impl->val, impl->links,
                         impl->dfa, impl->starts, impl->ol, impl->spans, impl->ranges, impl->src}) {
            if (b) [enc useResource:b usage:MTLResourceUsageRead];
        }
        if (arm64) {
            for (Buffer b : {impl->armJobs,impl->armOutput,impl->armFlowJobs,impl->armFlowOutput,
                             impl->armGaps,impl->armSignatures,impl->armRefs,impl->armSites,
                             impl->armWords,impl->armRecords,impl->armFields})
                if (b) [enc useResource:b usage:MTLResourceUsageRead];
        }
        // Bring retained statement pipelines back with the buffers.
        // A zero lane count exits before any device access. This shares
        // the index prefetch command and its completion.
        if (arm64 && impl->armWords && impl->armFlowOutput) {
            uint32_t zero = 0;
            [enc setBytes:&zero length:sizeof(zero) atIndex:13];
            [enc setBytes:&zero length:sizeof(zero) atIndex:17];
            [enc setBytes:&zero length:sizeof(zero) atIndex:20];
            [enc setBytes:&zero length:4 atIndex:22];
            for (unsigned index : {14,15,16,18,19,21}) [enc setBuffer:impl->val offset:0 atIndex:index];
            for (unsigned split = 0; split < 2; ++split) {
                if (!impl->armFlow[split] || (split && !impl->armBlocks)) continue;
                Impl::dispatch(enc,impl->armFlow[split],1,{impl->src,impl->kind,impl->off,impl->len,
                               impl->armFlowJobs,impl->armFlowOutput,impl->armSignatures,impl->armRefs,
                               impl->armSites,impl->armWords,impl->armRecords,impl->armFields,impl->armBlocks});
            }
        }
        Impl::dispatch(enc, impl->reset, 1, {impl->error});
        [enc endEncoding];
        stats.prefetch = std::make_shared<MetalPrefetch>();
        [cmd commit];
        stats.prefetch->command = cmd;
        ++stats.submissions;
    }
}
size_t MetalBackend::prepare(bool index) { return impl->prepare(index); }
double MetalBackend::preprocess(const std::vector<PpInput>& plans, std::vector<size_t>& sizes,
                                unsigned copies, bool allow_fusion, MetalStats& stats, const StagePlans& stage) {
    return impl->preprocess(plans, sizes, copies, allow_fusion, stats, stage);
}
void MetalBackend::map_ir(std::vector<UnitIR>& units) { impl->map_ir(units); }
LowerStats MetalBackend::lower(std::vector<UnitIR>& units, MetalStats& stats, const std::function<void()>& work) {
    return impl->lower(units, stats, work);
}
double MetalBackend::run(MetalStats& stats, const std::function<void()>& work) {
    return impl->run(stats, work);
}
} // namespace gpucc
