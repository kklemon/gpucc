#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>
#include <algorithm>
#include <stdexcept>
#include "compiler.hpp"

namespace gpucc {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using std::runtime_error;

struct MetalLexer::Impl {
    Batch& batch;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Pipeline reduce, carry, snap, count, prefix, add, compact;
    Buffer src, kind, off, len, flags, val, ranges, ol, kf, starts, dfa;
    std::vector<Buffer> levels;
    std::vector<uint32_t> sizes;

    Buffer buffer(size_t bytes) {
        Buffer b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw runtime_error("Metal buffer allocation failed");
        return b;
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
        auto pipeline = [&](NSString* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) throw runtime_error("missing Metal kernel");
            NSError* error = nil;
            auto ps = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!ps) throw runtime_error(error.localizedDescription.UTF8String);
            if (ps.threadExecutionWidth != 32 || ps.maxTotalThreadsPerThreadgroup < 256)
                throw runtime_error("expected Apple GPU with 32-lane SIMD and 256-thread groups");
            return ps;
        };
        snap = pipeline(@"snap");
        reduce = pipeline(@"reduce_tiles");
        carry = pipeline(@"carry_dfa");
        count = pipeline(@"count_tokens");
        prefix = pipeline(@"prefix");
        add = pipeline(@"add_prefix");
        compact = pipeline(@"compact");

        auto& t = b.ts;
        src = buffer(t.src_cap);
        memcpy(src.contents, t.d_src, t.src_cap);
        t.d_src = static_cast<char*>(src.contents);
        size_t n = t.cap_tokens;
        kind = buffer(n); off = buffer(n*4); len = buffer(n*4);
        flags = buffer(n*2); val = buffer(n*8);
        t.d_kind = static_cast<uint8_t*>(kind.contents);
        t.d_off = static_cast<uint32_t*>(off.contents);
        t.d_len = static_cast<uint32_t*>(len.contents);
        t.d_flags = static_cast<uint16_t*>(flags.contents);
        t.d_val = static_cast<uint64_t*>(val.contents);
        uint32_t chunks = (t.src_size + 31) / 32;
        starts = buffer(chunks*4);
        dfa = buffer(chunks*4);
        ranges = buffer(chunks * 8);
        ol = buffer(n*4); kf = buffer(n*2);
        for (;;) {
            levels.push_back(buffer(chunks * 4));
            sizes.push_back(chunks);
            if (sizes.size() > 1 && chunks == 1) break;
            chunks = (chunks + 255) / 256;
        }
    }

    double run() {
        @autoreleasepool {
            auto& t = batch.ts;
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            auto dispatch = [&](Pipeline p, uint32_t n, std::initializer_list<Buffer> buffers) {
                [enc setComputePipelineState:p];
                unsigned index = 0;
                for (Buffer b : buffers) {
                    if (b) [enc setBuffer:b offset:0 atIndex:index];
                    ++index;
                }
                [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            [enc setBytes:&t.src_size length:4 atIndex:2];
            dispatch(reduce, sizes[0], {src, dfa});
            for (uint32_t stride = 32; stride <= sizes[0]; stride *= 32) {
                [enc setBytes:&stride length:4 atIndex:1];
                dispatch(carry, sizes[0]/stride, {dfa});
            }
            dispatch(snap, sizes[0], {src, starts, nil, dfa});
            [enc setBytes:&t.src_size length:4 atIndex:3];
            dispatch(count, sizes[0], {src, ranges, levels[0], nil, ol, kf, starts});
            for (size_t i = 0; i+1 < levels.size(); ++i) {
                [enc setBytes:&sizes[i] length:4 atIndex:2];
                dispatch(prefix, sizes[i+1]*256, {levels[i], levels[i+1]});
            }
            for (size_t i = levels.size()-2; i > 0; --i)
                dispatch(add, sizes[i-1], {levels[i-1], levels[i]});
            dispatch(compact, sizes[0]*32, {src, ranges, levels[0], nil, kind, off, len, flags,
                                             ol, kf, val, levels.back()});
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (!cmd || cmd.status != MTLCommandBufferStatusCompleted)
                throw runtime_error(cmd.error ? cmd.error.localizedDescription.UTF8String : "Metal dispatch failed");

            t.total_tokens = *static_cast<uint32_t*>(levels.back().contents);
            if (t.total_tokens > t.src_size) throw runtime_error("invalid token count");
            uint32_t start = 0;
            for (auto& td : batch.units) {
                uint32_t end = std::upper_bound(t.d_off + start, t.d_off + t.total_tokens,
                                                td.pp_off + td.pp_len) - t.d_off;
                td.tok_start = start;
                td.tok_count = end - start;
                start = end;
            }
            return (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
        }
    }
};

MetalLexer::MetalLexer(Batch& b) : impl(new Impl(b)) {}
MetalLexer::~MetalLexer() { delete impl; }
double MetalLexer::run() { return impl->run(); }
} // namespace gpucc
