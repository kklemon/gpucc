#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <filesystem>
#include <functional>
#include <unistd.h>
#include <stdexcept>
#include "ir.hpp"

namespace k64 {
std::function<double(Op*,Packet*,size_t)> prepare_metal(const std::filesystem::path& library) {
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("no Metal device");
        auto queue=[device newCommandQueue];
        if (!queue) throw std::runtime_error("no Metal queue");
        NSError* error=nil;
        auto url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:library.c_str()]];
        auto lib=[device newLibraryWithURL:url error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String ?: "no Metal library");
        auto fn=[lib newFunctionWithName:@"kernel_a64"];
        auto pipeline=[device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) throw std::runtime_error(error.localizedDescription.UTF8String ?: "no Metal pipeline");
        return [device,queue,pipeline](Op* ops, Packet* packets, size_t count) {
            @autoreleasepool {
                size_t page=getpagesize();
                auto wrap=[&](void* ptr,size_t bytes) {
                    return [device newBufferWithBytesNoCopy:ptr length:(bytes+page-1)&~(page-1)
                            options:MTLResourceStorageModeShared deallocator:nil];
                };
                auto input=wrap(ops,count*sizeof(Op));
                auto output=wrap(packets,count*sizeof(Packet));
                if (!input || !output) throw std::runtime_error("kernel batch too large");
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:input offset:0 atIndex:0];
                [enc setBuffer:output offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status!=MTLCommandBufferStatusCompleted)
                    throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "kernel lowering failed");
                return (cmd.GPUEndTime-cmd.GPUStartTime)*1000;
            }
        };
    }
}
} // namespace k64
