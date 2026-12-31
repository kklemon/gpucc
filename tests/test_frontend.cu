#include "../src/common.cuh"
#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include "../src/gpu_lexer.cuh"
#include "../src/gpu_struct_index.cuh"
#include <chrono>

int main(int argc, char** argv) {
    std::vector<std::string> files;
    std::vector<std::string> incs;
    std::vector<std::string> defs;
    bool dump_pp = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("-I", 0) == 0) incs.push_back(a.substr(2));
        else if (a.rfind("-D", 0) == 0) defs.push_back(a.substr(2));
        else if (a == "--dump-pp") dump_pp = true;
        else files.push_back(a);
    }

    cudaFree(0); // warm up CUDA driver context
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 49152)); // recursive macro expansion, as in main.cu
    auto t0 = std::chrono::high_resolution_clock::now();
    HostVfsBuilder vfs_b;
    GpuVfs vfs{};
    const char* inc_dir = getenv("GPUCC_INCLUDE_DIR");
    auto tu_fids = vfs_b.build_and_upload(files, incs, inc_dir ? inc_dir : "include", defs, vfs);
    auto t1 = std::chrono::high_resolution_clock::now();
    double vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    uint32_t num_tus = (uint32_t)tu_fids.size();
    std::vector<TuDesc> h_tus(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) {
        memset(&h_tus[i], 0, sizeof(TuDesc));
        h_tus[i].tu_id = i;
        h_tus[i].vfs_file_id = tu_fids[i];
    }
    TuDesc* d_tus = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * num_tus));
    CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * num_tus, cudaMemcpyHostToDevice));

    TokenStreamSoA ts{};
    double pp_ms = 0, dfa_ms = 0, tok_ms = 0, idx_ms = 0;

    run_gpu_preprocessor(vfs, d_tus, num_tus, ts, pp_ms);
    run_gpu_data_parallel_lexer(ts, d_tus, num_tus, dfa_ms, tok_ms);
    run_gpu_structural_indexer(ts, d_tus, num_tus, idx_ms);

    CUDA_CHECK(cudaMemcpy(h_tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));

    // Verify brace matching invariant on host!
    std::vector<uint8_t> h_kind(ts.total_tokens);
    std::vector<uint32_t> h_match(ts.total_tokens);
    std::vector<int32_t> h_depth(ts.total_tokens);
    CUDA_CHECK(cudaMemcpy(h_kind.data(), ts.d_kind, ts.total_tokens, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_match.data(), ts.d_match, ts.total_tokens * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_depth.data(), ts.d_depth, ts.total_tokens * sizeof(int32_t), cudaMemcpyDeviceToHost));

    uint32_t top_braces = 0, unmatched = 0;
    for (uint32_t i = 0; i < ts.total_tokens; i++) {
        if (h_kind[i] == TK_LBRACE) {
            if (h_match[i] == UINT32_MAX || h_kind[h_match[i]] != TK_RBRACE || h_match[h_match[i]] != i) {
                unmatched++;
            }
            if (h_depth[i] == 0) top_braces++;
        }
    }

    printf("TUs=%u VFS_files=%u VFS_MB=%.2f PP_MB=%.2f Tokens=%u TopBraces=%u Unmatched=%u\n",
           num_tus, vfs.num_files, vfs.data_size / 1048576.0, ts.src_size / 1048576.0,
           ts.total_tokens, top_braces, unmatched);
    printf("Times: VFS+H2D=%.2fms | GPU_PP=%.2fms | GPU_DFA=%.2fms (%.1f GB/s) | GPU_Tok=%.2fms | GPU_Idx=%.2fms | Total_GPU=%.2fms\n",
           vfs_ms, pp_ms, dfa_ms, (ts.src_size / 1e9) / (dfa_ms / 1e3 + 1e-9),
           tok_ms, idx_ms, pp_ms + dfa_ms + tok_ms + idx_ms);

    if (dump_pp) {
        std::vector<char> h_src(ts.src_size + 1, 0);
        CUDA_CHECK(cudaMemcpy(h_src.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < ts.src_size; i++) if (h_src[i]) putchar(h_src[i]);
    }

    HostVfsBuilder::free_gpu(vfs);
    cudaFree(d_tus);
    return unmatched ? 1 : 0;
}
