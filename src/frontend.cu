#include "compiler_api.hpp"
#include "gpu_preprocess.cuh"
#include "gpu_lexer.cuh"
#include "gpu_struct_index.cuh"
#include <string>
#include <unordered_map>

// The preprocessor copies an active `#error`, or an `#include` that it cannot resolve, to its output,
// at the start of a line; the lexer skips it.
static constexpr uint32_t ERR_SCAN_CHUNK = 64;
__global__ void k_find_error_directives(
    const char* __restrict__ src, uint32_t n, const TuDesc* __restrict__ d_tus, uint32_t* __restrict__ d_first, uint32_t num_tus)
{
    uint32_t base = (blockIdx.x * blockDim.x + threadIdx.x) * ERR_SCAN_CHUNK;
    for (uint32_t i = base; i < base + ERR_SCAN_CHUNK && i < n; i++) {
        if (src[i] != '#' || (i > 0 && src[i - 1] != '\n' && src[i - 1] != '\0')) continue;
        uint32_t j = i + 1;
        while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
        if (!(j + 5 <= n && dev_streq_cstr(src + j, 5, "error")) && !(j + 7 <= n && dev_streq_cstr(src + j, 7, "include"))) continue;
        uint32_t l = 0, r = num_tus;   // last TU with pp_off <= i
        while (r - l > 1u) { uint32_t m = (l + r) >> 1; if (d_tus[m].pp_off <= i) l = m; else r = m; }
        atomicMin(d_first + l, i);
        return;
    }
}

bool gpu_find_error_directives(const TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    if (ts.src_size == 0 || num_tus == 0) return false;
    std::vector<uint32_t> first(num_tus, UINT32_MAX);
    uint32_t* d_first = nullptr;
    CUDA_CHECK(cudaMalloc(&d_first, sizeof(uint32_t) * num_tus));
    CUDA_CHECK(cudaMemcpy(d_first, first.data(), sizeof(uint32_t) * num_tus, cudaMemcpyHostToDevice));
    uint32_t chunks = (ts.src_size + ERR_SCAN_CHUNK - 1u) / ERR_SCAN_CHUNK;
    k_find_error_directives<<<(chunks + 255u) / 256u, 256>>>(ts.d_src, ts.src_size, d_tus, d_first, num_tus);
    CUDA_CHECK(cudaMemcpy(first.data(), d_first, sizeof(uint32_t) * num_tus, cudaMemcpyDeviceToHost));
    cudaFree(d_first);
    bool any = false;
    for (uint32_t t = 0; t < num_tus; t++) {
        if (first[t] == UINT32_MAX) continue;
        any = true;
        TuDesc td;
        CUDA_CHECK(cudaMemcpy(&td, d_tus + t, sizeof(TuDesc), cudaMemcpyDeviceToHost));
        td.error_code = 1;
        td.error_line = first[t];
        CUDA_CHECK(cudaMemcpy(d_tus + t, &td, sizeof(TuDesc), cudaMemcpyHostToDevice));
    }
    return any;
}

// Replaces the names that stand for __COUNTER__ by 0, 1, ... in the order of the text, for each file. The text keeps its length:
// spaces follow after the identifier or string that contains the number.
static void number_counters(TokenStreamSoA& ts, uint32_t first) {
    std::vector<char> text(ts.src_size + 1u, 0);
    CUDA_CHECK(cudaMemcpy(text.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    std::unordered_map<std::string, uint32_t> number;
    bool changed = false;
    char* const end = text.data() + ts.src_size;
    for (char* p = text.data(); p < end;) {
        char* eof = (char*)memchr(p, 0, (size_t)(end - p));
        if (!eof) eof = end;
        number.clear();
        for (char* q; (q = (char*)memmem(p, (size_t)(eof - p), PP_COUNTER_NAME, PP_COUNTER_LEN - 9u)) != nullptr; p = q + 1) {
            uint32_t n = number.emplace(std::string(q, PP_COUNTER_LEN), first + (uint32_t)number.size()).first->second;
            char* rest = q + PP_COUNTER_LEN;  // of the identifier or string
            char* stop = rest;
            while (stop < eof && is_ident_cont_ch((unsigned char)*stop)) stop++;
            bool in_str = false;
            char* line = q;
            while (line > text.data() && line[-1] != '\n' && line[-1] != 0) line--;
            for (char* c = line; c < q; c++) { if (in_str && *c == '\\') c++; else if (*c == '"') in_str = !in_str; }
            if (in_str) {
                while (stop < eof && *stop != '"' && *stop != '\n') stop += (*stop == '\\' && stop + 1 < eof) ? 2 : 1;
                if (stop < eof && *stop == '"') stop++;
            }
            int len = snprintf(q, PP_COUNTER_LEN, "%u", n);
            memmove(q + len, rest, (size_t)(stop - rest));
            memset(q + len + (stop - rest), ' ', PP_COUNTER_LEN - (size_t)len);
            changed = true;
        }
        p = eof + 1;
    }
    if (changed) CUDA_CHECK(cudaMemcpy(ts.d_src, text.data(), ts.src_size, cudaMemcpyHostToDevice));
}

void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id, uint32_t compile_flags)
{
    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    if (tr) { fprintf(stderr, "[TRACE] PP start (tus=%u)\n", num_tus); fflush(stderr); }
    run_gpu_preprocessor(vfs, d_tus, num_tus, ts, prof.gpu_preprocess_ms, false, d_tu_pch_id);
    prof.total_pp_bytes = ts.src_size;
    if (vfs.has_counter) number_counters(ts, 0u);
    if (tr) { fprintf(stderr, "[TRACE] PP done (%.2fms, pp_bytes=%u)\n", prof.gpu_preprocess_ms, ts.src_size); fflush(stderr); }
    run_gpu_data_parallel_lexer(ts, d_tus, num_tus, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, !(compile_flags & CF_UNSIGNED_CHAR), (compile_flags & CF_C23) != 0);
    if (tr) { fprintf(stderr, "[TRACE] Lex done (dfa=%.2fms tok=%.2fms tokens=%u)\n", prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, ts.total_tokens); fflush(stderr); }
    run_gpu_structural_indexer(ts, d_tus, num_tus, prof.gpu_struct_idx_ms);
    prof.total_tokens = ts.total_tokens;
    if (tr) { fprintf(stderr, "[TRACE] Idx done (%.2fms)\n", prof.gpu_struct_idx_ms); fflush(stderr); }
}

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms, uint32_t compile_flags)
{
    double m_pp = 0, m_dfa = 0, m_tok = 0, m_idx = 0;
    run_gpu_preprocessor(vfs, d_pch_tus, num_pchs, pch_ts, m_pp, true, nullptr);
    if (vfs.has_counter) number_counters(pch_ts, 1000000u);  // not the numbers of the files that include it
    run_gpu_data_parallel_lexer(pch_ts, d_pch_tus, num_pchs, m_dfa, m_tok, !(compile_flags & CF_UNSIGNED_CHAR), (compile_flags & CF_C23) != 0);
    run_gpu_structural_indexer(pch_ts, d_pch_tus, num_pchs, m_idx);
    out_ms = m_pp + m_dfa + m_tok + m_idx;
}

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0) return;
    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptus, sizeof(TuDesc) * K));
    CUDA_CHECK(cudaMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, cudaMemcpyHostToDevice));
    run_gpu_pp_refresh_pch_states(vfs, d_ptus, K, out_ms);
    cudaFree(d_ptus);
}

void gpu_frontend_invalidate_pp_cache() {
    pp_invalidate_cache();
}

void gpu_frontend_release_cache() {
    pp_release_cache();
    lex_release_cache();
    idx_release_cache();
}
