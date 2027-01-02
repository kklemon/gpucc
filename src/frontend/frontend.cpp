#include "core/compiler_api.hpp"
#include "core/dev_utils.cuh"
#include "frontend/lexer.hpp"
#include "frontend/preprocess/preprocess.hpp"
#include "frontend/struct_index.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static inline void obs_hash_bytes(const char* p, size_t n, uint64_t& h1, uint64_t& h2) {
    for (size_t i = 0; i < n; i++) {
        uint8_t c = (uint8_t)p[i];
        h1 ^= c; h1 *= 1099511628211ULL;
        h2 ^= (uint64_t)(c ^ 0x5Au); h2 *= 14695981039346656037ULL;
        h2 ^= (h2 >> 29);
    }
}

struct Hash128 {
    uint64_t a, b;
    bool operator==(const Hash128& o) const { return a == o.a && b == o.b; }
};
struct Hash128Hasher {
    size_t operator()(const Hash128& h) const {
        return (size_t)(h.a ^ (h.b * 0x9e3779b97f4a7c15ULL));
    }
};

void obs_dump_frontend_histogram(
    const GpuVfs& vfs,
    const TuDesc* d_tus, uint32_t num_tus,
    const TokenStreamSoA& ts,
    const int8_t* d_tu_pch_id)
{
    PpSourceMapSnapshot sm;
    std::vector<uint64_t> stage_off;
    if (!pp_fetch_source_map_snapshot(sm) || !pp_obs_get_last_stage_off(stage_off)) return;
    if (sm.total_chunks == 0 || ts.total_tokens == 0 || ts.src_size == 0) return;

    std::vector<TuDesc> h_tus(num_tus);
    CUDA_CHECK(cudaMemcpy(h_tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    std::vector<int8_t> h_pch(num_tus, -1);
    if (d_tu_pch_id) {
        CUDA_CHECK(cudaMemcpy(h_pch.data(), d_tu_pch_id, sizeof(int8_t) * num_tus, cudaMemcpyDeviceToHost));
    }
    std::vector<VfsFileEntry> h_files(vfs.num_files);
    if (vfs.num_files > 0) {
        CUDA_CHECK(cudaMemcpy(h_files.data(), vfs.d_files, sizeof(VfsFileEntry) * vfs.num_files, cudaMemcpyDeviceToHost));
    }
    std::vector<char> h_paths(vfs.paths_size + 1, 0);
    if (vfs.paths_size > 0) {
        CUDA_CHECK(cudaMemcpy(h_paths.data(), vfs.d_paths, vfs.paths_size, cudaMemcpyDeviceToHost));
    }
    std::vector<char> h_src(ts.src_size);
    CUDA_CHECK(cudaMemcpy(h_src.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> h_kind(ts.total_tokens);
    std::vector<uint32_t> h_off(ts.total_tokens);
    CUDA_CHECK(cudaMemcpy(h_kind.data(), ts.d_kind, ts.total_tokens, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_off.data(), ts.d_off, sizeof(uint32_t) * ts.total_tokens, cudaMemcpyDeviceToHost));

    auto get_path = [&](int32_t fid) -> std::string {
        if (fid < 0 || (uint32_t)fid >= vfs.num_files) return "<tmpl/neg>";
        const auto& fe = h_files[(uint32_t)fid];
        if (fe.path_off + fe.path_len > h_paths.size()) return "<bad>";
        return std::string(h_paths.data() + fe.path_off, fe.path_len);
    };

    // 1. Token kind breakdown & exact physical bytes written by lexer
    uint64_t tk_ident = 0, tk_kw = 0, tk_int = 0, tk_float = 0, tk_char = 0, tk_str = 0, tk_brace = 0, tk_eof = 0, tk_other = 0;
    for (uint32_t i = 0; i < ts.total_tokens; i++) {
        uint8_t k = h_kind[i];
        if (k == TK_IDENT) tk_ident++;
        else if (k == TK_INT) tk_int++;
        else if (k == TK_FLOAT) tk_float++;
        else if (k == TK_CHAR) tk_char++;
        else if (k == TK_STR) tk_str++;
        else if (k == TK_LBRACE || k == TK_RBRACE) tk_brace++;
        else if (k == TK_EOF) tk_eof++;
        else if (k >= TK_AUTO && k <= TK_BUILTIN_ALLOCA) tk_kw++;
        else tk_other++;
    }
    uint64_t val_writes = tk_ident + tk_int + tk_float + tk_char;
    double lex_phys_write_mb = (ts.total_tokens * (1.0 + 4.0 + 4.0 + 2.0) + val_writes * 8.0) / 1048576.0;
    double idx_phys_write_mb = (ts.total_tokens * (4.0 + 4.0)) / 1048576.0;
    fprintf(stderr, "[OBS-TOK-KINDS] total=%u | ident=%llu (%.1f%%) kw=%llu (%.1f%%) int=%llu flt=%llu chr=%llu str=%llu brace=%llu (%.1f%%) eof=%llu other=%llu | val_writes=%.1f%% | lex_write=%.1fMB idx_write=%.1fMB\n",
            ts.total_tokens,
            (unsigned long long)tk_ident, 100.0 * tk_ident / ts.total_tokens,
            (unsigned long long)tk_kw, 100.0 * tk_kw / ts.total_tokens,
            (unsigned long long)tk_int, (unsigned long long)tk_float, (unsigned long long)tk_char,
            (unsigned long long)tk_str,
            (unsigned long long)tk_brace, 100.0 * tk_brace / ts.total_tokens,
            (unsigned long long)tk_eof, (unsigned long long)tk_other,
            100.0 * val_writes / ts.total_tokens, lex_phys_write_mb, idx_phys_write_mb);

    // 2. Map every token to its owning flat chunk via monotonic sweep on cout_off!
    const uint32_t nc = sm.total_chunks;
    std::vector<uint32_t> chunk_toks(nc, 0);
    {
        uint32_t ci = 0;
        for (uint32_t ti = 0; ti < ts.total_tokens; ti++) {
            uint32_t off = h_off[ti];
            while (ci + 1 < nc && sm.cout_off[ci + 1] <= off) ci++;
            chunk_toks[ci]++;
        }
    }

    // 3. Per-chunk stats by source tag & origin + unique hcache/raw chunks + Tier A chunk dedup
    enum SrcTag { ST_TUEND = 0, ST_TMPL = 1, ST_VFS = 2, ST_HCACHE = 3, ST_STAGE = 4 };
    uint64_t st_cnt[5] = {}, st_bytes[5] = {}, st_toks[5] = {};
    uint64_t orig_bytes[4] = {}, orig_toks[4] = {}; // 0=c_body, 1=hdr_pch_tu, 2=hdr_nopch_tu, 3=tmpl
    uint64_t hc_gt64k_cnt = 0, raw_gt64k_cnt = 0;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> uniq_hc_off; // hc_out_off -> (bytes, toks)
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> uniq_raw_key; // (src_off<<32|src_len) -> (bytes, toks)
    std::unordered_set<Hash128, Hash128Hasher> chunk_tierA_seen;
    uint64_t chunk_tierA_uniq_bytes = 0, chunk_tierA_uniq_toks = 0;
    uint64_t hdr_chunk_tot_bytes = 0, hdr_chunk_tot_toks = 0;
    uint64_t hdr_chunk_tierA_uniq_bytes = 0, hdr_chunk_tierA_uniq_toks = 0;
    std::unordered_set<Hash128, Hash128Hasher> hdr_chunk_tierA_seen;

    // 4. Per-header-inclusion-span 3-tier histogram (grouped per (tu, fid) post-PCH header inclusion)
    struct HdrSpanAcc {
        uint64_t h1 = 14695981039346656037ULL;
        uint64_t h2 = 0xcbf29ce484222325ULL;
        uint64_t bytes = 0;
        uint64_t toks = 0;
        uint32_t chunks = 0;
        uint32_t cached_or_raw_chunks = 0;
        bool has_stage_miss = false;
    };
    struct HdrGlobalAgg {
        uint64_t tot_bytes = 0, tot_toks = 0;
        uint64_t uniqA_bytes = 0, uniqA_toks = 0;
        uint64_t tierB_bytes = 0, tierB_toks = 0;
        uint64_t tierB_uniq_bytes = 0, tierB_uniq_toks = 0;
        uint32_t tu_cnt = 0;
        uint32_t uniqA_cnt = 0;
        uint32_t tierB_cnt = 0;
        bool guarded = false;
        std::unordered_set<Hash128, Hash128Hasher> seenA;
        std::unordered_set<Hash128, Hash128Hasher> seenB;
    };
    std::unordered_map<int32_t, HdrGlobalAgg> hdr_agg;
    struct TuStats {
        uint32_t tu;
        int32_t fid;
        int8_t pch;
        uint64_t tot_bytes = 0, hdr_bytes = 0, body_bytes = 0;
        uint64_t tot_toks = 0, hdr_toks = 0, body_toks = 0;
        uint32_t chunks = 0;
    };
    std::vector<TuStats> tu_stats(num_tus);

    for (uint32_t tu = 0; tu < num_tus; tu++) {
        uint32_t cs = sm.tu_coff[tu];
        uint32_t ce = sm.tu_coff[tu + 1];
        int32_t root_fid = h_tus[tu].vfs_file_id;
        int8_t pid = h_pch[tu];
        tu_stats[tu] = {tu, root_fid, pid, 0, 0, 0, 0, 0, 0, ce - cs};

        std::unordered_map<int32_t, HdrSpanAcc> tu_hdr_spans;
        for (uint32_t ci = cs; ci < ce; ci++) {
            const PpChunk& c = sm.flat_chunks[ci];
            uint32_t len = sm.cout_len[ci];
            uint32_t off = sm.cout_off[ci];
            uint32_t nt  = chunk_toks[ci];
            uint64_t stag = (ci < stage_off.size()) ? stage_off[ci] : 0ULL;
            uint32_t hi = (uint32_t)(stag >> 32);

            SrcTag st = ST_STAGE;
            if (c.flags & CHK_TU_END) st = ST_TUEND;
            else if (c.flags & CHK_TMPL_BLOB) st = ST_TMPL;
            else if (hi == STAGE_TAG_VFS) st = ST_VFS;
            else if (hi == STAGE_TAG_HCACHE) st = ST_HCACHE;
            else st = ST_STAGE;

            st_cnt[st]++;
            st_bytes[st] += len;
            st_toks[st] += nt;

            if (st == ST_HCACHE && len > 0) {
                uint32_t hoff = (uint32_t)(stag & 0xFFFFFFFFULL);
                if (len >= 65536u) hc_gt64k_cnt++;
                auto it = uniq_hc_off.find(hoff);
                if (it == uniq_hc_off.end()) uniq_hc_off.emplace(hoff, std::make_pair(len, nt));
            } else if (st == ST_VFS && len > 0) {
                uint64_t rk = ((uint64_t)(uint32_t)(stag & 0xFFFFFFFFULL) << 32) | (uint64_t)len;
                if (len >= 65536u) raw_gt64k_cnt++;
                auto it = uniq_raw_key.find(rk);
                if (it == uniq_raw_key.end()) uniq_raw_key.emplace(rk, std::make_pair(len, nt));
            }

            if (!(c.flags & CHK_TU_END) && len > 0 && off + len <= ts.src_size) {
                uint64_t h1 = 14695981039346656037ULL, h2 = 0xcbf29ce484222325ULL;
                obs_hash_bytes(h_src.data() + off, len, h1, h2);
                Hash128 kh{h1, h2};
                if (chunk_tierA_seen.insert(kh).second) {
                    chunk_tierA_uniq_bytes += len;
                    chunk_tierA_uniq_toks  += nt;
                }
                if (c.file_id >= 0 && c.file_id != root_fid) {
                    hdr_chunk_tot_bytes += len;
                    hdr_chunk_tot_toks  += nt;
                    if (hdr_chunk_tierA_seen.insert(kh).second) {
                        hdr_chunk_tierA_uniq_bytes += len;
                        hdr_chunk_tierA_uniq_toks  += nt;
                    }
                }
            }

            if (c.flags & CHK_TU_END) continue;
            tu_stats[tu].tot_bytes += len;
            tu_stats[tu].tot_toks  += nt;

            if (c.file_id < 0 || (c.flags & CHK_TMPL_BLOB)) {
                orig_bytes[3] += len; orig_toks[3] += nt;
            } else if (c.file_id == root_fid) {
                orig_bytes[0] += len; orig_toks[0] += nt;
                tu_stats[tu].body_bytes += len;
                tu_stats[tu].body_toks  += nt;
            } else {
                int oi = (pid >= 0) ? 1 : 2;
                orig_bytes[oi] += len; orig_toks[oi] += nt;
                tu_stats[tu].hdr_bytes += len;
                tu_stats[tu].hdr_toks  += nt;
                if (len > 0 && off + len <= ts.src_size) {
                    auto& acc = tu_hdr_spans[c.file_id];
                    obs_hash_bytes(h_src.data() + off, len, acc.h1, acc.h2);
                    acc.bytes += len;
                    acc.toks  += nt;
                    acc.chunks++;
                    if (st == ST_HCACHE || st == ST_VFS) acc.cached_or_raw_chunks++;
                    else acc.has_stage_miss = true;
                }
            }
        }

        for (const auto& kv : tu_hdr_spans) {
            int32_t fid = kv.first;
            const auto& acc = kv.second;
            auto& g = hdr_agg[fid];
            g.guarded = (fid >= 0 && (uint32_t)fid < vfs.num_files && h_files[(uint32_t)fid].guard_hash != 0);
            g.tu_cnt++;
            g.tot_bytes += acc.bytes;
            g.tot_toks  += acc.toks;
            Hash128 kh{acc.h1, acc.h2};
            if (g.seenA.insert(kh).second) {
                g.uniqA_cnt++;
                g.uniqA_bytes += acc.bytes;
                g.uniqA_toks  += acc.toks;
            }
            if (g.guarded && !acc.has_stage_miss) {
                g.tierB_cnt++;
                g.tierB_bytes += acc.bytes;
                g.tierB_toks  += acc.toks;
                if (g.seenB.insert(kh).second) {
                    g.tierB_uniq_bytes += acc.bytes;
                    g.tierB_uniq_toks  += acc.toks;
                }
            }
        }
    }

    uint64_t uniq_hc_bytes = 0, uniq_hc_toks = 0;
    for (const auto& kv : uniq_hc_off) { uniq_hc_bytes += kv.second.first; uniq_hc_toks += kv.second.second; }
    uint64_t uniq_raw_bytes = 0, uniq_raw_toks = 0;
    for (const auto& kv : uniq_raw_key) { uniq_raw_bytes += kv.second.first; uniq_raw_toks += kv.second.second; }

    fprintf(stderr, "[OBS-CHUNK-SRC] total=%u (%.2fMB, %u toks) | HCACHE=%llu (%.2fMB, %.2fMtoks, uniq=%zu=%.2fMB/%.2fMtoks, >64K=%llu) | VFS_RAW=%llu (%.2fMB, %.2fMtoks, uniq=%zu=%.2fMB/%.2fMtoks, >64K=%llu) | STAGE=%llu (%.2fMB, %.2fMtoks) | TMPL=%llu (%.2fMB, %.2fMtoks) | TU_END=%llu\n",
            nc, ts.src_size / 1048576.0, ts.total_tokens,
            (unsigned long long)st_cnt[ST_HCACHE], st_bytes[ST_HCACHE] / 1048576.0, st_toks[ST_HCACHE] / 1e6,
            uniq_hc_off.size(), uniq_hc_bytes / 1048576.0, uniq_hc_toks / 1e6, (unsigned long long)hc_gt64k_cnt,
            (unsigned long long)st_cnt[ST_VFS], st_bytes[ST_VFS] / 1048576.0, st_toks[ST_VFS] / 1e6,
            uniq_raw_key.size(), uniq_raw_bytes / 1048576.0, uniq_raw_toks / 1e6, (unsigned long long)raw_gt64k_cnt,
            (unsigned long long)st_cnt[ST_STAGE], st_bytes[ST_STAGE] / 1048576.0, st_toks[ST_STAGE] / 1e6,
            (unsigned long long)st_cnt[ST_TMPL], st_bytes[ST_TMPL] / 1048576.0, st_toks[ST_TMPL] / 1e6,
            (unsigned long long)st_cnt[ST_TUEND]);

    uint64_t span_tot_b = 0, span_tot_t = 0, span_uA_b = 0, span_uA_t = 0;
    uint64_t span_B_b = 0, span_B_t = 0, span_uB_b = 0, span_uB_t = 0;
    uint64_t span_inst = 0, span_uA_cnt = 0, span_B_inst = 0;
    for (const auto& kv : hdr_agg) {
        const auto& g = kv.second;
        span_tot_b += g.tot_bytes; span_tot_t += g.tot_toks;
        span_uA_b  += g.uniqA_bytes; span_uA_t += g.uniqA_toks;
        span_B_b   += g.tierB_bytes; span_B_t  += g.tierB_toks;
        span_uB_b  += g.tierB_uniq_bytes; span_uB_t += g.tierB_uniq_toks;
        span_inst  += g.tu_cnt; span_uA_cnt += g.uniqA_cnt; span_B_inst += g.tierB_cnt;
    }

    fprintf(stderr, "[OBS-3TIER-ORIGIN] C_body=%.2fMB/%.2fMtoks (%.1f%%) | PostPCH_Hdrs(pch_tu)=%.2fMB/%.2fMtoks (%.1f%%) | PostPCH_Hdrs(nopch_tu)=%.2fMB/%.2fMtoks (%.1f%%) | Tmpl=%.2fMB/%.2fMtoks\n",
            orig_bytes[0] / 1048576.0, orig_toks[0] / 1e6, 100.0 * orig_toks[0] / ts.total_tokens,
            orig_bytes[1] / 1048576.0, orig_toks[1] / 1e6, 100.0 * orig_toks[1] / ts.total_tokens,
            orig_bytes[2] / 1048576.0, orig_toks[2] / 1e6, 100.0 * orig_toks[2] / ts.total_tokens,
            orig_bytes[3] / 1048576.0, orig_toks[3] / 1e6);

    fprintf(stderr, "[OBS-3TIER-DEDUP] AllChunks_TierA: uniq=%.2fMB/%.2fMtoks (dup=%.1f%%) | HdrChunks_TierA: tot=%.2fMB/%.2fMtoks uniq=%.2fMB/%.2fMtoks (dup=%.1f%%)\n",
            chunk_tierA_uniq_bytes / 1048576.0, chunk_tierA_uniq_toks / 1e6,
            100.0 * (1.0 - (double)chunk_tierA_uniq_toks / ts.total_tokens),
            hdr_chunk_tot_bytes / 1048576.0, hdr_chunk_tot_toks / 1e6,
            hdr_chunk_tierA_uniq_bytes / 1048576.0, hdr_chunk_tierA_uniq_toks / 1e6,
            hdr_chunk_tot_toks ? 100.0 * (1.0 - (double)hdr_chunk_tierA_uniq_toks / hdr_chunk_tot_toks) : 0.0);

    fprintf(stderr, "[OBS-3TIER-SPANS] DistinctHdrs=%zu Instances=%llu | TierA(exact): uniq_spans=%llu uniq=%.2fMB/%.2fMtoks dup=%.2fMB/%.2fMtoks (%.1f%% of hdrs, %.1f%% of wave) | TierB(guarded+validated): inst=%llu tot=%.2fMB/%.2fMtoks uniq=%.2fMB/%.2fMtoks dup=%.2fMB/%.2fMtoks (%.1f%% of wave)\n",
            hdr_agg.size(), (unsigned long long)span_inst, (unsigned long long)span_uA_cnt,
            span_uA_b / 1048576.0, span_uA_t / 1e6,
            (span_tot_b - span_uA_b) / 1048576.0, (span_tot_t - span_uA_t) / 1e6,
            span_tot_t ? 100.0 * (double)(span_tot_t - span_uA_t) / span_tot_t : 0.0,
            100.0 * (double)(span_tot_t - span_uA_t) / ts.total_tokens,
            (unsigned long long)span_B_inst,
            span_B_b / 1048576.0, span_B_t / 1e6,
            span_uB_b / 1048576.0, span_uB_t / 1e6,
            (span_B_b - span_uB_b) / 1048576.0, (span_B_t - span_uB_t) / 1e6,
            100.0 * (double)(span_B_t - span_uB_t) / ts.total_tokens);

    std::vector<std::pair<int32_t, const HdrGlobalAgg*>> top_h;
    top_h.reserve(hdr_agg.size());
    for (const auto& kv : hdr_agg) top_h.push_back({kv.first, &kv.second});
    std::sort(top_h.begin(), top_h.end(), [](const auto& a, const auto& b) {
        return a.second->tot_toks > b.second->tot_toks;
    });
    fprintf(stderr, "[OBS-TOP-HDRS] Top 20 post-PCH headers by total tokens:\n");
    for (size_t i = 0; i < top_h.size() && i < 20; i++) {
        int32_t fid = top_h[i].first;
        const auto& g = *top_h[i].second;
        fprintf(stderr, "  #%02zu fid=%4d g=%d tus=%4u uniqA=%3u tot=%6.2fMB/%5.2fMtoks uniq=%5.2fMB/%4.2fMtoks dup=%5.2fMtoks tierB=%u %s\n",
                i + 1, fid, g.guarded ? 1 : 0, g.tu_cnt, g.uniqA_cnt,
                g.tot_bytes / 1048576.0, g.tot_toks / 1e6,
                g.uniqA_bytes / 1048576.0, g.uniqA_toks / 1e6,
                (g.tot_toks - g.uniqA_toks) / 1e6, g.tierB_cnt, get_path(fid).c_str());
    }

    std::sort(tu_stats.begin(), tu_stats.end(), [](const TuStats& a, const TuStats& b) {
        return a.tot_toks > b.tot_toks;
    });
    fprintf(stderr, "[OBS-TOP-TUS] Top 15 TUs by post-PCH tokens:\n");
    for (size_t i = 0; i < tu_stats.size() && i < 15; i++) {
        const auto& s = tu_stats[i];
        fprintf(stderr, "  #%02zu tu=%4u pch=%2d chunks=%5u tot=%5.2fMB/%6.1fKtoks (hdr=%6.1fK body=%6.1fK) %s\n",
                i + 1, s.tu, (int)s.pch, s.chunks,
                s.tot_bytes / 1048576.0, s.tot_toks / 1e3,
                s.hdr_toks / 1e3, s.body_toks / 1e3, get_path(s.fid).c_str());
    }
    fflush(stderr);
}

} // namespace

void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id,
    const GpuDiagArena* diag,
    uint32_t compile_flags)
{
    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    if (tr) { fprintf(stderr, "[TRACE] PP start (tus=%u)\n", num_tus); fflush(stderr); }
    run_gpu_preprocessor(vfs, d_tus, num_tus, ts, prof.gpu_preprocess_ms, false, d_tu_pch_id, diag, compile_flags);
    prof.total_pp_bytes = ts.src_size;
    if (tr) { fprintf(stderr, "[TRACE] PP done (%.2fms, pp_bytes=%u)\n", prof.gpu_preprocess_ms, ts.src_size); fflush(stderr); }

    bool used_cached_lex = false;
    if (gpucc_exp_headers_enabled()) {
        PpChunkLexInput lex_inp;
        if (pp_get_chunk_lex_input(lex_inp)) {
            used_cached_lex = run_gpu_cached_lex_and_idx(
                lex_inp, ts, d_tus, num_tus,
                prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, prof.gpu_struct_idx_ms,
                diag, compile_flags);
        }
        pp_release_transient_after_lex();
    }

    if (used_cached_lex && getenv("GPUCC_VERIFY_HEADERS_TOK") != nullptr) {
        // Bit-for-bit differential verification against reference Lexer + StructIndex!
        uint32_t fast_n = ts.total_tokens;
        std::vector<TuDesc>   f_tus(num_tus);
        std::vector<uint8_t>  f_kind(fast_n);
        std::vector<uint32_t> f_off(fast_n), f_len(fast_n), f_match(fast_n);
        std::vector<uint64_t> f_val(fast_n);
        std::vector<uint16_t> f_flags(fast_n);
        std::vector<int32_t>  f_depth(fast_n);
        CUDA_CHECK(cudaMemcpy(f_tus.data(),   d_tus,      sizeof(TuDesc)   * num_tus, cudaMemcpyDeviceToHost));
        if (fast_n > 0) {
            CUDA_CHECK(cudaMemcpy(f_kind.data(),  ts.d_kind,  sizeof(uint8_t)  * fast_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(f_off.data(),   ts.d_off,   sizeof(uint32_t) * fast_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(f_len.data(),   ts.d_len,   sizeof(uint32_t) * fast_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(f_val.data(),   ts.d_val,   sizeof(uint64_t) * fast_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(f_flags.data(), ts.d_flags, sizeof(uint16_t) * fast_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(f_depth.data(), ts.d_depth, sizeof(int32_t)  * fast_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(f_match.data(), ts.d_match, sizeof(uint32_t) * fast_n, cudaMemcpyDeviceToHost));
        }
        double rd = 0, rt = 0, ri = 0;
        run_gpu_data_parallel_lexer(ts, d_tus, num_tus, rd, rt, diag, compile_flags);
        run_gpu_structural_indexer(ts, d_tus, num_tus, ri, diag);
        uint32_t ref_n = ts.total_tokens;
        if (fast_n != ref_n) {
            fprintf(stderr, "[VERIFY-HEADERS-TOK] FAIL total_tokens fast=%u != ref=%u\n", fast_n, ref_n);
            abort();
        }
        std::vector<TuDesc>   r_tus(num_tus);
        std::vector<uint8_t>  r_kind(ref_n);
        std::vector<uint32_t> r_off(ref_n), r_len(ref_n), r_match(ref_n);
        std::vector<uint64_t> r_val(ref_n);
        std::vector<uint16_t> r_flags(ref_n);
        std::vector<int32_t>  r_depth(ref_n);
        CUDA_CHECK(cudaMemcpy(r_tus.data(),   d_tus,      sizeof(TuDesc)   * num_tus, cudaMemcpyDeviceToHost));
        if (ref_n > 0) {
            CUDA_CHECK(cudaMemcpy(r_kind.data(),  ts.d_kind,  sizeof(uint8_t)  * ref_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_off.data(),   ts.d_off,   sizeof(uint32_t) * ref_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_len.data(),   ts.d_len,   sizeof(uint32_t) * ref_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_val.data(),   ts.d_val,   sizeof(uint64_t) * ref_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_flags.data(), ts.d_flags, sizeof(uint16_t) * ref_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_depth.data(), ts.d_depth, sizeof(int32_t)  * ref_n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_match.data(), ts.d_match, sizeof(uint32_t) * ref_n, cudaMemcpyDeviceToHost));
        }
        for (uint32_t t = 0; t < num_tus; t++) {
            if (f_tus[t].tok_start != r_tus[t].tok_start || f_tus[t].tok_count != r_tus[t].tok_count) {
                fprintf(stderr, "[VERIFY-HEADERS-TOK] FAIL tu=%u start/count fast=(%u,%u) ref=(%u,%u)\n",
                        t, f_tus[t].tok_start, f_tus[t].tok_count, r_tus[t].tok_start, r_tus[t].tok_count);
                abort();
            }
        }
        for (uint32_t i = 0; i < ref_n; i++) {
            bool has_v = (r_kind[i] == TK_IDENT || r_kind[i] == TK_INT || r_kind[i] == TK_FLOAT || r_kind[i] == TK_CHAR);
            if (f_kind[i] != r_kind[i] || f_off[i] != r_off[i] || f_len[i] != r_len[i] ||
                f_flags[i] != r_flags[i] || f_depth[i] != r_depth[i] || f_match[i] != r_match[i] ||
                (has_v && f_val[i] != r_val[i])) {
                fprintf(stderr, "[VERIFY-HEADERS-TOK] FAIL tok=%u/%u fast(k=%u off=%u len=%u fl=%u d=%d m=%u v=%llx) != ref(k=%u off=%u len=%u fl=%u d=%d m=%u v=%llx)\n",
                        i, ref_n,
                        (unsigned)f_kind[i], f_off[i], f_len[i], (unsigned)f_flags[i], f_depth[i], f_match[i], (unsigned long long)f_val[i],
                        (unsigned)r_kind[i], r_off[i], r_len[i], (unsigned)r_flags[i], r_depth[i], r_match[i], (unsigned long long)r_val[i]);
                abort();
            }
        }
        fprintf(stderr, "[VERIFY-HEADERS-TOK] PASS 100%% bit-identical across %u tokens (%u TUs)!\n", ref_n, num_tus);
        fflush(stderr);
    }

    if (!used_cached_lex) {
        run_gpu_data_parallel_lexer(ts, d_tus, num_tus, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, diag, compile_flags);
        if (tr) { fprintf(stderr, "[TRACE] Lex done (dfa=%.2fms tok=%.2fms tokens=%u)\n", prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, ts.total_tokens); fflush(stderr); }
        run_gpu_structural_indexer(ts, d_tus, num_tus, prof.gpu_struct_idx_ms, diag);
        if (tr) { fprintf(stderr, "[TRACE] Idx done (%.2fms)\n", prof.gpu_struct_idx_ms); fflush(stderr); }
    } else if (tr) {
        fprintf(stderr, "[TRACE] Lex+Idx CACHED done (probe=%.2fms tok=%.2fms idx=%.2fms tokens=%u)\n",
                prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, prof.gpu_struct_idx_ms, ts.total_tokens);
        fflush(stderr);
    }
    prof.total_tokens = ts.total_tokens;
    if (getenv("GPUCC_OBS_FRONTEND") != nullptr) {
        obs_dump_frontend_histogram(vfs, d_tus, num_tus, ts, d_tu_pch_id);
    }
}

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms,
    uint32_t compile_flags)
{
    double m_pp = 0, m_dfa = 0, m_tok = 0, m_idx = 0;
    run_gpu_preprocessor(vfs, d_pch_tus, num_pchs, pch_ts, m_pp, true, nullptr, nullptr, compile_flags);
    run_gpu_data_parallel_lexer(pch_ts, d_pch_tus, num_pchs, m_dfa, m_tok, nullptr, compile_flags);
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
