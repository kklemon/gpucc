#include "host/vfs/vfs_builder.hpp"
#include "frontend/preprocess/preprocess.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace {

struct PchCand {
    int32_t fid;
    uint64_t cbytes;
    uint64_t score;
    uint64_t bs_hash;
    double avg_pos;
    const uint64_t* bs;
};

struct PchPlannerCtx {
    const std::vector<VfsFileEntry>& files;
    const std::vector<std::vector<int32_t>>& inc_edges;
    uint32_t nf;
    uint32_t nt;
    uint32_t W;

    void compute_closure(const std::vector<int32_t>& roots, uint64_t* out_bs) const {
        memset(out_bs, 0, sizeof(uint64_t) * W);
        std::vector<int32_t> stk = roots;
        while (!stk.empty()) {
            int32_t u = stk.back(); stk.pop_back();
            if (u < 0 || (uint32_t)u >= nf) continue;
            uint64_t mask = 1ULL << ((uint32_t)u & 63u);
            if (out_bs[(uint32_t)u >> 6] & mask) continue;
            out_bs[(uint32_t)u >> 6] |= mask;
            for (int32_t v : inc_edges[u]) {
                if (v >= 0 && (uint32_t)v < nf &&
                    !(out_bs[(uint32_t)v >> 6] & (1ULL << ((uint32_t)v & 63u))))
                    stk.push_back(v);
            }
        }
    }

    uint64_t bitset_bytes(const uint64_t* bs) const {
        uint64_t cb = 0;
        for (uint32_t w = 0; w < W; w++) {
            uint64_t bits = bs[w];
            while (bits) {
                uint32_t b = (uint32_t)__builtin_ctzll(bits);
                uint32_t fid = (w << 6) + b;
                if (fid < nf) cb += files[fid].data_len;
                bits &= bits - 1;
            }
        }
        return cb;
    }

    uint64_t delta_bytes(const uint64_t* add_bs, const uint64_t* cur_bs) const {
        uint64_t cb = 0;
        for (uint32_t w = 0; w < W; w++) {
            uint64_t bits = add_bs[w] & ~cur_bs[w];
            while (bits) {
                uint32_t b = (uint32_t)__builtin_ctzll(bits);
                uint32_t fid = (w << 6) + b;
                if (fid < nf) cb += files[fid].data_len;
                bits &= bits - 1;
            }
        }
        return cb;
    }

    bool is_subset(const uint64_t* sub, const uint64_t* sup) const {
        for (uint32_t w = 0; w < W; w++) {
            if (sub[w] & ~sup[w]) return false;
        }
        return true;
    }
};

std::vector<PchCand> select_pch_candidates(
    const PchPlannerCtx& ctx,
    const std::vector<uint32_t>& direct_freq,
    const std::vector<uint64_t>& direct_pos_sum,
    const std::vector<int32_t>& uniq_hdr_slot,
    const std::vector<uint64_t>& forced_bs,
    const std::vector<uint64_t>& hdr_closures,
    const std::vector<uint64_t>& tu_pre_bs,
    bool has_force_fids)
{
    const uint32_t min_df = (ctx.nt >= 256) ? 4u : 3u;
    const uint64_t min_cb = has_force_fids ? 16384ULL : 12288ULL;
    std::vector<PchCand> raw_cands;
    raw_cands.reserve(1024);
    for (uint32_t h = 0; h < ctx.nf; h++) {
        if (direct_freq[h] < min_df) continue;
        if (forced_bs[h >> 6] & (1ULL << (h & 63u))) continue;
        if (ctx.files[h].guard_hash == 0) continue;
        int32_t sl = uniq_hdr_slot[h];
        if (sl < 0) continue;
        const uint64_t* bs = hdr_closures.data() + (size_t)sl * ctx.W;
        uint64_t cb = ctx.bitset_bytes(bs);
        if (cb < min_cb) continue;
        uint32_t hw = h >> 6;
        uint64_t hm = 1ULL << (h & 63u);
        uint32_t freq = 0;
        for (uint32_t t = 0; t < ctx.nt; t++) {
            if (tu_pre_bs[(size_t)t * ctx.W + hw] & hm) freq++;
        }
        if (freq < min_df) continue;
        uint64_t bsh = 14695981039346656037ULL;
        for (uint32_t w = 0; w < ctx.W; w++) { bsh ^= bs[w]; bsh *= 1099511628211ULL; }
        double apos = (double)direct_pos_sum[h] / (double)direct_freq[h];
        raw_cands.push_back({(int32_t)h, cb, (uint64_t)freq * cb, bsh, apos, bs});
    }
    std::sort(raw_cands.begin(), raw_cands.end(), [&](const PchCand& a, const PchCand& b) {
        if (a.score != b.score) return a.score > b.score;
        return direct_freq[a.fid] > direct_freq[b.fid];
    });

    // Deduplicate exact-identical closures (keep highest-direct_freq representative)
    std::vector<PchCand> cands;
    cands.reserve(raw_cands.size());
    std::unordered_map<uint64_t, std::vector<size_t>> bs_buckets;
    bs_buckets.reserve(raw_cands.size() * 2 + 16);
    for (const auto& rc : raw_cands) {
        bool dup = false;
        auto it = bs_buckets.find(rc.bs_hash);
        if (it != bs_buckets.end()) {
            for (size_t prev : it->second) {
                if (cands[prev].cbytes == rc.cbytes &&
                    memcmp(cands[prev].bs, rc.bs, sizeof(uint64_t) * ctx.W) == 0) {
                    dup = true;
                    break;
                }
            }
        }
        if (!dup) {
            bs_buckets[rc.bs_hash].push_back(cands.size());
            cands.push_back(rc);
            if (cands.size() >= 1024) break;
        }
    }
    return cands;
}

struct PchTune {
    uint32_t max_anchors = 20u;
    uint64_t max_bytes   = 14ULL * 1024 * 1024;
    uint64_t min_add_b   = 16384ULL;
};

PchTune get_pch_tune() {
    PchTune t;
    if (const char* s = getenv("GPUCC_PCH_MAX_MB")) {
        int v = atoi(s);
        if (v >= 4 && v <= 48) t.max_bytes = (uint64_t)v * 1024ULL * 1024ULL;
    }
    if (const char* s = getenv("GPUCC_PCH_MAX_ANCHORS")) {
        int v = atoi(s);
        if (v >= 2 && v <= 64) t.max_anchors = (uint32_t)v;
    }
    return t;
}

void evaluate_pch_extensions(
    const PchPlannerCtx& ctx,
    const PchTune& tune,
    const std::vector<PchCand>& cands,
    const std::vector<uint64_t>& tu_pre_bs,
    const std::vector<uint64_t>& tu_saved,
    const MultiPchPlan& plan,
    const std::vector<std::vector<uint64_t>>& pch_bs_list,
    const std::vector<uint64_t>& pch_bytes_list,
    int& best_ci,
    int& best_base_p,
    uint64_t& best_gain)
{
    const uint32_t np = (uint32_t)pch_bs_list.size();
    std::vector<std::vector<uint32_t>> owners(np);
    for (uint32_t t = 0; t < ctx.nt; t++) {
        int8_t pid = plan.tu_pch_id[t];
        if (pid >= 0 && (uint32_t)pid < np) owners[(uint32_t)pid].push_back(t);
    }

    struct ExtTask { uint32_t p; size_t ci; uint64_t add_b; };
    std::vector<std::vector<ExtTask>> per_p_tasks(np);
    global_vfs_pool().parallel_for(np, [&](size_t pi) {
        uint32_t p = (uint32_t)pi;
        if (owners[p].size() < 6 || plan.anchor_groups[p].size() >= tune.max_anchors) return;
        if (pch_bytes_list[p] + tune.min_add_b > tune.max_bytes) return;
        const uint64_t* pbs = pch_bs_list[p].data();
        std::vector<std::pair<uint64_t, std::pair<size_t, uint64_t>>> top_c;
        top_c.reserve(64);
        for (size_t ci = 0; ci < cands.size(); ci++) {
            int32_t hf = cands[ci].fid;
            uint32_t aw = (uint32_t)hf >> 6;
            uint64_t am = 1ULL << ((uint32_t)hf & 63u);
            if (pbs[aw] & am) continue;
            uint64_t add_b = ctx.delta_bytes(cands[ci].bs, pbs);
            if (add_b < tune.min_add_b || pch_bytes_list[p] + add_b > tune.max_bytes) continue;
            uint32_t cnt = 0;
            for (uint32_t t : owners[p]) {
                if (tu_pre_bs[(size_t)t * ctx.W + aw] & am) cnt++;
            }
            if (cnt >= 4u) top_c.push_back({(uint64_t)cnt * add_b, {ci, add_b}});
        }
        if (top_c.size() > 48) {
            std::partial_sort(top_c.begin(), top_c.begin() + 48, top_c.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            top_c.resize(48);
        }
        auto& out = per_p_tasks[p];
        out.reserve(top_c.size());
        for (const auto& tc : top_c) out.push_back({p, tc.second.first, tc.second.second});
    }, 1);

    std::vector<ExtTask> tasks;
    for (uint32_t p = 0; p < np; p++) {
        tasks.insert(tasks.end(), per_p_tasks[p].begin(), per_p_tasks[p].end());
    }
    if (tasks.empty()) return;

    std::vector<uint64_t> task_gains(tasks.size(), 0);
    global_vfs_pool().parallel_for(tasks.size(), [&](size_t ti) {
        uint32_t p     = tasks[ti].p;
        size_t ci      = tasks[ti].ci;
        uint64_t add_b = tasks[ti].add_b;
        uint64_t ub    = pch_bytes_list[p] + add_b;
        uint32_t aw    = (uint32_t)cands[ci].fid >> 6;
        uint64_t am    = 1ULL << ((uint32_t)cands[ci].fid & 63u);
        const uint64_t* cbs = cands[ci].bs;
        uint64_t g = 0;
        uint32_t cnt = 0;
        for (uint32_t t : owners[p]) {
            if (ub <= tu_saved[t]) continue;
            const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * ctx.W;
            if (!(tbs[aw] & am)) continue;
            if (ctx.is_subset(cbs, tbs)) {
                g += (ub - tu_saved[t]);
                cnt++;
            }
        }
        if (cnt >= 4u) task_gains[ti] = g;
    }, 8);

    for (size_t ti = 0; ti < tasks.size(); ti++) {
        if (task_gains[ti] > best_gain) {
            best_gain   = task_gains[ti];
            best_base_p = (int)tasks[ti].p;
            best_ci     = (int)tasks[ti].ci;
        }
    }
}

void augment_composite_pch(
    const PchPlannerCtx& ctx,
    const PchTune& tune,
    const std::vector<PchCand>& cands,
    const std::vector<uint64_t>& tu_pre_bs,
    const std::vector<uint64_t>& tu_saved,
    std::vector<uint64_t>& cand_gains,
    std::vector<int32_t>& comp_fids,
    std::vector<uint64_t>& comp_bs,
    uint64_t& comp_bytes,
    uint64_t& comp_gain,
    std::vector<uint32_t>& match_tus)
{
    while (comp_fids.size() < tune.max_anchors && comp_bytes + tune.min_add_b <= tune.max_bytes) {
        global_vfs_pool().parallel_for(cands.size(), [&](size_t ci) {
            int32_t hf = cands[ci].fid;
            uint32_t aw = (uint32_t)hf >> 6;
            uint64_t am = 1ULL << ((uint32_t)hf & 63u);
            if (comp_bs[aw] & am) { cand_gains[ci] = 0; return; }
            uint64_t add_b = ctx.delta_bytes(cands[ci].bs, comp_bs.data());
            if (add_b < tune.min_add_b) { cand_gains[ci] = 0; return; }
            uint64_t ub = comp_bytes + add_b;
            if (ub > tune.max_bytes) { cand_gains[ci] = 0; return; }
            uint64_t ug = 0;
            uint32_t ucnt = 0;
            const uint64_t* cbs = cands[ci].bs;
            for (uint32_t t : match_tus) {
                if (ub <= tu_saved[t]) continue;
                const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * ctx.W;
                if (!(tbs[aw] & am)) continue;
                if (ctx.is_subset(cbs, tbs)) {
                    ug += (ub - tu_saved[t]);
                    ucnt++;
                }
            }
            cand_gains[ci] = (ucnt >= 4u) ? ug : 0ULL;
        }, 8);

        int aug_ci = -1;
        uint64_t aug_gain = comp_gain;
        for (size_t ci = 0; ci < cands.size(); ci++) {
            if (cand_gains[ci] > aug_gain) {
                aug_gain = cand_gains[ci];
                aug_ci = (int)ci;
            }
        }
        if (aug_ci < 0 || aug_gain < comp_gain + (comp_gain >> 8) + 131072ULL) break;

        int32_t hf = cands[aug_ci].fid;
        uint64_t add_b = ctx.delta_bytes(cands[aug_ci].bs, comp_bs.data());
        for (uint32_t w = 0; w < ctx.W; w++) comp_bs[w] |= cands[aug_ci].bs[w];
        comp_bytes += add_b;
        comp_gain = aug_gain;
        comp_fids.push_back(hf);

        std::vector<uint32_t> next_tus;
        next_tus.reserve(match_tus.size());
        uint32_t aw = (uint32_t)hf >> 6;
        uint64_t am = 1ULL << ((uint32_t)hf & 63u);
        const uint64_t* cbs = cands[aug_ci].bs;
        for (uint32_t t : match_tus) {
            const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * ctx.W;
            if ((tbs[aw] & am) && ctx.is_subset(cbs, tbs)) next_tus.push_back(t);
        }
        match_tus.swap(next_tus);
        if (match_tus.size() < 4) break;
    }
}

// Build exact set of unconditionally-defined command-line & forced-include macros
// (e.g. __KERNEL__, CONFIG_64BIT, CONFIG_SMP, CONFIG_X86_64, ...) from predefs + force_fids closure.
void collect_known_forced_macros(
    const std::string& predefs,
    const std::vector<VfsFileEntry>& files,
    const std::vector<HostVfsBuilder::FilePayload>& payloads,
    const std::vector<std::vector<int32_t>>& file_direct_incs,
    const std::vector<int32_t>& force_fids,
    std::unordered_set<std::string>& out_defined,
    std::unordered_set<std::string>* out_possible = nullptr)
{
    auto scan_defs = [&](const char* s, size_t n, bool only_top_level) {
        int if_d = 0;
        bool at_bol = true;
        size_t i = 0;
        while (i < n) {
            char c = s[i];
            if (c == '\n') { at_bol = true; i++; continue; }
            if (c == ' ' || c == '\t' || c == '\r') { i++; continue; }
            if (c == '/' && i + 1 < n && s[i + 1] == '/') {
                i += 2; while (i < n && s[i] != '\n') i++; continue;
            }
            if (c == '/' && i + 1 < n && s[i + 1] == '*') {
                i += 2;
                while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) {
                    if (s[i] == '\n') at_bol = true;
                    i++;
                }
                if (i + 1 < n) i += 2;
                continue;
            }
            if (at_bol && c == '#') {
                at_bol = false;
                size_t p = i + 1;
                while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
                size_t ks = p;
                while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || s[p] == '_')) p++;
                size_t kl = p - ks;
                if ((kl == 2 && memcmp(s + ks, "if", 2) == 0) ||
                    (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0) ||
                    (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0)) {
                    if_d++;
                } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                    if (if_d > 0) if_d--;
                } else if (kl == 6 && memcmp(s + ks, "define", 6) == 0) {
                    while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
                    size_t ms = p;
                    while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= 'A' && s[p] <= 'Z') ||
                                     (s[p] >= '0' && s[p] <= '9') || s[p] == '_')) p++;
                    if (p > ms) {
                        if (out_possible) out_possible->emplace(s + ms, p - ms);
                        if (!only_top_level || if_d <= 1) out_defined.emplace(s + ms, p - ms);
                    }
                } else if (kl == 5 && memcmp(s + ks, "undef", 5) == 0) {
                    while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
                    size_t ms = p;
                    while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= 'A' && s[p] <= 'Z') ||
                                     (s[p] >= '0' && s[p] <= '9') || s[p] == '_')) p++;
                    if (p > ms) out_defined.erase(std::string(s + ms, p - ms));
                }
                i = p;
                while (i < n) {
                    if (s[i] == '\\' && i + 1 < n && s[i + 1] == '\n') { i += 2; continue; }
                    if (s[i] == '\n') { at_bol = true; i++; break; }
                    i++;
                }
                continue;
            }
            at_bol = false;
            i++;
        }
    };

    scan_defs(predefs.data(), predefs.size(), false);
    if (force_fids.empty()) return;

    // BFS over forced includes to pick up generated/autoconf.h CONFIG_* defines
    const uint32_t nf = (uint32_t)files.size();
    std::vector<uint8_t> vis(nf, 0);
    std::vector<int32_t> stk = force_fids;
    while (!stk.empty()) {
        int32_t u = stk.back(); stk.pop_back();
        if (u < 0 || (uint32_t)u >= nf || vis[u]) continue;
        vis[u] = 1;
        if ((size_t)u < payloads.size() && payloads[u].ptr) {
            scan_defs(payloads[u].ptr, payloads[u].len, true);
        }
        for (int32_t v : file_direct_incs[u]) {
            if (v >= 0 && (uint32_t)v < nf && !vis[v]) stk.push_back(v);
        }
    }
}

// Evaluate simple preprocessor conditionals against forced-include/CLI macro set.
// Returns: +1 = proven TRUE, -1 = proven FALSE, 0 = UNKNOWN (sound under-approximation treats 0 as FALSE).
int eval_known_cond(
    const char* s, size_t len, bool is_ifdef, bool is_ifndef,
    const std::unordered_set<std::string>& known_def, bool has_kconfig)
{
    auto is_id = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    auto trim = [&](size_t& a, size_t& b) {
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) a++;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) b--;
    };
    auto lookup = [&](const char* nm, size_t nl) -> int {
        if (nl == 0) return 0;
        std::string key(nm, nl);
        if (known_def.count(key)) return 1;
        if (has_kconfig && nl > 7 && memcmp(nm, "CONFIG_", 7) == 0) return -1;
        if (key == "__ASSEMBLY__" || key == "__clang__" || key == "__cplusplus" || key == "_WIN32") return -1;
        return 0;
    };

    size_t a = 0, b = len;
    trim(a, b);
    // Strip trailing // or /* comment on same line
    for (size_t i = a; i + 1 < b; i++) {
        if (s[i] == '/' && (s[i + 1] == '/' || s[i + 1] == '*')) { b = i; break; }
    }
    trim(a, b);
    if (a >= b) return 0;

    if (is_ifdef || is_ifndef) {
        size_t p = a;
        while (p < b && is_id(s[p])) p++;
        int v = lookup(s + a, p - a);
        return is_ifndef ? -v : v;
    }

    // #if / #elif simple patterns:
    // 1. Linux tracepoint header guard: `#if !defined(_TRACE_...) || defined(TRACE_HEADER_MULTI_READ)`
    if (b - a > 30) {
        std::string_view sv(s + a, b - a);
        if (sv.find("TRACE_HEADER_MULTI_READ") != std::string_view::npos &&
            sv.find("!defined(") != std::string_view::npos) {
            return 1;
        }
    }
    // Strip outer parens
    while (b > a + 2 && s[a] == '(' && s[b - 1] == ')') {
        int d = 0; bool ok = true;
        for (size_t i = a; i < b - 1; i++) {
            if (s[i] == '(') d++;
            else if (s[i] == ')') { if (--d == 0) { ok = false; break; } }
        }
        if (!ok) break;
        a++; b--; trim(a, b);
    }

    // Compound top-level `||` and `&&` (e.g. `#if defined(__KERNEL__) || defined(...)`, `#if defined(CONFIG_X) && ...`)
    {
        int d = 0;
        for (size_t i = a; i + 1 < b; i++) {
            if (s[i] == '(') d++;
            else if (s[i] == ')') { if (d > 0) d--; }
            else if (d == 0 && s[i] == '|' && s[i + 1] == '|') {
                int lv = eval_known_cond(s + a, i - a, false, false, known_def, has_kconfig);
                if (lv == 1) return 1;
                int rv = eval_known_cond(s + i + 2, b - (i + 2), false, false, known_def, has_kconfig);
                if (rv == 1) return 1;
                return (lv == -1 && rv == -1) ? -1 : 0;
            }
        }
        d = 0;
        for (size_t i = a; i + 1 < b; i++) {
            if (s[i] == '(') d++;
            else if (s[i] == ')') { if (d > 0) d--; }
            else if (d == 0 && s[i] == '&' && s[i + 1] == '&') {
                int lv = eval_known_cond(s + a, i - a, false, false, known_def, has_kconfig);
                if (lv == -1) return -1;
                int rv = eval_known_cond(s + i + 2, b - (i + 2), false, false, known_def, has_kconfig);
                if (rv == -1) return -1;
                return (lv == 1 && rv == 1) ? 1 : 0;
            }
        }
    }

    bool neg = false;
    if (a < b && s[a] == '!') { neg = true; a++; trim(a, b); }
    auto apply_neg = [&](int v) { return neg ? -v : v; };

    // 2. Single integer literal 0 or 1
    if (b - a == 1 && (s[a] == '0' || s[a] == '1')) {
        return apply_neg(s[a] == '1' ? 1 : -1);
    }
    // 3. defined(MACRO) or defined MACRO
    if (b - a > 7 && memcmp(s + a, "defined", 7) == 0 && (s[a + 7] == ' ' || s[a + 7] == '\t' || s[a + 7] == '(')) {
        size_t p = a + 7;
        while (p < b && (s[p] == ' ' || s[p] == '\t')) p++;
        bool hp = (p < b && s[p] == '(');
        if (hp) { p++; while (p < b && (s[p] == ' ' || s[p] == '\t')) p++; }
        size_t ms = p;
        while (p < b && is_id(s[p])) p++;
        size_t me = p;
        while (p < b && (s[p] == ' ' || s[p] == '\t')) p++;
        if (hp) { if (p >= b || s[p] != ')') return 0; p++; while (p < b && (s[p] == ' ' || s[p] == '\t')) p++; }
        if (p == b) return apply_neg(lookup(s + ms, me - ms));
    }
    // 4. IS_ENABLED(CONFIG_X) / IS_BUILTIN(CONFIG_X)
    if (has_kconfig && b - a > 12 &&
        (memcmp(s + a, "IS_ENABLED(", 11) == 0 || memcmp(s + a, "IS_BUILTIN(", 11) == 0) &&
        s[b - 1] == ')') {
        size_t ms = a + 11, me = b - 1;
        trim(ms, me);
        size_t p = ms;
        while (p < me && is_id(s[p])) p++;
        if (p == me) return apply_neg(lookup(s + ms, me - ms));
    }
    return 0;
}

// Extract ONLY provably-active #include edges per header (respecting include guard + forced-include CONFIG_* macros)!
// Prevents dead #ifdef branches (e.g. CONFIG_32BIT / CONFIG_PREEMPT_RT / CONFIG_FORTIFY_SOURCE)
// from injecting >1.4MB of phantom headers into linux/module.h's closure, while still tracking
// active CONFIG_64BIT / CONFIG_SMP / __KERNEL__ / tracepoint #include edges!
std::vector<std::vector<int32_t>> build_uncond_inc_edges(
    const std::vector<VfsFileEntry>& files,
    const std::vector<HostVfsBuilder::FilePayload>& payloads,
    const std::string& paths_buf,
    const std::vector<std::vector<int32_t>>& file_direct_incs,
    const std::unordered_set<std::string>& known_def,
    bool has_kconfig)
{
    const uint32_t nf = (uint32_t)files.size();
    std::vector<std::vector<int32_t>> out(nf);

    struct IfFrame {
        bool parent_active;
        bool cur_active;
        bool any_taken;
        bool all_known;
    };

    global_vfs_pool().parallel_for(nf, [&](size_t ui) {
        const auto& direct = file_direct_incs[ui];
        if (direct.empty()) return;
        const VfsFileEntry& fe = files[ui];
        if (ui >= payloads.size() || !payloads[ui].ptr) { out[ui] = direct; return; }
        const char* s = payloads[ui].ptr;
        const size_t n = payloads[ui].len;
        const bool has_guard = (fe.guard_hash != 0);

        std::vector<std::pair<const char*, size_t>> active_names;
        active_names.reserve(direct.size());
        bool saw_skipped_inc = false;
        IfFrame stk[64];
        int sp = 0;
        bool cur_active = true;
        bool at_bol = true;
        size_t i = 0;
        while (i < n) {
            char c = s[i];
            if (c == '\n') { at_bol = true; i++; continue; }
            if (c == ' ' || c == '\t' || c == '\r') { i++; continue; }
            if (c == '/' && i + 1 < n && s[i + 1] == '/') {
                i += 2;
                while (i < n && s[i] != '\n') i++;
                continue;
            }
            if (c == '/' && i + 1 < n && s[i + 1] == '*') {
                i += 2;
                while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) {
                    if (s[i] == '\n') at_bol = true;
                    i++;
                }
                if (i + 1 < n) i += 2;
                continue;
            }
            if (at_bol && c == '#') {
                at_bol = false;
                size_t p = i + 1;
                while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
                size_t ks = p;
                while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || s[p] == '_')) p++;
                size_t kl = p - ks;

                // Find end of directive line (ignoring backslash continuations for simple #if)
                size_t le = p;
                while (le < n) {
                    if (s[le] == '\\' && le + 1 < n && s[le + 1] == '\n') { le += 2; continue; }
                    if (s[le] == '\n') break;
                    le++;
                }

                bool is_if     = (kl == 2 && memcmp(s + ks, "if", 2) == 0);
                bool is_ifdef  = (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0);
                bool is_ifndef = (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0);
                if (is_if || is_ifdef || is_ifndef) {
                    int ev = 0;
                    if (sp == 0 && has_guard && is_ifndef) {
                        ev = 1; // outer include guard is always active on first include
                    } else if (cur_active) {
                        ev = eval_known_cond(s + p, le - p, is_ifdef, is_ifndef, known_def, has_kconfig);
                    }
                    bool taken = cur_active && (ev == 1);
                    if (sp < 64) {
                        stk[sp++] = {cur_active, taken, taken, ev != 0};
                    }
                    cur_active = taken;
                } else if (kl == 4 && memcmp(s + ks, "elif", 4) == 0) {
                    if (sp > 0) {
                        auto& fr = stk[sp - 1];
                        if (fr.parent_active && !fr.any_taken && fr.all_known) {
                            int ev = eval_known_cond(s + p, le - p, false, false, known_def, has_kconfig);
                            fr.cur_active = (ev == 1);
                            if (fr.cur_active) fr.any_taken = true;
                            if (ev == 0) fr.all_known = false;
                        } else {
                            fr.cur_active = false;
                            if (!fr.any_taken) fr.all_known = false;
                        }
                        cur_active = fr.cur_active;
                    }
                } else if (kl == 4 && memcmp(s + ks, "else", 4) == 0) {
                    if (sp > 0) {
                        auto& fr = stk[sp - 1];
                        fr.cur_active = (fr.parent_active && !fr.any_taken && fr.all_known);
                        if (fr.cur_active) fr.any_taken = true;
                        cur_active = fr.cur_active;
                    }
                } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                    if (sp > 0) {
                        sp--;
                        cur_active = (sp > 0) ? stk[sp - 1].cur_active : true;
                    }
                } else if ((kl == 7 && memcmp(s + ks, "include", 7) == 0) ||
                           (kl == 12 && memcmp(s + ks, "include_next", 12) == 0)) {
                    size_t q = p;
                    while (q < le && (s[q] == ' ' || s[q] == '\t')) q++;
                    if (q < le && (s[q] == '<' || s[q] == '"')) {
                        char close_ch = (s[q] == '<') ? '>' : '"';
                        q++;
                        size_t ns = q;
                        while (q < le && s[q] != close_ch) q++;
                        if (q < le && s[q] == close_ch && q > ns) {
                            if (cur_active) active_names.push_back({s + ns, q - ns});
                            else saw_skipped_inc = true;
                        }
                    }
                }
                i = (le < n) ? (le + 1) : n;
                at_bol = true;
                continue;
            }
            at_bol = false;
            if (c == '"' || c == '\'') {
                char q = c;
                i++;
                while (i < n && s[i] != q && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < n) i += 2;
                    else i++;
                }
                if (i < n && s[i] == q) i++;
                continue;
            }
            i++;
        }

        if (!saw_skipped_inc) {
            out[ui] = direct;
            return;
        }
        if (active_names.empty()) return;

        auto& dst = out[ui];
        dst.reserve(active_names.size());
        for (const auto& un : active_names) {
            const char* nm = un.first;
            size_t nl = un.second;
            while (nl >= 2 && nm[0] == '.' && nm[1] == '/') { nm += 2; nl -= 2; }
            while (nl >= 3 && nm[0] == '.' && nm[1] == '.' && nm[2] == '/') { nm += 3; nl -= 3; }
            if (nl == 0) continue;
            for (int32_t v : direct) {
                if (v < 0 || (uint32_t)v >= nf) continue;
                const char* vp = paths_buf.data() + files[v].path_off;
                size_t vl = files[v].path_len;
                if (vl >= nl && memcmp(vp + vl - nl, nm, nl) == 0 &&
                    (vl == nl || vp[vl - nl - 1] == '/')) {
                    dst.push_back(v);
                    break;
                }
            }
        }
    }, 32);
    return out;
}

// Sound enhanced TU prefix scan for TUs whose fast vfs_scanner pre_def_incs was empty:
// 1. Provable no-op `#undef M` (M not starting with '_', not unix/linux, never defined in CLI/forced headers).
// 2. Provable `#if`/`#ifdef`/`#ifndef`/`#else`/`#endif` (e.g. `#ifndef __KERNEL__`, `#ifdef STATIC`).
// 3. When `exp_headers` is enabled: provably header-dead leading `#define M ...` (never referenced or pasted in
//    any header in the TU's full transitive include closure) is skipped transparently like `pr_fmt`.
// 4. Optional leading empty object-like `#define NAME` before includes (1 baseline; up to 2 when `exp_headers`),
//    kept strictly isolated in `out_pre_macro` so it NEVER matches normal PCHs and only feeds dedicated pre-define PCHs!
void scan_zero_pre_tu_prefix(
    const char* s, size_t n,
    const std::vector<int32_t>& direct,
    const std::vector<VfsFileEntry>& files,
    const std::string& paths_buf,
    const std::unordered_set<std::string>& known_def,
    const std::unordered_set<std::string>& possible_defs,
    bool has_kconfig,
    std::string& out_pre_macro,
    std::vector<int32_t>& out_incs,
    const std::unordered_set<std::string>* dead_macros = nullptr,
    bool exp_headers = false)
{
    out_pre_macro.clear();
    out_incs.clear();
    if (!s || n == 0 || direct.empty()) return;

    auto is_id = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    std::unordered_set<std::string> seen_pre_defs;
    uint32_t pre_macro_cnt = 0;
    const uint32_t max_pre_macros = exp_headers ? 2u : 1u;

    auto is_provably_undef_top = [&](const std::string& name) -> bool {
        if (name.empty() || name[0] == '_') return false;
        if (name == "unix" || name == "linux") return false;
        if (seen_pre_defs.count(name)) return false;
        return possible_defs.count(name) == 0;
    };

    struct IfFr { bool parent_active, cur_active, any_taken, all_known; };
    IfFr stk[32];
    int sp = 0;
    bool cur_active = true;
    bool at_bol = true;
    bool saw_inc = false;
    std::vector<std::pair<const char*, size_t>> inc_names;
    inc_names.reserve(16);

    size_t i = 0;
    while (i < n) {
        char c = s[i];
        if (c == '\n') { at_bol = true; i++; continue; }
        if (c == ' ' || c == '\t' || c == '\r') { i++; continue; }
        if (c == '/' && i + 1 < n && s[i + 1] == '/') {
            i += 2; while (i < n && s[i] != '\n') i++; continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') at_bol = true;
                i++;
            }
            if (i + 1 < n) i += 2;
            continue;
        }
        if (at_bol && c == '#') {
            at_bol = false;
            size_t p = i + 1;
            while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
            size_t ks = p;
            while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || s[p] == '_')) p++;
            size_t kl = p - ks;
            size_t le = p;
            while (le < n) {
                if (s[le] == '\\' && le + 1 < n && s[le + 1] == '\n') { le += 2; continue; }
                if (s[le] == '\n') break;
                le++;
            }
            bool is_if = (kl == 2 && memcmp(s + ks, "if", 2) == 0);
            bool is_ifdef = (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0);
            bool is_ifndef = (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0);
            if (is_if || is_ifdef || is_ifndef) {
                int ev = 0;
                if (cur_active) {
                    ev = eval_known_cond(s + p, le - p, is_ifdef, is_ifndef, known_def, has_kconfig);
                    if (ev == 0 && (is_ifdef || is_ifndef) && !saw_inc) {
                        size_t q = p;
                        while (q < le && (s[q] == ' ' || s[q] == '\t')) q++;
                        size_t ms = q;
                        while (q < le && is_id(s[q])) q++;
                        if (q > ms && is_provably_undef_top(std::string(s + ms, q - ms))) {
                            ev = is_ifndef ? 1 : -1;
                        }
                    }
                    if (ev == 0) break; // unknown condition in active branch -> stop conservatively!
                }
                bool taken = cur_active && (ev == 1);
                if (sp >= 32) break;
                stk[sp++] = {cur_active, taken, taken, ev != 0};
                cur_active = taken;
            } else if (kl == 4 && memcmp(s + ks, "elif", 4) == 0) {
                if (sp <= 0) break;
                auto& fr = stk[sp - 1];
                if (fr.parent_active && !fr.any_taken && fr.all_known) {
                    int ev = eval_known_cond(s + p, le - p, false, false, known_def, has_kconfig);
                    if (ev == 0) break;
                    fr.cur_active = (ev == 1);
                    if (fr.cur_active) fr.any_taken = true;
                } else {
                    fr.cur_active = false;
                }
                cur_active = fr.cur_active;
            } else if (kl == 4 && memcmp(s + ks, "else", 4) == 0) {
                if (sp <= 0) break;
                auto& fr = stk[sp - 1];
                fr.cur_active = (fr.parent_active && !fr.any_taken && fr.all_known);
                if (fr.cur_active) fr.any_taken = true;
                cur_active = fr.cur_active;
            } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                if (sp <= 0) break;
                sp--;
                cur_active = (sp > 0) ? stk[sp - 1].cur_active : true;
            } else if (cur_active) {
                if (kl == 7 && memcmp(s + ks, "include", 7) == 0) {
                    size_t q = p;
                    while (q < le && (s[q] == ' ' || s[q] == '\t')) q++;
                    if (q >= le || (s[q] != '<' && s[q] != '"')) break;
                    char close_ch = (s[q] == '<') ? '>' : '"';
                    q++;
                    size_t ns = q;
                    while (q < le && s[q] != close_ch) q++;
                    if (q >= le || s[q] != close_ch || q == ns) break;
                    inc_names.push_back({s + ns, q - ns});
                    saw_inc = true;
                } else if (kl == 6 && memcmp(s + ks, "define", 6) == 0) {
                    size_t q = p;
                    while (q < le && (s[q] == ' ' || s[q] == '\t')) q++;
                    size_t ms = q;
                    while (q < le && is_id(s[q])) q++;
                    size_t ml = q - ms;
                    if (ml == 6 && memcmp(s + ms, "pr_fmt", 6) == 0 && (q == le || s[q] == '(' || s[q] == ' ' || s[q] == '\t')) {
                        // Benign pr_fmt definition (matches vfs_scanner.cpp)
                    } else if (exp_headers && !saw_inc && out_pre_macro.empty() && sp == 0 && ml > 0 &&
                               dead_macros && dead_macros->count(std::string(s + ms, ml))) {
                        // Provably header-dead TU-local macro (never referenced or pasted in any header in TU's closure)
                        seen_pre_defs.emplace(s + ms, ml);
                    } else if (!saw_inc && pre_macro_cnt < max_pre_macros && sp == 0 && ml > 0 && (q == le || s[q] != '(')) {
                        // Check empty body (ignoring whitespace & comments) for leading feature flag #define
                        size_t r = q;
                        bool empty_body = true;
                        while (r < le) {
                            if (s[r] == ' ' || s[r] == '\t' || s[r] == '\r') { r++; continue; }
                            if (r + 1 < le && s[r] == '/' && s[r + 1] == '/') break;
                            if (r + 1 < le && s[r] == '/' && s[r + 1] == '*') {
                                r += 2;
                                while (r + 1 < le && !(s[r] == '*' && s[r + 1] == '/')) r++;
                                if (r + 1 < le) { r += 2; continue; }
                                empty_body = false; break;
                            }
                            empty_body = false; break;
                        }
                        if (!empty_body) break;
                        std::string mname(s + ms, ml);
                        if (seen_pre_defs.insert(mname).second) {
                            if (!out_pre_macro.empty()) out_pre_macro.push_back('\n');
                            out_pre_macro.append(mname);
                            pre_macro_cnt++;
                        }
                    } else {
                        break;
                    }
                } else if (kl == 5 && memcmp(s + ks, "undef", 5) == 0) {
                    size_t q = p;
                    while (q < le && (s[q] == ' ' || s[q] == '\t')) q++;
                    size_t ms = q;
                    while (q < le && is_id(s[q])) q++;
                    if (saw_inc || q == ms || !is_provably_undef_top(std::string(s + ms, q - ms))) break;
                } else {
                    break;
                }
            }
            i = (le < n) ? (le + 1) : n;
            at_bol = true;
            continue;
        }
        if (cur_active) break; // Non-directive C code in active branch -> stop prefix scan!
        at_bol = false;
        i++;
    }

    if (inc_names.empty()) { out_pre_macro.clear(); return; }
    const uint32_t nf = (uint32_t)files.size();
    out_incs.reserve(inc_names.size());
    for (const auto& un : inc_names) {
        const char* nm = un.first;
        size_t nl = un.second;
        while (nl >= 2 && nm[0] == '.' && nm[1] == '/') { nm += 2; nl -= 2; }
        while (nl >= 3 && nm[0] == '.' && nm[1] == '.' && nm[2] == '/') { nm += 3; nl -= 3; }
        if (nl == 0) continue;
        for (int32_t v : direct) {
            if (v < 0 || (uint32_t)v >= nf) continue;
            const char* vp = paths_buf.data() + files[v].path_off;
            size_t vl = files[v].path_len;
            if (vl >= nl && memcmp(vp + vl - nl, nm, nl) == 0 &&
                (vl == nl || vp[vl - nl - 1] == '/')) {
                out_incs.push_back(v);
                break;
            }
        }
    }
    if (out_incs.empty()) out_pre_macro.clear();
}

// 100%-sound per-TU transitive-closure header-dead prefix `#define` detector (active only with GPUCC_EXPERIMENTS=headers).
// A leading `#define M ...` before `#include` in TU `t` is provably header-dead iff:
//   1. M does not start with '_', is not "unix"/"linux"/"pr_fmt", and is not in `possible_defs` (CLI/forced headers).
//   2. Neither M nor any token-paste prefix/suffix (`L ##`, `## R`, or trailing-'_' identifier prefix) that could
//      synthesize M appears anywhere outside comments/strings in ANY header in TU `t`'s full transitive `file_direct_incs`
//      (+ `force_fids`) closure.
void collect_zero_pre_dead_macros(
    const std::vector<int32_t>& tu_fids,
    const std::vector<int32_t>& force_fids,
    const std::vector<VfsFileEntry>& files,
    const std::vector<HostVfsBuilder::FilePayload>& payloads,
    const std::vector<std::vector<int32_t>>& file_direct_incs,
    const std::vector<std::vector<int32_t>>& file_pre_def_incs,
    const std::unordered_set<std::string>& known_def,
    const std::unordered_set<std::string>& possible_defs,
    bool has_kconfig,
    std::vector<std::unordered_set<std::string>>& out_tu_dead)
{
    const uint32_t nf = (uint32_t)files.size();
    const uint32_t nt = (uint32_t)tu_fids.size();
    out_tu_dead.assign(nt, {});

    auto is_id0 = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    };
    auto is_id = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };

    std::vector<std::string> cand_list;
    std::unordered_map<std::string, uint32_t> cand_map;
    std::vector<std::vector<uint32_t>> tu_cands(nt);
    std::vector<uint32_t> zero_pre_tus;

    for (uint32_t t = 0; t < nt; t++) {
        int32_t tfid = tu_fids[t];
        if (tfid < 0 || (uint32_t)tfid >= nf || !file_pre_def_incs[tfid].empty()) continue;
        if ((size_t)tfid >= payloads.size() || !payloads[tfid].ptr || file_direct_incs[tfid].empty()) continue;

        const char* s = payloads[tfid].ptr;
        const size_t n = payloads[tfid].len;
        bool at_bol = true;
        int sp = 0;
        size_t i = 0;
        while (i < n) {
            char c = s[i];
            if (c == '\n') { at_bol = true; i++; continue; }
            if (c == ' ' || c == '\t' || c == '\r') { i++; continue; }
            if (c == '/' && i + 1 < n && s[i + 1] == '/') {
                i += 2; while (i < n && s[i] != '\n') i++; continue;
            }
            if (c == '/' && i + 1 < n && s[i + 1] == '*') {
                i += 2;
                while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) {
                    if (s[i] == '\n') at_bol = true;
                    i++;
                }
                if (i + 1 < n) i += 2;
                continue;
            }
            if (at_bol && c == '#') {
                at_bol = false;
                size_t p = i + 1;
                while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
                size_t ks = p;
                while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || s[p] == '_')) p++;
                size_t kl = p - ks;
                size_t le = p;
                while (le < n) {
                    if (s[le] == '\\' && le + 1 < n && s[le + 1] == '\n') { le += 2; continue; }
                    if (s[le] == '\n') break;
                    le++;
                }
                if (kl == 7 && memcmp(s + ks, "include", 7) == 0) {
                    break; // reached first #include
                } else if (kl == 2 && memcmp(s + ks, "if", 2) == 0) {
                    int ev = eval_known_cond(s + p, le - p, false, false, known_def, has_kconfig);
                    if (ev == 0) break;
                    sp++;
                } else if (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0) {
                    sp++;
                } else if (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0) {
                    sp++;
                } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                    if (sp > 0) sp--; else break;
                } else if (kl == 6 && memcmp(s + ks, "define", 6) == 0 && sp == 0) {
                    size_t q = p;
                    while (q < le && (s[q] == ' ' || s[q] == '\t')) q++;
                    size_t ms = q;
                    while (q < le && is_id(s[q])) q++;
                    if (q > ms) {
                        std::string m(s + ms, q - ms);
                        if (m[0] != '_' && m != "unix" && m != "linux" && m != "pr_fmt" &&
                            possible_defs.count(m) == 0) {
                            auto it = cand_map.find(m);
                            uint32_t idx;
                            if (it != cand_map.end()) {
                                idx = it->second;
                            } else if (cand_list.size() < 1024u) {
                                idx = (uint32_t)cand_list.size();
                                cand_list.push_back(m);
                                cand_map.emplace(std::move(m), idx);
                            } else {
                                idx = UINT32_MAX;
                            }
                            if (idx != UINT32_MAX) tu_cands[t].push_back(idx);
                        }
                    }
                } else if (kl == 5 && memcmp(s + ks, "undef", 5) == 0) {
                    // continue
                } else if (kl == 4 && (memcmp(s + ks, "else", 4) == 0 || memcmp(s + ks, "elif", 4) == 0)) {
                    // continue
                } else {
                    break;
                }
                i = (le < n) ? (le + 1) : n;
                at_bol = true;
                continue;
            }
            if (sp == 0) break;
            at_bol = false;
            i++;
        }
        if (!tu_cands[t].empty()) zero_pre_tus.push_back(t);
    }

    if (cand_list.empty() || zero_pre_tus.empty()) return;

    // Identify union of all headers reachable from any zero_pre TU (or force_fids) via FULL file_direct_incs
    std::vector<uint8_t> scan_hdr(nf, 0);
    {
        std::vector<int32_t> stk = force_fids;
        for (uint32_t t : zero_pre_tus) {
            for (int32_t v : file_direct_incs[tu_fids[t]]) stk.push_back(v);
        }
        while (!stk.empty()) {
            int32_t u = stk.back(); stk.pop_back();
            if (u < 0 || (uint32_t)u >= nf || scan_hdr[u]) continue;
            scan_hdr[u] = 1;
            for (int32_t v : file_direct_incs[u]) {
                if (v >= 0 && (uint32_t)v < nf && !scan_hdr[v]) stk.push_back(v);
            }
        }
    }

    const uint32_t CW = ((uint32_t)cand_list.size() + 63u) / 64u;
    std::vector<uint64_t> file_mentions((size_t)nf * CW, 0ULL);

    global_vfs_pool().parallel_for(nf, [&](size_t h) {
        if (!scan_hdr[h] || h >= payloads.size() || !payloads[h].ptr) return;
        const char* s = payloads[h].ptr;
        const size_t n = payloads[h].len;
        uint64_t* dst = file_mentions.data() + h * CW;

        auto mark_prefix = [&](const char* p, size_t len) {
            for (size_t ci = 0; ci < cand_list.size(); ci++) {
                if (cand_list[ci].size() > len && memcmp(cand_list[ci].data(), p, len) == 0) {
                    dst[ci >> 6] |= (1ULL << (ci & 63u));
                }
            }
        };
        auto mark_suffix = [&](const char* p, size_t len) {
            for (size_t ci = 0; ci < cand_list.size(); ci++) {
                size_t cl = cand_list[ci].size();
                if (cl > len && memcmp(cand_list[ci].data() + cl - len, p, len) == 0) {
                    dst[ci >> 6] |= (1ULL << (ci & 63u));
                }
            }
        };

        bool at_bol = true;
        bool in_define = false;
        std::vector<std::string_view> def_params;
        def_params.reserve(16);
        auto is_param = [&](const char* p, size_t len) -> bool {
            for (auto sv : def_params) {
                if (sv.size() == len && memcmp(sv.data(), p, len) == 0) return true;
            }
            return false;
        };

        size_t i = 0;
        while (i < n) {
            char c = s[i];
            if (c == '\\' && i + 1 < n && s[i + 1] == '\n') { i += 2; continue; }
            if (c == '\n') { at_bol = true; in_define = false; def_params.clear(); i++; continue; }
            if (c == ' ' || c == '\t' || c == '\r') { i++; continue; }
            if (c == '/' && i + 1 < n && s[i + 1] == '/') {
                i += 2; while (i < n && s[i] != '\n') i++; continue;
            }
            if (c == '/' && i + 1 < n && s[i + 1] == '*') {
                i += 2;
                while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) {
                    if (s[i] == '\n') { at_bol = true; in_define = false; def_params.clear(); }
                    i++;
                }
                if (i + 1 < n) i += 2;
                continue;
            }
            if (c == '"' || c == '\'') {
                at_bol = false;
                char q = c; i++;
                while (i < n && s[i] != q && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < n) i += 2; else i++;
                }
                if (i < n && s[i] == q) i++;
                continue;
            }
            if (at_bol && c == '#') {
                at_bol = false;
                size_t p = i + 1;
                while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
                size_t ks = p;
                while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || s[p] == '_')) p++;
                if (p - ks == 6 && memcmp(s + ks, "define", 6) == 0) {
                    in_define = true;
                    def_params.clear();
                    while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
                    size_t ms = p;
                    while (p < n && is_id(s[p])) p++;
                    if (p > ms) {
                        auto it = cand_map.find(std::string(s + ms, p - ms));
                        if (it != cand_map.end()) {
                            dst[it->second >> 6] |= (1ULL << (it->second & 63u));
                        }
                    }
                    // Parse macro parameter list if immediately followed by '('
                    if (p < n && s[p] == '(') {
                        p++;
                        while (p < n && s[p] != ')' && s[p] != '\n') {
                            if (s[p] == '\\' && p + 1 < n && s[p + 1] == '\n') { p += 2; continue; }
                            if (is_id0(s[p])) {
                                size_t ps = p++;
                                while (p < n && is_id(s[p])) p++;
                                def_params.emplace_back(s + ps, p - ps);
                            } else {
                                p++;
                            }
                        }
                        if (p < n && s[p] == ')') p++;
                    }
                    i = p;
                    continue;
                }
                i = p;
                continue;
            }
            at_bol = false;
            if (is_id0(c)) {
                size_t st = i;
                i++;
                while (i < n && is_id(s[i])) i++;
                size_t len = i - st;
                auto it = cand_map.find(std::string(s + st, len));
                if (it != cand_map.end()) {
                    dst[it->second >> 6] |= (1ULL << (it->second & 63u));
                }
                if (len >= 3 && s[i - 1] == '_') {
                    mark_prefix(s + st, len);
                }
                // Check maximal token-paste chain `t0 ## t1 ## ... ## tk` inside #define body
                if (in_define) {
                    size_t k = i;
                    while (k < n && (s[k] == ' ' || s[k] == '\t')) k++;
                    if (k + 1 < n && s[k] == '#' && s[k + 1] == '#') {
                        bool first_is_param = is_param(s + st, len);
                        if (!first_is_param && len >= 2) {
                            mark_prefix(s + st, len);
                        }
                        // Walk rest of paste chain; if first was a param, last non-param literal is a suffix!
                        size_t last_st = st, last_len = len;
                        while (k + 1 < n && s[k] == '#' && s[k + 1] == '#') {
                            k += 2;
                            while (k < n && (s[k] == ' ' || s[k] == '\t')) k++;
                            if (k < n && is_id0(s[k])) {
                                size_t rs = k++;
                                while (k < n && is_id(s[k])) k++;
                                size_t rlen = k - rs;
                                auto rit = cand_map.find(std::string(s + rs, rlen));
                                if (rit != cand_map.end()) {
                                    dst[rit->second >> 6] |= (1ULL << (rit->second & 63u));
                                }
                                if (rlen >= 3 && s[k - 1] == '_') mark_prefix(s + rs, rlen);
                                last_st = rs;
                                last_len = rlen;
                                while (k < n && (s[k] == ' ' || s[k] == '\t')) k++;
                            } else {
                                last_len = 0;
                                break;
                            }
                        }
                        if (first_is_param && last_len >= 2 && !is_param(s + last_st, last_len)) {
                            mark_suffix(s + last_st, last_len);
                        }
                        i = k;
                    }
                }
                continue;
            }
            i++;
        }
    }, 16);

    // Compute per-TU transitive header mentions over FULL file_direct_incs (+ force_fids)
    std::vector<uint8_t> vis(nf, 0);
    std::vector<int32_t> vis_list;
    vis_list.reserve(1024);
    std::vector<int32_t> stk;
    stk.reserve(1024);
    std::vector<uint64_t> tu_ment(CW, 0ULL);

    for (uint32_t t : zero_pre_tus) {
        std::fill(tu_ment.begin(), tu_ment.end(), 0ULL);
        stk.clear();
        for (int32_t v : force_fids) stk.push_back(v);
        for (int32_t v : file_direct_incs[tu_fids[t]]) stk.push_back(v);
        while (!stk.empty()) {
            int32_t u = stk.back(); stk.pop_back();
            if (u < 0 || (uint32_t)u >= nf || vis[u]) continue;
            vis[u] = 1;
            vis_list.push_back(u);
            const uint64_t* fm = file_mentions.data() + (size_t)u * CW;
            for (uint32_t w = 0; w < CW; w++) tu_ment[w] |= fm[w];
            for (int32_t v : file_direct_incs[u]) {
                if (v >= 0 && (uint32_t)v < nf && !vis[v]) stk.push_back(v);
            }
        }
        for (int32_t u : vis_list) vis[u] = 0;
        vis_list.clear();

        for (uint32_t ci : tu_cands[t]) {
            if (!(tu_ment[ci >> 6] & (1ULL << (ci & 63u)))) {
                out_tu_dead[t].insert(cand_list[ci]);
            }
        }
    }
}

// Extract leading pure-guarded `#include`s from a Linux tracepoint header (`#if !defined(G) || defined(TRACE_HEADER_MULTI_READ)`
// followed immediately by `#define G` and `#include` lines before any other directive or C code), verifying that `G`
// never appears in any unwrapped header's transitive closure.
std::vector<int32_t> extract_tracepoint_leading_incs(
    int32_t hfid,
    const std::vector<VfsFileEntry>& files,
    const std::vector<HostVfsBuilder::FilePayload>& payloads,
    const std::string& paths_buf,
    const std::vector<std::vector<int32_t>>& file_direct_incs)
{
    std::vector<int32_t> out;
    const uint32_t nf = (uint32_t)files.size();
    if (hfid < 0 || (uint32_t)hfid >= nf || files[hfid].guard_hash != 0) return out;
    if ((size_t)hfid >= payloads.size() || !payloads[hfid].ptr) return out;
    const char* s = payloads[hfid].ptr;
    const size_t n = payloads[hfid].len;
    const auto& direct = file_direct_incs[hfid];
    if (direct.empty()) return out;

    auto is_id = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };

    int stage = 0; // 0 = expect #if !defined(G)||defined(TRACE_HEADER_MULTI_READ), 1 = expect #define G, 2 = collect #include
    std::string guard_name;
    std::vector<std::pair<const char*, size_t>> inc_names;
    bool at_bol = true;
    size_t i = 0;
    while (i < n) {
        char c = s[i];
        if (c == '\n') { at_bol = true; i++; continue; }
        if (c == ' ' || c == '\t' || c == '\r') { i++; continue; }
        if (c == '/' && i + 1 < n && s[i + 1] == '/') {
            i += 2; while (i < n && s[i] != '\n') i++; continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') at_bol = true;
                i++;
            }
            if (i + 1 < n) i += 2;
            continue;
        }
        if (!at_bol || c != '#') break;
        at_bol = false;
        size_t p = i + 1;
        while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
        size_t ks = p;
        while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || s[p] == '_')) p++;
        size_t kl = p - ks;
        size_t le = p;
        while (le < n) {
            if (s[le] == '\\' && le + 1 < n && s[le + 1] == '\n') { le += 2; continue; }
            if (s[le] == '\n') break;
            le++;
        }
        if (stage == 0) {
            if (!(kl == 2 && memcmp(s + ks, "if", 2) == 0)) break;
            std::string_view sv(s + p, le - p);
            size_t nd = sv.find("!defined(");
            if (nd == std::string_view::npos || sv.find("TRACE_HEADER_MULTI_READ") == std::string_view::npos) break;
            size_t gs = nd + 9;
            while (gs < sv.size() && (sv[gs] == ' ' || sv[gs] == '\t')) gs++;
            size_t ge = gs;
            while (ge < sv.size() && is_id(sv[ge])) ge++;
            if (ge == gs) break;
            guard_name.assign(sv.data() + gs, ge - gs);
            stage = 1;
        } else if (stage == 1) {
            if (!(kl == 6 && memcmp(s + ks, "define", 6) == 0)) break;
            size_t q = p;
            while (q < le && (s[q] == ' ' || s[q] == '\t')) q++;
            size_t ms = q;
            while (q < le && is_id(s[q])) q++;
            if (q - ms != guard_name.size() || memcmp(s + ms, guard_name.data(), guard_name.size()) != 0) break;
            stage = 2;
        } else {
            if (!(kl == 7 && memcmp(s + ks, "include", 7) == 0)) break;
            size_t q = p;
            while (q < le && (s[q] == ' ' || s[q] == '\t')) q++;
            if (q >= le || (s[q] != '<' && s[q] != '"')) break;
            char close_ch = (s[q] == '<') ? '>' : '"';
            q++;
            size_t ns = q;
            while (q < le && s[q] != close_ch) q++;
            if (q >= le || s[q] != close_ch || q == ns) break;
            inc_names.push_back({s + ns, q - ns});
        }
        i = (le < n) ? (le + 1) : n;
        at_bol = true;
    }

    if (inc_names.empty() || guard_name.empty()) return out;
    for (const auto& un : inc_names) {
        const char* nm = un.first;
        size_t nl = un.second;
        while (nl >= 2 && nm[0] == '.' && nm[1] == '/') { nm += 2; nl -= 2; }
        while (nl >= 3 && nm[0] == '.' && nm[1] == '.' && nm[2] == '/') { nm += 3; nl -= 3; }
        if (nl == 0) break;
        int32_t found = -1;
        for (int32_t v : direct) {
            if (v < 0 || (uint32_t)v >= nf) continue;
            const char* vp = paths_buf.data() + files[v].path_off;
            size_t vl = files[v].path_len;
            if (vl >= nl && memcmp(vp + vl - nl, nm, nl) == 0 &&
                (vl == nl || vp[vl - nl - 1] == '/')) {
                found = v;
                break;
            }
        }
        if (found < 0 || files[found].guard_hash == 0) break; // stop at first unguarded header!
        out.push_back(found);
    }
    if (out.empty()) return out;

    // Verify tracepoint guard_name does NOT appear in any unwrapped header's transitive closure
    std::vector<uint8_t> vis(nf, 0);
    std::vector<int32_t> stk = out;
    while (!stk.empty()) {
        int32_t u = stk.back(); stk.pop_back();
        if (u < 0 || (uint32_t)u >= nf || vis[u]) continue;
        vis[u] = 1;
        if ((size_t)u < payloads.size() && payloads[u].ptr && payloads[u].len >= guard_name.size()) {
            std::string_view sv(payloads[u].ptr, payloads[u].len);
            if (sv.find(guard_name) != std::string_view::npos) {
                out.clear();
                return out;
            }
        }
        for (int32_t v : file_direct_incs[u]) {
            if (v >= 0 && (uint32_t)v < nf && !vis[v]) stk.push_back(v);
        }
    }
    return out;
}

} // namespace

// Ultra-Fast Parallel Memoized Strict-Subset Subsystem-Aware Composite Multi-PCH Discovery (<5ms)
void HostVfsBuilder::plan_multi_pch(
    const std::vector<int32_t>& tu_fids,
    const std::vector<int32_t>& force_fids,
    uint32_t max_pchs,
    MultiPchPlan& plan)
{
    plan.anchor_fids.clear();
    plan.anchor_groups.clear();
    plan.synth_fids.clear();
    plan.tu_pch_id.assign(tu_fids.size(), -1);
    if (max_pchs == 0 || tu_fids.size() < 16 || files.empty()) return;

    const uint32_t nf = (uint32_t)files.size();
    const uint32_t nt = (uint32_t)tu_fids.size();
    const uint32_t W = (nf + 63u) / 64u;
    std::unordered_set<std::string> known_def, possible_defs;
    known_def.reserve(4096);
    possible_defs.reserve(8192);
    collect_known_forced_macros(predefs, files, payloads, file_direct_incs, force_fids, known_def, &possible_defs);
    const bool has_kconfig = known_def.count("CONFIG_64BIT") || known_def.count("CONFIG_X86_64") ||
                             known_def.count("CONFIG_X86") || !force_fids.empty();

    std::vector<std::vector<int32_t>> uncond_edges =
        build_uncond_inc_edges(files, payloads, paths_buf, file_direct_incs, known_def, has_kconfig);
    PchPlannerCtx ctx{files, uncond_edges, nf, nt, W};
    const PchTune tune = get_pch_tune();

    std::vector<uint64_t> forced_bs(W, 0);
    ctx.compute_closure(force_fids, forced_bs.data());

    const bool exp_headers = gpucc_exp_headers_enabled();
    std::vector<std::unordered_set<std::string>> tu_dead_macros;
    if (exp_headers) {
        collect_zero_pre_dead_macros(tu_fids, force_fids, files, payloads, file_direct_incs, file_pre_def_incs,
                                     known_def, possible_defs, has_kconfig, tu_dead_macros);
    }

    // Recover sound pre-def includes (and isolated pre-define groups) for zero_pre TUs
    struct PreDefTu { uint32_t tu; std::vector<int32_t> incs; };
    std::unordered_map<std::string, std::vector<PreDefTu>> predef_groups;
    std::vector<std::vector<int32_t>> recovered_pre_incs(nt);
    for (uint32_t t = 0; t < nt; t++) {
        int32_t tfid = tu_fids[t];
        if (!file_pre_def_incs[tfid].empty()) continue;
        if (tfid < 0 || (size_t)tfid >= payloads.size() || !payloads[tfid].ptr) continue;
        std::string pm;
        std::vector<int32_t> incs;
        const std::unordered_set<std::string>* dm = exp_headers ? &tu_dead_macros[t] : nullptr;
        scan_zero_pre_tu_prefix(payloads[tfid].ptr, payloads[tfid].len, file_direct_incs[tfid],
                                files, paths_buf, known_def, possible_defs, has_kconfig, pm, incs, dm, exp_headers);
        if (incs.empty()) continue;
        if (pm.empty()) {
            recovered_pre_incs[t] = std::move(incs);
        } else {
            predef_groups[pm].push_back({t, std::move(incs)});
        }
    }

    std::vector<uint32_t> direct_freq(nf, 0);
    std::vector<uint64_t> direct_pos_sum(nf, 0);
    std::vector<int32_t> uniq_hdr_slot(nf, -1);
    std::vector<int32_t> uniq_hdrs;
    uniq_hdrs.reserve(1024);
    auto get_tu_pre_incs = [&](uint32_t t) -> const std::vector<int32_t>& {
        const auto& base = file_pre_def_incs[tu_fids[t]];
        return base.empty() ? recovered_pre_incs[t] : base;
    };
    for (uint32_t t = 0; t < nt; t++) {
        const auto& pin = get_tu_pre_incs(t);
        for (size_t pos = 0; pos < pin.size(); pos++) {
            int32_t h = pin[pos];
            if (h >= 0 && (uint32_t)h < nf) {
                direct_pos_sum[h] += (uint64_t)pos;
                if (direct_freq[h]++ == 0) {
                    uniq_hdr_slot[h] = (int32_t)uniq_hdrs.size();
                    uniq_hdrs.push_back(h);
                }
            }
        }
    }

    const size_t nh = uniq_hdrs.size();
    std::vector<uint64_t> hdr_closures(nh * W, 0);
    global_vfs_pool().parallel_for(nh, [&](size_t idx) {
        int32_t h = uniq_hdrs[idx];
        uint64_t* bs = hdr_closures.data() + idx * W;
        ctx.compute_closure({h}, bs);
        for (uint32_t w = 0; w < W; w++) bs[w] &= ~forced_bs[w];
    }, 8);

    std::vector<uint64_t> tu_pre_bs((size_t)nt * W, 0);
    global_vfs_pool().parallel_for(nt, [&](size_t t) {
        uint64_t* dst = tu_pre_bs.data() + t * W;
        for (int32_t h : get_tu_pre_incs((uint32_t)t)) {
            if (h >= 0 && (uint32_t)h < nf) {
                int32_t sl = uniq_hdr_slot[h];
                if (sl >= 0) {
                    const uint64_t* src = hdr_closures.data() + (size_t)sl * W;
                    for (uint32_t w = 0; w < W; w++) dst[w] |= src[w];
                }
            }
        }
    }, 64);

    std::vector<PchCand> cands = select_pch_candidates(
        ctx, direct_freq, direct_pos_sum, uniq_hdr_slot, forced_bs, hdr_closures, tu_pre_bs, !force_fids.empty());

    const bool allow_composite = (getenv("GPUCC_NO_COMP_PCH") == nullptr);
    const uint64_t min_pch_gain = (nt >= 256) ? (2ULL * 1024 * 1024) : (1ULL * 1024 * 1024);

    // Prepare qualifying isolated pre-define PCHs (both multi-TU groups like EXPORT_ACPI_INTERFACES/PREBOOT
    // AND critical-path single-TU header monsters like init/main.c -DDEBUG & cpu/common.c -DUSE_EARLY_PGTABLE_L5!)
    struct PlannedPreDefPch {
        std::string macro;
        std::vector<int32_t> anchors;
        std::vector<uint32_t> owners;
        uint64_t bytes = 0;
        uint64_t gain = 0;
        uint64_t rank_score = 0;
    };
    std::vector<PlannedPreDefPch> predef_pchs;
    if (allow_composite && !predef_groups.empty() && max_pchs > 4) {
        std::vector<std::string> keys;
        keys.reserve(predef_groups.size());
        for (const auto& kv : predef_groups) {
            if (!kv.second.empty()) keys.push_back(kv.first);
        }
        std::sort(keys.begin(), keys.end());
        std::vector<PlannedPreDefPch> cand_pp;
        for (const auto& mk : keys) {
            const auto& grp = predef_groups[mk];
            std::vector<uint64_t> common_bs(W, ~0ULL), tmp_bs(W, 0);
            std::unordered_map<int32_t, uint32_t> hfreq;
            for (const auto& ptu : grp) {
                ctx.compute_closure(ptu.incs, tmp_bs.data());
                for (uint32_t w = 0; w < W; w++) common_bs[w] &= (tmp_bs[w] & ~forced_bs[w]);
                for (int32_t h : ptu.incs) {
                    if (h >= 0 && (uint32_t)h < nf && files[h].guard_hash != 0) hfreq[h]++;
                }
            }
            std::vector<int32_t> common_hdrs;
            for (const auto& kv : hfreq) {
                if (kv.second == grp.size()) common_hdrs.push_back(kv.first);
            }
            uint64_t group_cov_bytes = 0;
            if (!common_hdrs.empty()) {
                // Preserve first-TU include order; allow up to 96 anchors so kitchen-sink TUs (e.g. init/main.c 97 hdrs) absorb fully!
                std::vector<int32_t> ordered_hdrs;
                std::vector<uint64_t> cov_bs(W, 0);
                uint64_t cov_bytes = 0;
                for (int32_t h : grp[0].incs) {
                    if (h < 0 || (uint32_t)h >= nf || files[h].guard_hash == 0) continue;
                    if (hfreq[h] != grp.size()) continue;
                    if (cov_bs[(uint32_t)h >> 6] & (1ULL << ((uint32_t)h & 63u))) continue;
                    ctx.compute_closure({h}, tmp_bs.data());
                    for (uint32_t w = 0; w < W; w++) tmp_bs[w] &= ~forced_bs[w];
                    if (!ctx.is_subset(tmp_bs.data(), common_bs.data())) continue;
                    uint64_t add_b = ctx.delta_bytes(tmp_bs.data(), cov_bs.data());
                    if (add_b >= 2048ULL && cov_bytes + add_b <= tune.max_bytes && ordered_hdrs.size() < 96u) {
                        for (uint32_t w = 0; w < W; w++) cov_bs[w] |= tmp_bs[w];
                        cov_bytes += add_b;
                        ordered_hdrs.push_back(h);
                    }
                }
                uint64_t gain = cov_bytes * (uint64_t)grp.size();
                // Weight single-TU critical-path tails (cov_bytes >= 512KB) heavily because Decl 3A is critical-path bounded!
                if (!ordered_hdrs.empty() && (gain >= min_pch_gain || cov_bytes >= 512ULL * 1024ULL)) {
                    group_cov_bytes = cov_bytes;
                    PlannedPreDefPch pp;
                    pp.macro = mk;
                    pp.anchors = std::move(ordered_hdrs);
                    pp.bytes = cov_bytes;
                    pp.gain = gain;
                    pp.rank_score = std::max<uint64_t>(gain, cov_bytes * 4u);
                    for (const auto& ptu : grp) pp.owners.push_back(ptu.tu);
                    cand_pp.push_back(std::move(pp));
                }
            }

            // When `exp_headers` is enabled, unwrap leading pure-guarded includes inside unguarded tracepoint headers
            // (e.g. amd-pstate-trace.h -> linux/cpufreq.h + linux/tracepoint.h + linux/trace_events.h) and allow
            // critical-path single-TU outlier predef PCHs when the multi-TU intersection was empty/small!
            if (exp_headers && grp.size() > 1) {
                for (const auto& ptu : grp) {
                    std::vector<int32_t> safe_prefix;
                    for (int32_t h : ptu.incs) {
                        if (h < 0 || (uint32_t)h >= nf) break;
                        if (files[h].guard_hash != 0) {
                            safe_prefix.push_back(h);
                        } else {
                            auto unwrapped = extract_tracepoint_leading_incs(
                                h, files, payloads, paths_buf, file_direct_incs);
                            for (int32_t uh : unwrapped) safe_prefix.push_back(uh);
                            break; // NEVER hoist any include past an unguarded header!
                        }
                    }
                    if (safe_prefix.empty()) continue;
                    std::vector<int32_t> ordered_hdrs;
                    std::vector<uint64_t> cov_bs(W, 0);
                    uint64_t cov_bytes = 0;
                    for (int32_t h : safe_prefix) {
                        if (cov_bs[(uint32_t)h >> 6] & (1ULL << ((uint32_t)h & 63u))) continue;
                        ctx.compute_closure({h}, tmp_bs.data());
                        for (uint32_t w = 0; w < W; w++) tmp_bs[w] &= ~forced_bs[w];
                        uint64_t add_b = ctx.delta_bytes(tmp_bs.data(), cov_bs.data());
                        if (add_b >= 2048ULL && cov_bytes + add_b <= tune.max_bytes && ordered_hdrs.size() < 96u) {
                            for (uint32_t w = 0; w < W; w++) cov_bs[w] |= tmp_bs[w];
                            cov_bytes += add_b;
                            ordered_hdrs.push_back(h);
                        }
                    }
                    if (!ordered_hdrs.empty() && cov_bytes >= 2048ULL * 1024ULL &&
                        cov_bytes >= group_cov_bytes + 512ULL * 1024ULL) {
                        PlannedPreDefPch pp;
                        pp.macro = mk;
                        pp.anchors = std::move(ordered_hdrs);
                        pp.bytes = cov_bytes;
                        pp.gain = cov_bytes;
                        pp.rank_score = cov_bytes * 4u;
                        pp.owners.push_back(ptu.tu);
                        cand_pp.push_back(std::move(pp));
                    }
                }
            }
        }
        std::stable_sort(cand_pp.begin(), cand_pp.end(), [](const PlannedPreDefPch& a, const PlannedPreDefPch& b) {
            return a.rank_score > b.rank_score;
        });
        size_t max_pp = exp_headers ? ((max_pchs >= 48u) ? 10u : ((max_pchs >= 32u) ? 8u : 4u))
                                    : ((max_pchs >= 32u) ? 8u : 4u);
        if (cand_pp.size() > max_pp) cand_pp.resize(max_pp);
        predef_pchs = std::move(cand_pp);
    }

    const uint32_t tail_reserve = (allow_composite && nt >= 400u && max_pchs >= 28u) ? 8u : 0u;
    const uint32_t avail_after_pp = (max_pchs > predef_pchs.size()) ? (max_pchs - (uint32_t)predef_pchs.size()) : 0u;
    const uint32_t normal_max_pchs = (avail_after_pp > tail_reserve) ? (avail_after_pp - tail_reserve) : avail_after_pp;

    std::vector<uint64_t> tu_saved(nt, 0);
    std::vector<bool> used_seed(cands.size(), false);
    std::vector<uint64_t> cand_gains(cands.size(), 0);
    std::vector<uint64_t> comp_bs(W, 0);

    std::vector<std::vector<uint64_t>> pch_bs_list;
    std::vector<uint64_t>              pch_bytes_list;
    std::vector<uint64_t>              pch_gain_list;
    pch_bs_list.reserve(normal_max_pchs);
    pch_bytes_list.reserve(normal_max_pchs);
    pch_gain_list.reserve(normal_max_pchs);

    for (uint32_t k = 0; k < normal_max_pchs; k++) {
        // 1. Evaluate all single-header seeds in parallel
        global_vfs_pool().parallel_for(cands.size(), [&](size_t ci) {
            if (used_seed[ci]) { cand_gains[ci] = 0; return; }
            uint64_t gain = 0;
            uint64_t cb = cands[ci].cbytes;
            if (cb > tune.max_bytes) { cand_gains[ci] = 0; return; }
            const uint64_t* cbs = cands[ci].bs;
            uint32_t aw = (uint32_t)cands[ci].fid >> 6;
            uint64_t am = 1ULL << ((uint32_t)cands[ci].fid & 63u);
            for (uint32_t t = 0; t < nt; t++) {
                if (cb <= tu_saved[t]) continue;
                const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                if (!(tbs[aw] & am)) continue;
                if (ctx.is_subset(cbs, tbs)) gain += (cb - tu_saved[t]);
            }
            cand_gains[ci] = gain;
        }, 8);

        int best_ci = -1;
        int best_base_p = -1;
        uint64_t best_gain = 0;
        for (size_t ci = 0; ci < cands.size(); ci++) {
            if (!used_seed[ci] && cand_gains[ci] > best_gain) {
                best_gain = cand_gains[ci];
                best_ci = (int)ci;
            }
        }

        // 2. Hierarchical Existing-PCH Extension
        if (allow_composite && !pch_bs_list.empty()) {
            evaluate_pch_extensions(ctx, tune, cands, tu_pre_bs, tu_saved, plan, pch_bs_list, pch_bytes_list,
                                    best_ci, best_base_p, best_gain);
        }

        if (best_ci < 0 || best_gain < min_pch_gain) break;

        // 3. Initialize composite PCH k
        std::vector<int32_t> comp_fids;
        uint64_t comp_bytes = 0;
        if (best_base_p >= 0) {
            comp_fids = plan.anchor_groups[(size_t)best_base_p];
            comp_fids.push_back(cands[best_ci].fid);
            memcpy(comp_bs.data(), pch_bs_list[(size_t)best_base_p].data(), sizeof(uint64_t) * W);
            uint64_t add_b = ctx.delta_bytes(cands[best_ci].bs, comp_bs.data());
            for (uint32_t w = 0; w < W; w++) comp_bs[w] |= cands[best_ci].bs[w];
            comp_bytes = pch_bytes_list[(size_t)best_base_p] + add_b;
        } else {
            comp_fids.push_back(cands[best_ci].fid);
            memcpy(comp_bs.data(), cands[best_ci].bs, sizeof(uint64_t) * W);
            comp_bytes = cands[best_ci].cbytes;
        }

        std::vector<uint32_t> match_tus;
        match_tus.reserve(nt);
        for (uint32_t t = 0; t < nt; t++) {
            if (comp_bytes <= tu_saved[t]) continue;
            const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
            bool ok = true;
            for (int32_t hf : comp_fids) {
                if (!(tbs[(uint32_t)hf >> 6] & (1ULL << ((uint32_t)hf & 63u)))) { ok = false; break; }
            }
            if (ok && ctx.is_subset(comp_bs.data(), tbs)) match_tus.push_back(t);
        }
        uint64_t comp_gain = 0;
        for (uint32_t t : match_tus) comp_gain += (comp_bytes - tu_saved[t]);

        // 4. Greedily augment with additional pure-guarded headers
        if (allow_composite && match_tus.size() >= 4) {
            augment_composite_pch(ctx, tune, cands, tu_pre_bs, tu_saved, cand_gains,
                                  comp_fids, comp_bs, comp_bytes, comp_gain, match_tus);
        }

        if (best_base_p < 0 && comp_fids.size() == 1) used_seed[best_ci] = true;

        int8_t pid = (int8_t)plan.anchor_fids.size();
        plan.anchor_fids.push_back(comp_fids[0]);
        plan.anchor_groups.push_back(comp_fids);
        pch_bs_list.push_back(comp_bs);
        pch_bytes_list.push_back(comp_bytes);
        pch_gain_list.push_back(comp_gain);

        for (uint32_t t : match_tus) {
            if (comp_bytes <= tu_saved[t]) continue;
            tu_saved[t] = comp_bytes;
            plan.tu_pch_id[t] = pid;
        }
    }

    // 5. Post-Assignment Free Common-Intersection Enrichment + Dead-PCH Pruning!
    // Every TU assigned to PCH p unconditionally includes ALL headers in AND_{t in owners[p]} tu_pre_bs[t],
    // so absorbing those guarded headers into PCH p loses ZERO TUs and is 100% sound!
    uint32_t raw_np = (uint32_t)plan.anchor_groups.size();
    std::vector<std::vector<uint32_t>> final_owners(raw_np);
    for (uint32_t t = 0; t < nt; t++) {
        int8_t pid = plan.tu_pch_id[t];
        if (pid >= 0 && (uint32_t)pid < raw_np) final_owners[(uint32_t)pid].push_back(t);
    }

    if (allow_composite && raw_np > 0) {
        global_vfs_pool().parallel_for(raw_np, [&](size_t pi) {
            const auto& own = final_owners[pi];
            if (own.empty()) return;
            std::vector<uint64_t> common_bs(W);
            memcpy(common_bs.data(), tu_pre_bs.data() + (size_t)own[0] * W, sizeof(uint64_t) * W);
            for (size_t oi = 1; oi < own.size(); oi++) {
                const uint64_t* tbs = tu_pre_bs.data() + (size_t)own[oi] * W;
                for (uint32_t w = 0; w < W; w++) common_bs[w] &= tbs[w];
            }
            auto& fids = plan.anchor_groups[pi];
            auto& pbs  = pch_bs_list[pi];
            uint64_t& pbytes = pch_bytes_list[pi];
            while (fids.size() < 48u && pbytes + 4096ULL <= tune.max_bytes) {
                int best_c = -1;
                uint64_t best_add = 0;
                for (size_t ci = 0; ci < cands.size(); ci++) {
                    int32_t hf = cands[ci].fid;
                    uint32_t aw = (uint32_t)hf >> 6;
                    uint64_t am = 1ULL << ((uint32_t)hf & 63u);
                    if (pbs[aw] & am) continue;
                    if (!(common_bs[aw] & am)) continue;
                    if (!ctx.is_subset(cands[ci].bs, common_bs.data())) continue;
                    uint64_t add_b = ctx.delta_bytes(cands[ci].bs, pbs.data());
                    if (add_b >= 4096ULL && pbytes + add_b <= tune.max_bytes && add_b > best_add) {
                        best_add = add_b;
                        best_c = (int)ci;
                    }
                }
                if (best_c < 0) break;
                for (uint32_t w = 0; w < W; w++) pbs[w] |= cands[best_c].bs[w];
                pbytes += best_add;
                pch_gain_list[pi] += best_add * (uint64_t)own.size();
                fids.push_back(cands[best_c].fid);
            }
        }, 1);
        for (uint32_t p = 0; p < raw_np; p++) {
            for (uint32_t t : final_owners[p]) tu_saved[t] = pch_bytes_list[p];
        }
    }

    // 6. Critical-Path Tail-Shaving PCHs!
    // Decl 3A wall time is bounded by max_t(unabsorbed header tokens of TU t), NOT just mean tokens!
    // Spend remaining spare PCH slots shaving the worst kitchen-sink outlier TUs (rem_pre >= 640 KB).
    if (allow_composite && avail_after_pp > 0u) {
        std::vector<uint64_t> tu_tot_pre(nt, 0);
        for (uint32_t t = 0; t < nt; t++) {
            tu_tot_pre[t] = ctx.bitset_bytes(tu_pre_bs.data() + (size_t)t * W);
        }
        while (plan.anchor_groups.size() < avail_after_pp) {
            int worst_t = -1;
            uint64_t worst_rem = 0;
            for (uint32_t t = 0; t < nt; t++) {
                if (get_tu_pre_incs(t).empty()) continue;
                uint64_t rem = (tu_tot_pre[t] > tu_saved[t]) ? (tu_tot_pre[t] - tu_saved[t]) : 0ULL;
                if (rem > worst_rem) {
                    worst_rem = rem;
                    worst_t = (int)t;
                }
            }
            if (worst_t < 0 || worst_rem < 640ULL * 1024ULL) break;

            const uint32_t wt = (uint32_t)worst_t;
            const uint64_t* wt_bs = tu_pre_bs.data() + (size_t)wt * W;
            std::vector<int32_t> tail_fids;
            std::vector<uint64_t> tail_bs(W, 0);
            uint64_t tail_bytes = 0;

            // Walk wt's exact pre-define #include order from scratch (which is a strict superset
            // of any base PCH assigned to wt and preserves wt's exact native header ordering!).
            for (int32_t h : get_tu_pre_incs(wt)) {
                if (h < 0 || (uint32_t)h >= nf || files[h].guard_hash == 0) continue;
                if (tail_bs[(uint32_t)h >> 6] & (1ULL << ((uint32_t)h & 63u))) continue;
                int32_t sl = uniq_hdr_slot[h];
                if (sl < 0) continue;
                const uint64_t* hbs = hdr_closures.data() + (size_t)sl * W;
                if (!ctx.is_subset(hbs, wt_bs)) continue;
                uint64_t add_b = ctx.delta_bytes(hbs, tail_bs.data());
                if (add_b >= 2048ULL && tail_bytes + add_b <= tune.max_bytes && tail_fids.size() < 96u) {
                    for (uint32_t w = 0; w < W; w++) tail_bs[w] |= hbs[w];
                    tail_bytes += add_b;
                    tail_fids.push_back(h);
                }
            }
            if (tail_fids.empty() || tail_bytes <= tu_saved[wt] + 256ULL * 1024ULL) {
                // Prevent re-picking wt if its remaining unabsorbed headers are unguarded
                tu_tot_pre[wt] = tu_saved[wt];
                continue;
            }

            int8_t new_pid = (int8_t)plan.anchor_fids.size();
            uint64_t tail_gain = 0;
            for (uint32_t t = 0; t < nt; t++) {
                if (tail_bytes <= tu_saved[t]) continue;
                const uint64_t* tbs = tu_pre_bs.data() + (size_t)t * W;
                bool ok = true;
                for (int32_t hf : tail_fids) {
                    if (!(tbs[(uint32_t)hf >> 6] & (1ULL << ((uint32_t)hf & 63u)))) { ok = false; break; }
                }
                if (ok && ctx.is_subset(tail_bs.data(), tbs)) {
                    tail_gain += (tail_bytes - tu_saved[t]);
                    tu_saved[t] = tail_bytes;
                    plan.tu_pch_id[t] = new_pid;
                }
            }
            plan.anchor_fids.push_back(tail_fids[0]);
            plan.anchor_groups.push_back(std::move(tail_fids));
            pch_bs_list.push_back(std::move(tail_bs));
            pch_bytes_list.push_back(tail_bytes);
            pch_gain_list.push_back(tail_gain);
        }

        // Recompute final_owners after tail-shaving assignments so dead base PCHs get pruned cleanly!
        raw_np = (uint32_t)plan.anchor_groups.size();
        final_owners.assign(raw_np, {});
        for (uint32_t t = 0; t < nt; t++) {
            int8_t pid = plan.tu_pch_id[t];
            if (pid >= 0 && (uint32_t)pid < raw_np) final_owners[(uint32_t)pid].push_back(t);
        }
    }

    // Prune any dead PCHs (0 final owners) & emit virtual PCH source files in deterministic order
    std::vector<int32_t> new_anchor_fids;
    std::vector<std::vector<int32_t>> new_anchor_groups;
    std::vector<int32_t> old_to_new(raw_np, -1);
    for (uint32_t p = 0; p < raw_np; p++) {
        if (final_owners[p].empty()) continue;
        auto& comp_fids = plan.anchor_groups[p];
        if (comp_fids.size() > 1 && final_owners[p].size() > 1) {
            std::sort(comp_fids.begin(), comp_fids.end(), [&](int32_t a, int32_t b) {
                double pa = direct_freq[a] ? ((double)direct_pos_sum[a] / (double)direct_freq[a]) : 1e9;
                double pb = direct_freq[b] ? ((double)direct_pos_sum[b] / (double)direct_freq[b]) : 1e9;
                return pa < pb;
            });
        }
        int32_t npid = (int32_t)new_anchor_fids.size();
        old_to_new[p] = npid;
        new_anchor_fids.push_back(comp_fids[0]);
        new_anchor_groups.push_back(comp_fids);

        std::string vpath = "/__gpucc_pch_" + std::to_string(npid) + ".c";
        std::string vsrc;
        std::string trace_names;
        for (size_t hi = 0; hi < comp_fids.size(); hi++) {
            int32_t hf = comp_fids[hi];
            std::string apath(paths_buf.c_str() + files[hf].path_off, files[hf].path_len);
            vsrc += "#include \"" + apath + "\"\n";
            if (getenv("GPUCC_TRACE")) {
                if (hi > 0) trace_names += " + ";
                size_t sl = apath.rfind("/include/");
                trace_names += (sl != std::string::npos) ? apath.substr(sl + 9) : apath;
            }
        }
        int32_t sfid = add_virtual_file(vpath, vsrc);
        plan.synth_fids.push_back(sfid);
        if (getenv("GPUCC_TRACE")) {
            fprintf(stderr, "[TRACE-PCH] PCH %2d: [%s] (%.0fKB -> +%.1fMB, %zu TUs, %zu hdrs)\n",
                    npid, trace_names.c_str(), pch_bytes_list[p] / 1024.0, pch_gain_list[p] / 1048576.0,
                    final_owners[p].size(), comp_fids.size());
        }
    }
    plan.anchor_fids.swap(new_anchor_fids);
    plan.anchor_groups.swap(new_anchor_groups);
    for (uint32_t t = 0; t < nt; t++) {
        int8_t old_pid = plan.tu_pch_id[t];
        if (old_pid >= 0 && (uint32_t)old_pid < raw_np) {
            plan.tu_pch_id[t] = (int8_t)old_to_new[(uint32_t)old_pid];
            if (plan.tu_pch_id[t] >= 0) tu_saved[t] = pch_bytes_list[(uint32_t)old_pid];
        }
    }

    // Emit isolated pre-define PCHs (virtual #define header FIRST so cache sig is unique!)
    for (const auto& pp : predef_pchs) {
        int32_t npid = (int32_t)plan.anchor_fids.size();
        if (npid >= (int32_t)max_pchs || npid >= 120) break;
        std::string safe_macro;
        std::string ph_body;
        std::string trace_names;
        size_t pos = 0;
        while (pos <= pp.macro.size()) {
            size_t nl = pp.macro.find('\n', pos);
            std::string part = (nl == std::string::npos) ? pp.macro.substr(pos) : pp.macro.substr(pos, nl - pos);
            if (!part.empty()) {
                if (!safe_macro.empty()) safe_macro += "__";
                safe_macro += part;
                ph_body += "#define " + part + "\n";
                if (!trace_names.empty()) trace_names += " ";
                trace_names += "-D" + part;
            }
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        std::string ph_path = "/__gpucc_predef_" + safe_macro + ".h";
        int32_t ph_fid = -1;
        auto ph_it = path_to_id.find(ph_path);
        if (ph_it != path_to_id.end()) {
            ph_fid = ph_it->second;
        } else {
            ph_fid = add_virtual_file(ph_path, ph_body);
        }
        std::vector<int32_t> grp_fids;
        grp_fids.reserve(1 + pp.anchors.size());
        grp_fids.push_back(ph_fid);
        for (int32_t hf : pp.anchors) grp_fids.push_back(hf);

        std::string vpath = "/__gpucc_pch_" + std::to_string(npid) + ".c";
        std::string vsrc = "#include \"" + ph_path + "\"\n";
        for (int32_t hf : pp.anchors) {
            std::string apath(paths_buf.c_str() + files[hf].path_off, files[hf].path_len);
            vsrc += "#include \"" + apath + "\"\n";
            if (getenv("GPUCC_TRACE")) {
                size_t sl = apath.rfind("/include/");
                trace_names += " + ";
                trace_names += (sl != std::string::npos) ? apath.substr(sl + 9) : apath;
            }
        }
        int32_t sfid = add_virtual_file(vpath, vsrc);
        plan.anchor_fids.push_back(pp.anchors[0]);
        plan.anchor_groups.push_back(std::move(grp_fids));
        plan.synth_fids.push_back(sfid);
        for (uint32_t t : pp.owners) {
            if (pp.bytes > tu_saved[t]) {
                plan.tu_pch_id[t] = (int8_t)npid;
                tu_saved[t] = pp.bytes;
            }
        }
        if (getenv("GPUCC_TRACE")) {
            fprintf(stderr, "[TRACE-PCH] PCH %2d: [%s] (%.0fKB -> +%.1fMB, %zu TUs, %zu hdrs)\n",
                    npid, trace_names.c_str(), pp.bytes / 1024.0, pp.gain / 1048576.0,
                    pp.owners.size(), pp.anchors.size());
        }
    }
    if (getenv("GPUCC_TRACE")) {
        uint64_t tot_pre = 0, tot_sav = 0;
        uint32_t cov_tus = 0, zero_pre_tus = 0;
        for (uint32_t t = 0; t < nt; t++) {
            uint64_t pb = ctx.bitset_bytes(tu_pre_bs.data() + (size_t)t * W);
            tot_pre += pb;
            tot_sav += tu_saved[t];
            if (plan.tu_pch_id[t] >= 0) cov_tus++;
            if (pb == 0) zero_pre_tus++;
        }
        fprintf(stderr, "[TRACE-PCH-SUM] pchs=%zu cov=%u/%u (zero_pre=%u) pre=%.1fMB saved=%.1fMB (%.1f%%) rem_pre=%.1fMB\n",
                plan.synth_fids.size(), cov_tus, nt, zero_pre_tus,
                tot_pre / 1048576.0, tot_sav / 1048576.0,
                tot_pre ? (100.0 * (double)tot_sav / (double)tot_pre) : 0.0,
                (tot_pre > tot_sav ? (tot_pre - tot_sav) : 0ULL) / 1048576.0);
    }
}
