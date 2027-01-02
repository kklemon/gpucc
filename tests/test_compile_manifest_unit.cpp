#include "core/compiler_api.hpp"
#include "daemon/compile_manifest.hpp"
#include "driver/cli.hpp"
#include "driver/tu_elf_cache.hpp"
#include "host/vfs/vfs_cache.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

void gpu_release_multi_pch(GpuPchContext&) {}

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        g_failures++; \
    } \
} while (0)

gpucc::tucache::TuDigest256 make_dig(uint64_t a, uint64_t b = 1, uint64_t c = 2, uint64_t d = 3) {
    gpucc::tucache::TuDigest256 dg{};
    dg.w[0] = a; dg.w[1] = b; dg.w[2] = c; dg.w[3] = d;
    return dg;
}

void test_tu_cache_lease_survives_eviction() {
    setenv("GPUCC_NO_CACHE", "1", 1);
    gpucc::tucache::release_tu_elf_cache();
    uint64_t gen0 = gpucc::tucache::current_tu_cache_generation();

    std::vector<uint8_t> payload0(4096, 0xA5);
    std::vector<uint8_t> payload1(2048, 0x5A);
    payload0[0] = 0x7F; payload0[1] = 'E'; payload0[2] = 'L'; payload0[3] = 'F';
    payload1[0] = 0x7F; payload1[1] = 'E'; payload1[2] = 'L'; payload1[3] = 'F';

    std::vector<gpucc::tucache::TuStoreInput> ins(2);
    ins[0].digest = make_dig(101); ins[0].h_ptr = payload0.data(); ins[0].elf_size = (uint32_t)payload0.size(); ins[0].tok_count = 100; ins[0].func_count = 2;
    ins[1].digest = make_dig(202); ins[1].h_ptr = payload1.data(); ins[1].elf_size = (uint32_t)payload1.size(); ins[1].tok_count = 200; ins[1].func_count = 3;

    std::vector<const gpucc::tucache::TuCacheEntry*> stored;
    bool ok = gpucc::tucache::store_wave_tu_cache(ins, false, stored);
    CHECK(ok && stored.size() == 2 && stored[0] && stored[1], "store_wave_tu_cache succeeded");

    std::vector<gpucc::tucache::TuDigest256> digs = {make_dig(101), make_dig(202)};
    gpucc::tucache::TuCacheLease lease;
    std::vector<uint8_t> mask;
    uint32_t hits = gpucc::tucache::acquire_tu_cache_lease(digs, false, lease, &mask);
    CHECK(hits == 2u, "acquire_tu_cache_lease hit both entries");
    CHECK(lease.generation == gen0, "lease captured generation before eviction");
    CHECK(!lease.pinned_slabs.empty(), "lease pinned backing DualSlab");
    CHECK(mask.size() == 2 && mask[0] == 1 && mask[1] == 1, "hit mask set for both entries");

    // Force cache eviction while lease is actively held!
    gpucc::tucache::release_tu_elf_cache();
    uint64_t gen1 = gpucc::tucache::current_tu_cache_generation();
    CHECK(gen1 > gen0, "release_tu_elf_cache incremented generation");

    // Verify leased Host RAM and GPU VRAM pointers remain valid & intact after eviction!
    CHECK(std::memcmp(lease.entries[0].h_ptr, payload0.data(), payload0.size()) == 0,
          "pinned host payload0 survived eviction");
    CHECK(std::memcmp(lease.entries[1].h_ptr, payload1.data(), payload1.size()) == 0,
          "pinned host payload1 survived eviction");

    std::vector<uint8_t> d2h0(payload0.size(), 0);
    std::vector<uint8_t> d2h1(payload1.size(), 0);
    CHECK(cudaMemcpy(d2h0.data(), lease.entries[0].d_ptr, d2h0.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
          "pinned VRAM payload0 readable after eviction");
    CHECK(cudaMemcpy(d2h1.data(), lease.entries[1].d_ptr, d2h1.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
          "pinned VRAM payload1 readable after eviction");
    CHECK(d2h0 == payload0 && d2h1 == payload1, "pinned VRAM contents exact after eviction");

    // Re-acquiring after eviction (with persistent cache disabled) MUST report 0 hits!
    gpucc::tucache::TuCacheLease lease2;
    uint32_t hits2 = gpucc::tucache::acquire_tu_cache_lease(digs, false, lease2, &mask);
    CHECK(hits2 == 0u, "acquire_tu_cache_lease returns 0 hits after eviction");
    lease.reset();
    unsetenv("GPUCC_NO_CACHE");
}

void test_manifest_planning_and_slot_independence() {
    setenv("GPUCC_NO_CACHE", "1", 1);
    gpucc::tucache::release_tu_elf_cache();

    std::vector<uint8_t> elf_a(512, 0x11), elf_b(512, 0x22);
    std::vector<gpucc::tucache::TuStoreInput> ins(2);
    ins[0].digest = make_dig(1001); ins[0].h_ptr = elf_a.data(); ins[0].elf_size = 512; ins[0].tok_count = 50; ins[0].func_count = 1;
    ins[1].digest = make_dig(1002); ins[1].h_ptr = elf_b.data(); ins[1].elf_size = 512; ins[1].tok_count = 60; ins[1].func_count = 2;
    std::vector<const gpucc::tucache::TuCacheEntry*> stored;
    CHECK(gpucc::tucache::store_wave_tu_cache(ins, false, stored), "store 2 entries for manifest test");

    CliOpts opt;
    opt.inputs = {"/tmp/a.c", "/tmp/b.c"};
    opt.compile_flags = CF_STD_C17; // default -O1

    std::string env_key = gpucc::manifest::build_manifest_env_key(opt, true, 4);
    std::string req_key = gpucc::manifest::build_manifest_request_key(env_key, opt.inputs);

    PchClosureSig sig_a{0xAAA1ULL, 0xAAA2ULL};
    PchClosureSig sig_b{0xBBB1ULL, 0xBBB2ULL};
    TuDepInfo dep_a{0x1111ULL, 0x2222ULL, false, false};
    TuDepInfo dep_b{0x3333ULL, 0x4444ULL, false, false};

    std::vector<gpucc::manifest::ManifestTuRecord> recs(2);
    recs[0] = {0, "/tmp/a.c", 0, sig_a, dep_a, make_dig(1001), 50, 1, 100, 1000, 0};
    recs[1] = {1, "/tmp/b.c", 1, sig_b, dep_b, make_dig(1002), 60, 2, 120, 1200, 0};

    gpucc::manifest::CompileManifest mf;
    gpucc::manifest::ValidatedCompileResult vres;
    gpucc::manifest::publish_compile_manifest(
        mf, vres, env_key, req_key, 0x1234ULL, 0x9999ULL, 7ULL,
        false, false, {0, 1}, recs, {sig_a, sig_b}, nullptr);
    CHECK(mf.valid && vres.valid && vres.request_generation == 1ULL, "manifest & validated result published");

    MultiPchPlan pch_plan;
    pch_plan.tu_pch_id = {0, 1};
    VfsValidationReport rep{};
    rep.unchanged = true;

    // 1. Exact repeat -> exact_hit == true, dirty empty!
    auto p1 = gpucc::manifest::plan_compile_manifest(
        gpucc::manifest::ManifestMode::Active, mf, opt, env_key, req_key,
        true, 0x9999ULL, 7ULL, rep, pch_plan, {sig_a, sig_b}, {dep_a, dep_b}, true, true);
    CHECK(p1.exact_hit && p1.dirty_tu_indices.empty() && p1.clean_lease.entries.size() == 2,
          "exact repeat produces exact_hit with 2 leased entries");

    // 2. Shadow mode on exact repeat -> predicts both hits without skipping!
    auto ps = gpucc::manifest::plan_compile_manifest(
        gpucc::manifest::ManifestMode::Shadow, mf, opt, env_key, req_key,
        true, 0x9999ULL, 7ULL, rep, pch_plan, {sig_a, sig_b}, {dep_a, dep_b}, true, true);
    CHECK(!ps.exact_hit && ps.shadow_pred_hit.size() == 2 && ps.shadow_pred_hit[0] == 1 && ps.shadow_pred_hit[1] == 1,
          "shadow mode predicts both hits while still scheduling full run");

    // 3. Partial edit of TU 0 + PCH slot renumbering (TU 1 moves from slot 1 -> slot 0 with SAME sig_b!):
    //    TU 1 MUST remain clean (slot-independent per-PCH-closure digest)!
    MultiPchPlan renumbered_plan;
    renumbered_plan.tu_pch_id = {1, 0}; // swapped slots!
    PchClosureSig sig_a_edited{0xAAA9ULL, 0xAAA8ULL};
    TuDepInfo dep_a_edited{0x9991ULL, 0x9992ULL, false, false};
    VfsValidationReport rep_edit{};
    rep_edit.unchanged = false;
    auto p2 = gpucc::manifest::plan_compile_manifest(
        gpucc::manifest::ManifestMode::Active, mf, opt, env_key, req_key,
        false, 0x8888ULL, 8ULL, rep_edit, renumbered_plan, {sig_b, sig_a_edited},
        {dep_a_edited, dep_b}, true, true);
    CHECK(p2.partial_hit && !p2.exact_hit, "partial edit produces partial_hit");
    CHECK(p2.clean_tu_indices.size() == 1 && p2.clean_tu_indices[0] == 1u,
          "TU 1 stays clean even after PCH slot renumbering!");
    CHECK(p2.dirty_tu_indices.size() == 1 && p2.dirty_tu_indices[0] == 0u,
          "only edited TU 0 is marked dirty");

    // 4. Reordered inputs -> InputListChanged fallback
    CliOpts opt_reord = opt;
    opt_reord.inputs = {"/tmp/b.c", "/tmp/a.c"};
    std::string req_reord = gpucc::manifest::build_manifest_request_key(env_key, opt_reord.inputs);
    auto p3 = gpucc::manifest::plan_compile_manifest(
        gpucc::manifest::ManifestMode::Active, mf, opt_reord, env_key, req_reord,
        true, 0x9999ULL, 7ULL, rep, pch_plan, {sig_a, sig_b}, {dep_a, dep_b}, true, true);
    CHECK(!p3.exact_hit && !p3.partial_hit && p3.fallback == gpucc::manifest::ManifestFallbackReason::InputListChanged,
          "reordered inputs triggers InputListChanged fallback");

    // 5. Cross-TU -O3 partial edit -> CrossTuOpt fallback (whole wave rebuilt!)
    CliOpts opt_o3 = opt;
    opt_o3.compile_flags = CF_STD_C17 | CF_OPT_EXPLICIT | CF_OPT_L3;
    std::string env_o3 = gpucc::manifest::build_manifest_env_key(opt_o3, true, 4);
    std::string req_o3 = gpucc::manifest::build_manifest_request_key(env_o3, opt_o3.inputs);
    gpucc::manifest::CompileManifest mf_o3;
    gpucc::manifest::ValidatedCompileResult vres_o3;
    gpucc::manifest::publish_compile_manifest(
        mf_o3, vres_o3, env_o3, req_o3, 0x5555ULL, 0x9999ULL, 7ULL,
        false, false, {0, 1}, recs, {sig_a, sig_b}, nullptr);
    auto p4 = gpucc::manifest::plan_compile_manifest(
        gpucc::manifest::ManifestMode::Active, mf_o3, opt_o3, env_o3, req_o3,
        false, 0x8888ULL, 8ULL, rep_edit, pch_plan, {sig_a, sig_b}, {dep_a_edited, dep_b}, true, true);
    CHECK(!p4.exact_hit && !p4.partial_hit && p4.fallback == gpucc::manifest::ManifestFallbackReason::CrossTuOpt,
          "-O3 partial edit triggers CrossTuOpt whole-wave rebuild");

    // 6. Cache eviction between manifest save and reuse -> CacheEvicted fallback!
    gpucc::tucache::release_tu_elf_cache();
    auto p5 = gpucc::manifest::plan_compile_manifest(
        gpucc::manifest::ManifestMode::Active, mf, opt, env_key, req_key,
        true, 0x9999ULL, 7ULL, rep, pch_plan, {sig_a, sig_b}, {dep_a, dep_b}, true, true);
    CHECK(!p5.exact_hit && p5.fallback == gpucc::manifest::ManifestFallbackReason::CacheEvicted,
          "evicted TU cache triggers clean CacheEvicted fallback");

    // 7. Volatile builtin -> VolatileBuiltin fallback!
    recs[0].dep.has_volatile_builtin = true;
    gpucc::manifest::publish_compile_manifest(
        mf, vres, env_key, req_key, 0x1234ULL, 0x9999ULL, 7ULL,
        false, false, {0, 1}, recs, {sig_a, sig_b}, nullptr);
    auto p6 = gpucc::manifest::plan_compile_manifest(
        gpucc::manifest::ManifestMode::Active, mf, opt, env_key, req_key,
        true, 0x9999ULL, 7ULL, rep, pch_plan, {sig_a, sig_b}, {dep_a, dep_b}, true, true);
    CHECK(!p6.exact_hit && p6.fallback == gpucc::manifest::ManifestFallbackReason::VolatileBuiltin,
          "volatile builtin declines exact manifest shortcut");

    unsetenv("GPUCC_NO_CACHE");
}

void test_vfs_detailed_validation() {
    namespace fs = std::filesystem;
    std::string dir = "/dev/shm/gpucc-reports/B/vfs_unit_" + std::to_string(::getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::string f1 = dir + "/a.c";
    {
        FILE* fp = fopen(f1.c_str(), "wb");
        fprintf(fp, "int x = 10;\n");
        fclose(fp);
    }

    struct stat fst{}, dst{};
    CHECK(::stat(f1.c_str(), &fst) == 0 && ::stat(dir.c_str(), &dst) == 0, "stat fixture");

    DaemonVfsSnapshot snap;
    snap.valid = true;
    snap.cached_vfs.d_data = reinterpret_cast<char*>(0x1000); // non-null sentinel (not dereferenced)
    VfsTrackedFile tf;
    tf.path = f1;
    tf.st_dev = fst.st_dev; tf.st_ino = fst.st_ino; tf.st_size = fst.st_size;
    tf.mtime_sec = fst.st_mtim.tv_sec; tf.mtime_nsec = fst.st_mtim.tv_nsec;
    snap.tracked_files.push_back(tf);
    snap.tracked_dirs.push_back({dir, true, dst.st_dev, dst.st_ino, dst.st_mtim.tv_sec, dst.st_mtim.tv_nsec});
    snap.build_validation_plan();

    // Unchanged check -> 0 events, unchanged=true!
    VfsValidationReport r1;
    CHECK(snap.validate_disk_detailed(r1) && r1.unchanged && !r1.uncertain_coverage,
          "unchanged snapshot validates cleanly via inotify");

    // Same-size in-place edit (exact same 12 bytes, immediately without sleep!)
    {
        int fd = ::open(f1.c_str(), O_WRONLY);
        CHECK(fd >= 0 && ::pwrite(fd, "int x = 99;\n", 12, 0) == 12, "in-place same-size write");
        ::close(fd);
    }
    VfsValidationReport r2;
    bool ok2 = snap.validate_disk_detailed(r2);
    CHECK(!ok2 && !r2.unchanged && r2.changed_file_indices.size() == 1 && r2.changed_file_indices[0] == 0u,
          "same-size immediate in-place edit detected via inotify_touched_paths!");

    // New file created in watched dir -> uncertain_coverage=true (could shadow header!)
    std::string f2 = dir + "/new_hdr.h";
    {
        FILE* fp = fopen(f2.c_str(), "wb");
        fprintf(fp, "#define SHADOW 1\n");
        fclose(fp);
    }
    VfsValidationReport r3;
    bool ok3 = snap.validate_disk_detailed(r3);
    CHECK(!ok3 && r3.uncertain_coverage, "newly created file in watched dir flags uncertain_coverage");

    snap.cached_vfs.d_data = nullptr;
    snap.invalidate(false);
    fs::remove_all(dir);
}

} // namespace

int main() {
    cudaFree(0);
    test_tu_cache_lease_survives_eviction();
    test_manifest_planning_and_slot_independence();
    test_vfs_detailed_validation();
    if (g_failures == 0) {
        printf("[PASS] test_compile_manifest_unit: all checks passed!\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_compile_manifest_unit: %d failure(s)\n", g_failures);
    return 1;
}
