#include "core/elf_format.hpp"
#include "daemon/daemon_link_cache.hpp"
#include "driver/cli.hpp"
#include "driver/gpu_link_bridge.hpp"
#include "host/asm/mini_elf_builder.hpp"
#include "host/elf/ar_reader.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static bool make_test_obj(const std::string& path, const char* fn_name, uint8_t ret_val, std::vector<uint8_t>* out_bytes = nullptr) {
    using namespace host_mini_asm;
    MiniElfBuilder elf;
    uint32_t text_idx = elf.get_or_add_sec(".text", elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 16);
    HostX64Enc enc(elf.secs[text_idx].data, elf.secs[text_idx].relocs);
    enc.mov_ri64(RAX, ret_val);
    enc.ret();
    elf.define_func_sym(fn_name, LINK_GLOBAL, 0, text_idx, 0, elf.secs[text_idx].data.size());
    std::vector<uint8_t> obj;
    elf.emit_elf(obj);
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(obj.data()), (std::streamsize)obj.size());
    if (!ofs.good()) return false;
    if (out_bytes) *out_bytes = std::move(obj);
    return true;
}

static void bump_mtime(const std::string& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0) {
        struct timespec ts[2];
        ts[0].tv_sec  = st.st_atim.tv_sec;
        ts[0].tv_nsec = st.st_atim.tv_nsec;
        ts[1].tv_sec  = st.st_mtim.tv_sec + 2;
        ts[1].tv_nsec = 123456789L;
        ::utimensat(AT_FDCWD, path.c_str(), ts, 0);
    }
}

// 1. Test VramLinkArena Zero-D2H D2D collection & persistent slab reuse across reset()
static int test_vram_link_arena_d2d() {
    std::vector<uint8_t> src_a(4096), src_b(8192);
    for (size_t i = 0; i < src_a.size(); i++) src_a[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    for (size_t i = 0; i < src_b.size(); i++) src_b[i] = (uint8_t)((i * 73u + 5u) & 0xFFu);

    uint8_t* d_wave_buf = nullptr;
    CHECK(cudaMalloc(&d_wave_buf, src_a.size() + src_b.size()) == cudaSuccess);
    CHECK(cudaMemcpy(d_wave_buf, src_a.data(), src_a.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_wave_buf + src_a.size(), src_b.data(), src_b.size(), cudaMemcpyHostToDevice) == cudaSuccess);

    VramLinkArena arena;
    arena.default_slab_bytes = 64 * 1024;
    arena.reset(2);

    uint8_t* d_a = arena.append_d2d(d_wave_buf, src_a.size(), 16);
    uint8_t* d_b = arena.append_d2d(d_wave_buf + src_a.size(), src_b.size(), 16);
    CHECK(d_a != nullptr && d_b != nullptr);
    CHECK(((uintptr_t)d_a & 15ULL) == 0);
    CHECK(((uintptr_t)d_b & 15ULL) == 0);
    CHECK(arena.pure_gpu_d2h_bytes == 0);
    CHECK(arena.slabs.size() == 1);
    uint8_t* first_slab_base = arena.slabs[0].d_base;

    // Verify bit-exact D2D contents via device readback
    CHECK(cudaStreamSynchronize(0) == cudaSuccess);
    std::vector<uint8_t> rb_a(src_a.size()), rb_b(src_b.size());
    CHECK(cudaMemcpy(rb_a.data(), d_a, rb_a.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(rb_b.data(), d_b, rb_b.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(rb_a == src_a);
    CHECK(rb_b == src_b);

    // Reset must reuse the same VRAM slab with 0 new cudaMalloc!
    arena.reset(1);
    uint8_t* d_a2 = arena.append_d2d(d_wave_buf, src_a.size(), 16);
    CHECK(d_a2 == first_slab_base);
    CHECK(arena.slabs.size() == 1);

    cudaFree(d_wave_buf);
    return 0;
}

// 2. Test DaemonLinkCache VRAM caching & sound mtime invalidation for .o, normal .a, and thin .a
static int test_daemon_link_cache_and_invalidation() {
    std::string tmp_dir = "/tmp/gpucc_test_link_cache_" + std::to_string(getpid());
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir + "/arch/x86/lib", ec);
    std::filesystem::create_directories(tmp_dir + "/drivers/other", ec);

    std::vector<uint8_t> bytes_standalone, bytes_cmd_v1, bytes_misc, bytes_other_cmd;
    std::string p_standalone = tmp_dir + "/version.o";
    std::string p_cmd        = tmp_dir + "/arch/x86/lib/cmdline.o";
    std::string p_misc       = tmp_dir + "/arch/x86/lib/misc.o";
    std::string p_other_cmd  = tmp_dir + "/drivers/other/cmdline.o";

    CHECK(make_test_obj(p_standalone, "linux_banner_fn", 1, &bytes_standalone));
    CHECK(make_test_obj(p_cmd,        "cmdline_find_option", 2, &bytes_cmd_v1));
    CHECK(make_test_obj(p_misc,       "misc_helper", 3, &bytes_misc));
    CHECK(make_test_obj(p_other_cmd,  "other_cmdline", 4, &bytes_other_cmd));

    std::string p_norm_a = tmp_dir + "/arch/x86/lib/lib.a";
    std::string p_thin_a = tmp_dir + "/vmlinux_thin.a";
    CHECK(system(("cd \"" + tmp_dir + "\" && ar rcs arch/x86/lib/lib.a arch/x86/lib/cmdline.o arch/x86/lib/misc.o").c_str()) == 0);
    CHECK(system(("cd \"" + tmp_dir + "\" && ar rcsT vmlinux_thin.a arch/x86/lib/cmdline.o arch/x86/lib/misc.o drivers/other/cmdline.o").c_str()) == 0);

    DaemonLinkCache cache;
    std::string err;
    bool hit = false;

    // A) Standalone .o: cold miss -> warm hit (0 disk reads, 0 H2D!) -> mtime bump invalidates
    const CachedLinkInput* c_obj1 = cache.get_or_load(p_standalone, hit, &err);
    CHECK(c_obj1 != nullptr && !hit);
    CHECK(!c_obj1->is_archive && c_obj1->members.size() == 1);
    CHECK(c_obj1->members[0].d_ptr != nullptr && c_obj1->members[0].size == bytes_standalone.size());
    uint64_t reads_after_1 = cache.disk_reads;
    uint64_t h2d_after_1   = cache.total_h2d_bytes;
    uint8_t* ptr_obj1      = c_obj1->members[0].d_ptr;

    // Verify VRAM contents match disk
    {
        std::vector<uint8_t> rb(bytes_standalone.size());
        CHECK(cudaMemcpy(rb.data(), ptr_obj1, rb.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(rb == bytes_standalone);
    }

    // Warm hit
    const CachedLinkInput* c_obj2 = cache.get_or_load(p_standalone, hit, &err);
    CHECK(c_obj2 == c_obj1 && hit);
    CHECK(cache.disk_reads == reads_after_1);
    CHECK(cache.total_h2d_bytes == h2d_after_1);

    // Mutate standalone .o -> must invalidate immediately
    std::vector<uint8_t> bytes_standalone_v2;
    CHECK(make_test_obj(p_standalone, "linux_banner_fn_v2", 99, &bytes_standalone_v2));
    bump_mtime(p_standalone);
    const CachedLinkInput* c_obj3 = cache.get_or_load(p_standalone, hit, &err);
    CHECK(c_obj3 != nullptr && !hit);
    CHECK(cache.disk_reads > reads_after_1);
    {
        std::vector<uint8_t> rb(bytes_standalone_v2.size());
        CHECK(cudaMemcpy(rb.data(), c_obj3->members[0].d_ptr, rb.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(rb == bytes_standalone_v2);
    }

    // B) Normal .a archive: cold miss -> warm hit -> mtime invalidation
    const CachedLinkInput* c_norm1 = cache.get_or_load(p_norm_a, hit, &err);
    CHECK(c_norm1 != nullptr && !hit && c_norm1->is_archive && !c_norm1->is_thin_archive);
    CHECK(c_norm1->members.size() == 2);
    uint64_t reads_norm = cache.disk_reads;
    uint64_t h2d_norm   = cache.total_h2d_bytes;

    const CachedLinkInput* c_norm2 = cache.get_or_load(p_norm_a, hit, &err);
    CHECK(c_norm2 == c_norm1 && hit);
    CHECK(cache.disk_reads == reads_norm && cache.total_h2d_bytes == h2d_norm);

    bump_mtime(p_norm_a);
    const CachedLinkInput* c_norm3 = cache.get_or_load(p_norm_a, hit, &err);
    CHECK(c_norm3 != nullptr && !hit);

    // C) Thin .a archive: cold miss -> warm hit -> mutating ONLY a referenced .o member invalidates!
    const CachedLinkInput* c_thin1 = cache.get_or_load(p_thin_a, hit, &err);
    CHECK(c_thin1 != nullptr && !hit && c_thin1->is_archive && c_thin1->is_thin_archive);
    CHECK(c_thin1->members.size() == 3);
    uint64_t reads_thin = cache.disk_reads;
    uint64_t h2d_thin   = cache.total_h2d_bytes;

    // Warm hit: 0 disk reads, 0 H2D uploads!
    const CachedLinkInput* c_thin2 = cache.get_or_load(p_thin_a, hit, &err);
    CHECK(c_thin2 == c_thin1 && hit);
    CHECK(cache.disk_reads == reads_thin && cache.total_h2d_bytes == h2d_thin);

    // Mutate ONLY arch/x86/lib/cmdline.o WITHOUT touching vmlinux_thin.a!
    std::vector<uint8_t> bytes_cmd_v2;
    CHECK(make_test_obj(p_cmd, "cmdline_find_option_v2", 77, &bytes_cmd_v2));
    bump_mtime(p_cmd);
    const CachedLinkInput* c_thin3 = cache.get_or_load(p_thin_a, hit, &err);
    CHECK(c_thin3 != nullptr && !hit);
    CHECK(c_thin3->members[0].size == bytes_cmd_v2.size());
    {
        std::vector<uint8_t> rb(bytes_cmd_v2.size());
        CHECK(cudaMemcpy(rb.data(), c_thin3->members[0].d_ptr, rb.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(rb == bytes_cmd_v2);
    }

    // D) Test build_link_invocation_spec + ArchiveExcludeMatcher auto-dedup!
    // Compiling arch/x86/lib/cmdline.c must supersede:
    //   - "cmdline.o" inside normal archive arch/x86/lib/lib.a
    //   - "arch/x86/lib/cmdline.o" inside thin archive vmlinux_thin.a
    // while KEEPING:
    //   - "misc.o" inside arch/x86/lib/lib.a
    //   - "arch/x86/lib/misc.o" AND "drivers/other/cmdline.o" inside vmlinux_thin.a!
    {
        std::string fake_c = tmp_dir + "/arch/x86/lib/cmdline.c";
        std::string lds    = tmp_dir + "/arch/x86/kernel/vmlinux.lds";
        std::vector<std::string> argv_s = {
            "gpucc", fake_c, p_standalone, "--whole-archive", p_norm_a, p_thin_a, "--no-whole-archive",
            "-T", lds, "--gpu-kallsyms", "--gpu-sorttable", "-o", tmp_dir + "/vmlinux"
        };
        std::vector<char*> argv_c;
        for (auto& s : argv_s) argv_c.push_back(&s[0]);

        CliOpts opt;
        CHECK(parse_cli_opts((int)argv_c.size(), argv_c.data(), opt));
        CHECK(infer_linux_tree_from_opts(opt) == tmp_dir);
        CHECK(should_use_gpu_linker(opt));

        VramLinkArena arena;
        arena.default_slab_bytes = 64 * 1024;
        arena.reset(1);
        arena.compiled_tu_objs[0].name = fake_c;
        arena.compiled_tu_objs[0].obj_basename = "cmdline.o";
        arena.compiled_tu_objs[0].size = (uint32_t)bytes_cmd_v2.size();
        arena.compiled_tu_objs[0].d_ptr = arena.append_h2d(bytes_cmd_v2.data(), bytes_cmd_v2.size(), 16);

        LinkInvocationSpec spec;
        LinkProfile prof{};
        CHECK(build_link_invocation_spec(opt, arena, &cache, /*resolve_external_to_vram=*/true, spec, prof));
        CHECK(spec.linux_tree == tmp_dir);
        CHECK(prof.cache_hits == 3 && prof.cache_misses == 0);

        // Locate normal archive and thin archive in resolved_inputs
        bool checked_norm = false, checked_thin = false;
        for (const auto& ri : spec.resolved_inputs) {
            if (ri.path == p_norm_a) {
                checked_norm = true;
                // Only misc.o should remain (cmdline.o superseded!)
                CHECK(ri.vram_objs.size() == 1);
                CHECK(ri.vram_objs[0].obj_basename == "misc.o");
                CHECK(ri.vram_objs[0].whole_archive);
                for (const auto& sym : ri.ar_symtab) {
                    CHECK(sym.member_idx == 0);
                }
            } else if (ri.path == p_thin_a) {
                checked_thin = true;
                // arch/x86/lib/misc.o AND drivers/other/cmdline.o remain; arch/x86/lib/cmdline.o excluded!
                CHECK(ri.vram_objs.size() == 2);
                CHECK(ri.vram_objs[0].name.find("arch/x86/lib/misc.o") != std::string::npos);
                CHECK(ri.vram_objs[1].name.find("drivers/other/cmdline.o") != std::string::npos);
            }
        }
        CHECK(checked_norm && checked_thin);
    }

    cache.release_all();
    std::filesystem::remove_all(tmp_dir, ec);
    return 0;
}

// 3. Test GPU linker routing for -shared, -pie, -r, and GPUCC_STRICT_GPU_LD=1 enforcement
static int test_shared_pie_reloc_routing_and_strict_mode() {
    auto parse_args = [](std::vector<std::string> argv_s, CliOpts& opt) -> bool {
        std::vector<char*> argv_c;
        for (auto& s : argv_s) argv_c.push_back(&s[0]);
        return parse_cli_opts((int)argv_c.size(), argv_c.data(), opt);
    };

    // -shared routes to GPU linker (no host fallback!)
    {
        CliOpts opt;
        CHECK(parse_args({"gpucc", "-shared", "-Wl,-soname,libfoo.so.1", "a.o", "-o", "libfoo.so.1.0"}, opt));
        CHECK(opt.is_shared);
        CHECK(should_use_gpu_linker(opt));
    }

    // -pie routes to GPU linker
    {
        CliOpts opt;
        CHECK(parse_args({"gpucc", "-pie", "a.o", "-o", "app_pie"}, opt));
        CHECK(opt.is_pie);
        CHECK(should_use_gpu_linker(opt));
    }

    // -r routes to GPU linker
    {
        CliOpts opt;
        CHECK(parse_args({"gpucc", "-r", "a.o", "b.o", "-o", "combined.o"}, opt));
        CHECK(opt.is_relocatable);
        CHECK(should_use_gpu_linker(opt));
    }

    // --host-ld + GPUCC_STRICT_GPU_LD=1 must refuse fallback and return 1
    {
        CliOpts opt;
        CHECK(parse_args({"gpucc", "--host-ld", "a.o", "-o", "/tmp/strict_should_not_exist"}, opt));
        CHECK(!should_use_gpu_linker(opt));

        VramLinkArena arena;
        arena.reset(0);
        LinkInvocationSpec spec;
        LinkProfile prof{};
        CHECK(build_link_invocation_spec(opt, arena, nullptr, /*resolve_external_to_vram=*/false, spec, prof));

        setenv("GPUCC_STRICT_GPU_LD", "1", 1);
        int rc = run_gpu_or_fallback_link(spec, prof);
        unsetenv("GPUCC_STRICT_GPU_LD");
        CHECK(rc == 1);
        CHECK(!prof.used_gpu_linker);
    }

    return 0;
}

int main() {
    if (test_vram_link_arena_d2d() != 0) return 1;
    if (test_daemon_link_cache_and_invalidation() != 0) return 1;
    if (test_shared_pie_reloc_routing_and_strict_mode() != 0) return 1;
    printf("ALL LINK DRIVER & VRAM CACHE TESTS PASSED!\n");
    return 0;
}
