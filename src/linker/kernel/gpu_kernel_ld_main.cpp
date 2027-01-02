#include "linker/kernel/gpu_kernel_link.hpp"
#include "linker/kernel/fast_bzimage.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

using namespace gpucc::klink;

static bool write_file(const std::string& path, const uint8_t* data, size_t len, std::string& err) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0755);
    if (fd < 0) { err = "Failed to open output file: " + path; return false; }
    size_t w = 0;
    while (w < len) {
        ssize_t n = ::write(fd, data + w, len - w);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            err = "Write failed: " + path;
            return false;
        }
        w += (size_t)n;
    }
    ::close(fd);
    return true;
}

static void print_usage() {
    std::fprintf(stderr,
        "Usage: gpucc-kernel-ld -T <vmlinux.lds> -o <vmlinux> [options] <inputs...>\n"
        "Options:\n"
        "  -T / --script=<path>        Linker script\n"
        "  -o <path>                   Output ELF path (vmlinux)\n"
        "  --bzimage <path>            Also build bootable bzImage directly in memory\n"
        "  --linux-tree <dir>          Linux build directory (for compressed/*.o & setup.bin)\n"
        "  --whole-archive / --no-whole-archive\n"
        "  --start-group / --end-group\n"
        "  --build-id[=sha1|none]      Synthesize NT_GNU_BUILD_ID (default: sha1)\n"
        "  --kallsyms / --no-kallsyms  Single-pass GPU kallsyms (default: on)\n"
        "  --all-symbols               Include all symbols in kallsyms\n"
        "  --absolute-percpu           Use absolute percpu kallsyms encoding\n"
        "  --sorttable / --no-sorttable GPU __ex_table + ORC sort (default: on)\n"
        "  --symtab / --strip          Emit or strip .symtab/.strtab (default: strip)\n"
        "  -s / --strip-all            Strip .symtab/.strtab and .debug_* sections\n"
        "  -S / --strip-debug          Strip .debug_* sections\n"
        "  -z max-page-size=<N>        PT_LOAD alignment (default: 0x200000)\n"
        "  -pie / --pie                Emit ET_DYN\n"
        "  -j <N>                      CPU thread count (default: auto)\n"
        "  --bench <N>                 Warmup GPU + run N warm iterations and report best/avg ms\n"
        "  --in-memory                 Pre-load input objects to RAM (models Stage 5 in-memory pipeline)\n"
        "  --timing / -v               Print detailed millisecond breakdown\n");
}

int main(int argc, char** argv) {
    KernelLinkOptions opts;
    std::string out_elf_path;
    std::string out_bzimage_path;
    std::string linux_tree_dir;
    bool show_timing = false;
    int bench_iters = 0;
    bool in_memory = false;

    bool whole_archive = false;
    int group_id = -1;
    int next_group_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const std::string& opt) -> std::string {
            auto eq = a.find('=');
            if (eq != std::string::npos) return a.substr(eq + 1);
            if (i + 1 < argc) return argv[++i];
            std::fprintf(stderr, "Missing value for %s\n", opt.c_str());
            std::exit(1);
        };

        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "-T" || a == "--script" || a.rfind("--script=", 0) == 0) {
            opts.lds_path = next_val(a);
        } else if (a == "-o") {
            out_elf_path = next_val(a);
        } else if (a == "--bzimage" || a.rfind("--bzimage=", 0) == 0) {
            out_bzimage_path = next_val(a);
        } else if (a == "--linux-tree" || a.rfind("--linux-tree=", 0) == 0) {
            linux_tree_dir = next_val(a);
        } else if (a == "--whole-archive") {
            whole_archive = true;
        } else if (a == "--no-whole-archive") {
            whole_archive = false;
        } else if (a == "--start-group" || a == "-(") {
            group_id = next_group_id++;
        } else if (a == "--end-group" || a == "-)") {
            group_id = -1;
        } else if (a == "--build-id" || a == "--build-id=sha1") {
            opts.build_id_sha1 = true;
        } else if (a == "--build-id=none" || a == "--no-build-id") {
            opts.build_id_sha1 = false;
        } else if (a == "--kallsyms") {
            opts.enable_kallsyms = true;
        } else if (a == "--no-kallsyms") {
            opts.enable_kallsyms = false;
        } else if (a == "--all-symbols") {
            opts.kallsyms_all_symbols = true;
        } else if (a == "--absolute-percpu") {
            opts.kallsyms_absolute_percpu = TriState::On;
        } else if (a == "--no-absolute-percpu") {
            opts.kallsyms_absolute_percpu = TriState::Off;
        } else if (a == "--sorttable") {
            opts.enable_sorttable = true;
        } else if (a == "--no-sorttable") {
            opts.enable_sorttable = false;
        } else if (a == "--symtab") {
            opts.emit_symtab = true;
        } else if (a == "--strip") {
            opts.emit_symtab = false;
        } else if (a == "-s" || a == "--strip-all") {
            opts.strip_all = true;
            opts.emit_symtab = false;
        } else if (a == "-S" || a == "--strip-debug") {
            opts.strip_debug = true;
        } else if (a == "-pie" || a == "--pie") {
            opts.is_pie = true;
        } else if (a == "-j") {
            opts.num_threads = std::atoi(next_val(a).c_str());
        } else if (a == "--bench") {
            bench_iters = std::atoi(next_val(a).c_str());
            show_timing = true;
        } else if (a == "--in-memory") {
            in_memory = true;
        } else if (a == "--timing" || a == "-v" || a == "--verbose") {
            show_timing = true;
            opts.verbose = true;
        } else if (a == "-z") {
            std::string zv = next_val(a);
            if (zv.rfind("max-page-size=", 0) == 0) {
                opts.max_page_size = std::strtoull(zv.c_str() + 14, nullptr, 0);
            }
        } else if (a == "-m") {
            (void)next_val(a);
        } else if (a == "--no-warn-rwx-segments" || a == "--no-dynamic-linker" ||
                   a == "--no-ld-generated-unwind-info" || a.rfind("--orphan-handling=", 0) == 0) {
            // Accepted GNU ld compatibility flags
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "Warning: ignoring unknown flag '%s'\n", a.c_str());
        } else {
            opts.input_files.push_back({a, whole_archive, group_id});
        }
    }

    if (opts.lds_path.empty() || opts.input_files.empty()) {
        print_usage();
        return 1;
    }

    const bool use_gpu_bz = !out_bzimage_path.empty() && (std::getenv("GPUCC_NO_GPU_BZIMAGE") == nullptr);
    opts.reuse_pinned_out = true;
    opts.keep_vmlinux_in_vram = use_gpu_bz;

    std::vector<std::vector<uint8_t>> preloaded_bufs;
    std::string err;
    if (in_memory) {
        if (!expand_link_inputs_to_memory(opts.input_files, preloaded_bufs, opts.memory_objects, err)) {
            std::fprintf(stderr, "[gpucc-kernel-ld ERROR] %s\n", err.c_str());
            return 1;
        }
        opts.input_files.clear();
    }

    auto run_once = [&](bool write_outputs, KernelLinkResult& res, BzImageTimings& bzt, double& write_elf_ms, double& total_wall) -> bool {
        auto t_start = std::chrono::steady_clock::now();
        if (!gpu_kernel_link(opts, res, err)) return false;

        write_elf_ms = 0.0;
        std::thread vml_thr;
        bool vml_ok = true;
        std::string vml_err;
        auto start_vml_write = [&]() {
            if (!write_outputs || out_elf_path.empty()) return;
            const uint8_t* ptr = res.elf_ptr;
            size_t sz = res.elf_size;
            vml_thr = std::thread([ptr, sz, &out_elf_path, &vml_ok, &vml_err, &write_elf_ms]() {
                auto tw = std::chrono::steady_clock::now();
                vml_ok = write_file(out_elf_path, ptr, sz, vml_err);
                write_elf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
            });
        };

        if (write_outputs && !out_elf_path.empty() && !res.d2h_async_pending) {
            start_vml_write();
        }

        bzt = {};
        if (!out_bzimage_path.empty()) {
            if (linux_tree_dir.empty()) {
                if (vml_thr.joinable()) vml_thr.join();
                err = "--bzimage requires --linux-tree <dir>";
                return false;
            }
            BzImageVmlinuxInfo vo;
            auto get_sym = [&](const char* nm) -> uint64_t {
                auto it = res.symbols.find(nm);
                return (it != res.symbols.end()) ? it->second : 0;
            };
            vo.vo_text         = get_sym("_text");
            vo.vo_start_rodata = get_sym("__start_rodata");
            vo.vo_bss_start    = get_sym("__bss_start");
            vo.vo_end          = get_sym("_end");

            bool bz_ok = false;
            if (use_gpu_bz && res.d_elf_ptr != nullptr) {
                bz_ok = build_linux_bzimage_from_vram(
                    res.d_elf_ptr, res.elf_size, vo, linux_tree_dir,
                    write_outputs ? out_bzimage_path : "",
                    res.d2h_async_pending,
                    res.d2h_async_pending ? std::function<void()>(start_vml_write) : std::function<void()>(),
                    &bzt, err, opts.num_threads);
            } else {
                bz_ok = build_linux_bzimage(res.elf_ptr, res.elf_size, vo,
                                            linux_tree_dir, write_outputs ? out_bzimage_path : "",
                                            &bzt, err, opts.num_threads);
            }
            if (!bz_ok) {
                if (vml_thr.joinable()) vml_thr.join();
                return false;
            }
        }
        if (vml_thr.joinable()) {
            vml_thr.join();
            if (!vml_ok) { err = vml_err; return false; }
        }
        total_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return true;
    };

    if (bench_iters > 0) {
        gpu_kernel_link_warmup();
        KernelLinkResult warm_res;
        BzImageTimings warm_bzt{};
        double welf = 0, wtot = 0;
        if (!run_once(true, warm_res, warm_bzt, welf, wtot)) {
            std::fprintf(stderr, "[gpucc-kernel-ld ERROR] %s\n", err.c_str());
            return 1;
        }
        double best_total = 1e9, sum_total = 0.0;
        KernelLinkResult best_res;
        BzImageTimings best_bzt{};
        for (int it = 0; it < bench_iters; ++it) {
            KernelLinkResult r;
            BzImageTimings b{};
            double we = 0, wt = 0;
            // Write bzImage on last iter to measure disk write too if desired; measure pure pipeline in loop
            bool do_w = (it + 1 == bench_iters);
            if (!run_once(do_w, r, b, we, wt)) {
                std::fprintf(stderr, "[gpucc-kernel-ld ERROR] %s\n", err.c_str());
                return 1;
            }
            double core_ms = r.timings.total_ms + b.total_ms;
            sum_total += core_ms;
            if (core_ms < best_total) {
                best_total = core_ms;
                best_res = r;
                best_bzt = b;
            }
            std::printf("  [iter %d%s] vmlinux=%.2f ms (mmap=%.2f parse=%.2f layout=%.2f stage+h2d=%.2f gpu_reloc=%.2f gpu_ks=%.2f gpu_st=%.2f d2h=%.2f) | bzImage=%.2f ms (link_c=%.2f gz+crc=%.2f write=%.2f) | TOTAL=%.2f ms\n",
                it + 1, do_w ? "+disk" : "",
                r.timings.total_ms, r.timings.mmap_ms, r.timings.parse_ms, r.timings.layout_ms,
                r.timings.stage_h2d_ms, r.timings.gpu_reloc_ms, r.timings.gpu_kallsyms_ms,
                r.timings.gpu_sorttable_ms, r.timings.d2h_finalize_ms,
                b.total_ms, b.link_compressed_ms, b.gzip_ms, b.patch_crc_write_ms, core_ms);
        }
        std::printf("[gpucc-kernel-ld BENCH%s] objs=%u relocs=%u kallsyms=%u | BEST=%.2f ms | AVG=%.2f ms\n",
            in_memory ? " IN-MEMORY" : " DISK",
            best_res.num_objects, best_res.num_relocs, best_res.num_kallsyms,
            best_total, sum_total / bench_iters);
        return 0;
    }

    KernelLinkResult res;
    BzImageTimings bzt{};
    double write_elf_ms = 0, total_wall = 0;
    if (!run_once(true, res, bzt, write_elf_ms, total_wall)) {
        std::fprintf(stderr, "[gpucc-kernel-ld ERROR] %s\n", err.c_str());
        return 1;
    }

    if (show_timing) {
        std::printf(
            "[gpucc-kernel-ld] objs=%u in_secs=%u relocs=%u kallsyms=%u elf=%.2fMB\n"
            "  vmlinux link : %.2f ms (mmap=%.2f parse=%.2f layout=%.2f stage+h2d=%.2f gpu_reloc=%.2f gpu_kallsyms=%.2f gpu_sorttable=%.2f d2h=%.2f)\n",
            res.num_objects, res.num_input_sections, res.num_relocs, res.num_kallsyms,
            (double)res.elf_size / (1024.0 * 1024.0),
            res.timings.total_ms, res.timings.mmap_ms, res.timings.parse_ms, res.timings.layout_ms,
            res.timings.stage_h2d_ms, res.timings.gpu_reloc_ms, res.timings.gpu_kallsyms_ms,
            res.timings.gpu_sorttable_ms, res.timings.d2h_finalize_ms);
        if (!out_elf_path.empty()) std::printf("  write vmlinux: %.2f ms\n", write_elf_ms);
        if (!out_bzimage_path.empty()) {
            std::printf("  bzImage build: %.2f ms (link_comp=%.2f fused_gz_crc=%.2f write=%.2f)\n",
                bzt.total_ms, bzt.link_compressed_ms, bzt.gzip_ms, bzt.patch_crc_write_ms);
        }
        std::printf("  TOTAL WALL   : %.2f ms\n", total_wall);
    }
    return 0;
}
