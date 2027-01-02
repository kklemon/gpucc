#include "daemon/daemon_link_cache.hpp"
#include "daemon/image_replay_cache.hpp"
#include "host/elf/ar_reader.hpp"
#include "linker/kernel/fast_bzimage.hpp"
#include "linker/kernel/gpu_kernel_link.hpp"
#include "linker/kernel/incremental_kernel_link.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace gpucc::klink;
using namespace gpucc::replay;

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        g_failures++; \
        return false; \
    } \
} while (0)

bool write_text(const fs::path& p, const std::string& text) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(text.data(), (std::streamsize)text.size());
    return ofs.good();
}

bool read_bytes(const fs::path& p, std::vector<uint8_t>& out) {
    return host_elf::read_whole_file(p.string(), out);
}

bool files_identical(const fs::path& a, const fs::path& b) {
    std::vector<uint8_t> ba, bb;
    if (!read_bytes(a, ba) || !read_bytes(b, bb)) return false;
    return ba.size() == bb.size() && std::memcmp(ba.data(), bb.data(), ba.size()) == 0;
}

mode_t file_mode_bits(const fs::path& p) {
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0) return 0;
    return st.st_mode & 0777;
}

int run_proc(const std::vector<std::string>& args, const std::vector<std::pair<std::string, std::string>>& extra_env = {}, std::string* stderr_out = nullptr) {
    int err_pipe[2] = {-1, -1};
    if (stderr_out) {
        if (::pipe(err_pipe) != 0) return -1;
    }
    pid_t pid = ::fork();
    if (pid == 0) {
        if (stderr_out) {
            ::close(err_pipe[0]);
            ::dup2(err_pipe[1], STDERR_FILENO);
            ::close(err_pipe[1]);
        }
        for (const auto& kv : extra_env) {
            if (kv.second.empty() && kv.first.size() > 0 && kv.first[0] == '!') {
                ::unsetenv(kv.first.c_str() + 1);
            } else {
                ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
            }
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        _exit(127);
    }
    if (stderr_out) {
        ::close(err_pipe[1]);
        char buf[4096];
        stderr_out->clear();
        ssize_t r;
        while ((r = ::read(err_pipe[0], buf, sizeof(buf))) > 0) {
            stderr_out->append(buf, (size_t)r);
        }
        ::close(err_pipe[0]);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

bool compile_c_to_obj(const std::string& gpucc_bin, const fs::path& src, const fs::path& obj) {
    std::vector<std::string> args = {
        gpucc_bin, "-c", "-mcmodel=kernel", "-mno-sse", "-mno-red-zone",
        src.string(), "-o", obj.string()
    };
    return run_proc(args) == 0;
}

// Copy arch/x86/boot from read-only /tmp/linux-boot into an isolated writable tree
bool copy_boot_tree(const fs::path& dst_tree) {
    fs::path src_boot("/tmp/linux-boot/arch/x86/boot");
    if (!fs::exists(src_boot / "setup.bin")) return false;
    std::error_code ec;
    fs::create_directories(dst_tree / "arch/x86/boot/compressed", ec);
    fs::copy(src_boot, dst_tree / "arch/x86/boot",
             fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    return !ec && fs::exists(dst_tree / "arch/x86/boot/setup.bin");
}

static const char* kMinimalKernelLds = R"LDS(
OUTPUT_FORMAT("elf64-x86-64")
OUTPUT_ARCH(i386:x86-64)
ENTRY(_start)
PHDRS {
    text PT_LOAD FLAGS(5);
    data PT_LOAD FLAGS(6);
    note PT_NOTE FLAGS(0);
}
SECTIONS {
    . = 0xffffffff81000000;
    _text = .;
    _stext = .;
    .text : AT(ADDR(.text) - 0xffffffff80000000) {
        *(.text .text.*)
    } :text
    _etext = .;
    . = ALIGN(4096);
    __start_rodata = .;
    .rodata : AT(ADDR(.rodata) - 0xffffffff80000000) {
        *(.rodata .rodata.*)
    } :text
    __end_rodata = .;
    .notes : AT(ADDR(.notes) - 0xffffffff80000000) {
        *(.note.gnu.build-id)
    } :text :note
    . = ALIGN(4096);
    _data = .;
    .data : AT(ADDR(.data) - 0xffffffff80000000) {
        *(.data .data.*)
    } :data
    _edata = .;
    __bss_start = .;
    .bss : AT(ADDR(.bss) - 0xffffffff80000000) {
        *(.bss .bss.* COMMON)
    } :data
    _end = .;
    /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note.GNU-stack) }
}
)LDS";

// ============================================================================
// TEST 1: BzImageCache validation bug fix (same-size in-place edit detection!)
// ============================================================================
bool test_bzimage_cache_validation(const fs::path& work) {
    std::printf("--- Test 1: BzImageCache validation (setup.bin / compressed/*.o / lds) ---\n");
    fs::path tree = work / "boot_val_tree";
    CHECK(copy_boot_tree(tree), "copy_boot_tree failed");

    std::string err;
    BootTreeStamp s1{}, s2{}, s3{}, s4{};
    CHECK(validate_and_stamp_boot_tree(tree.string(), s1, err), ("stamp s1 failed: " + err).c_str());
    CHECK(s1.valid, "s1 must be valid");

    // Create a minimal dummy vmlinux buffer to package
    std::vector<uint8_t> dummy_vm(4096, 0x42);
    BzImageVmlinuxInfo vo{0xffffffff81000000ULL, 0xffffffff81001000ULL, 0xffffffff81002000ULL, 0xffffffff81003000ULL};
    fs::path bz1 = work / "bz1";
    fs::path bz2 = work / "bz2";
    CHECK(build_linux_bzimage(dummy_vm.data(), dummy_vm.size(), vo, tree.string(), bz1.string(), nullptr, err),
          ("bz1 failed: " + err).c_str());

    // Mutate a reserved padding byte in setup.bin IN-PLACE with EXACT SAME FILE SIZE (same jiffy!)
    {
        fs::path setup_p = tree / "arch/x86/boot/setup.bin";
        int fd = ::open(setup_p.c_str(), O_RDWR);
        CHECK(fd >= 0, "open setup.bin failed");
        uint8_t b = 0;
        CHECK(::pread(fd, &b, 1, 0x1e0) == 1, "pread setup.bin failed");
        b ^= 0x5Au;
        CHECK(::pwrite(fd, &b, 1, 0x1e0) == 1, "pwrite setup.bin failed");
        ::close(fd);
    }

    CHECK(validate_and_stamp_boot_tree(tree.string(), s2, err), ("stamp s2 failed: " + err).c_str());
    CHECK(s2.digest_lo != s1.digest_lo || s2.digest_hi != s1.digest_hi,
          "Same-size in-place setup.bin edit MUST change boot tree stamp!");

    CHECK(build_linux_bzimage(dummy_vm.data(), dummy_vm.size(), vo, tree.string(), bz2.string(), nullptr, err),
          ("bz2 failed: " + err).c_str());
    CHECK(!files_identical(bz1, bz2), "bzImage MUST reflect same-size setup.bin edit!");

    // Mutate compressed/vmlinux.lds with same size (change a comment char)
    {
        fs::path clds = tree / "arch/x86/boot/compressed/vmlinux.lds";
        std::vector<uint8_t> raw;
        CHECK(read_bytes(clds, raw) && raw.size() > 16, "read compressed/vmlinux.lds failed");
        // Append trailing space then replace last newline with space to keep exact size
        raw.back() = (raw.back() == ' ') ? '\n' : ' ';
        int fd = ::open(clds.c_str(), O_WRONLY);
        CHECK(fd >= 0 && ::pwrite(fd, raw.data(), raw.size(), 0) == (ssize_t)raw.size(), "write clds failed");
        ::close(fd);
    }
    CHECK(validate_and_stamp_boot_tree(tree.string(), s3, err), ("stamp s3 failed: " + err).c_str());
    CHECK(s3.digest_lo != s2.digest_lo || s3.digest_hi != s2.digest_hi,
          "Same-size compressed/vmlinux.lds edit MUST change boot tree stamp!");

    // Remove an optional compressed/*.o file (acpi.o or early_serial_console.o) and verify detection!
    fs::path opt_obj = tree / "arch/x86/boot/compressed/acpi.o";
    if (!fs::exists(opt_obj)) {
        opt_obj = tree / "arch/x86/boot/compressed/early_serial_console.o";
    }
    if (fs::exists(opt_obj)) {
        fs::remove(opt_obj);
        CHECK(validate_and_stamp_boot_tree(tree.string(), s4, err), ("stamp s4 failed: " + err).c_str());
        CHECK(s4.digest_lo != s3.digest_lo || s4.digest_hi != s3.digest_hi,
              "Disappearing optional compressed/*.o MUST change boot tree stamp!");
    }

    std::printf("  [PASS] Test 1: BzImageCache validation passed!\n");
    return true;
}

// ============================================================================
// TEST 2: Incremental Kernel Linker (`patch`) — 2-object cross-TU + 65,535B boundary
//         A -> B (same-size + boundary) -> C (resize fallback) -> failed -> B -> A
// ============================================================================
bool test_incremental_kernel_linker(const std::string& gpucc_bin, const fs::path& work) {
    std::printf("--- Test 2: Persistent Incremental Kernel Linker (patch) ---\n");
    fs::path dir = work / "inc_test";
    fs::create_directories(dir);
    fs::path boot_tree = dir / "tree";
    CHECK(copy_boot_tree(boot_tree), "copy_boot_tree failed");

    fs::path lds_path = dir / "kernel.lds";
    CHECK(write_text(lds_path, kMinimalKernelLds), "write lds failed");

    // b.c stays constant: calls helper_a() and reads g_val from a.c!
    fs::path b_c = dir / "b.c";
    fs::path b_o = dir / "b.o";
    CHECK(write_text(b_c, R"C(
extern unsigned int helper_a(unsigned int x);
extern unsigned int g_val;
extern const unsigned char big_blob[70000];

unsigned int helper_b(unsigned int y) {
    return helper_a(y + g_val) + (unsigned int)big_blob[65534] + (unsigned int)big_blob[65536];
}

void _start(void) {
    volatile unsigned int r = helper_b(7u);
    (void)r;
}
)C"), "write b.c failed");
    CHECK(compile_c_to_obj(gpucc_bin, b_c, b_o), "compile b.c failed");

    auto make_a_src = [](uint32_t magic, uint8_t b_lo, uint8_t b_hi, bool grow_section, bool add_extra_reloc) {
        std::string s = "extern unsigned int helper_b(unsigned int y);\n";
        s += "unsigned int g_val = " + std::to_string(magic) + "u;\n";
        // 70,000-byte .rodata array straddling the 65,535-byte stored-DEFLATE block boundary!
        s += "const unsigned char big_blob[70000] = { [0] = 1, [65534] = " +
             std::to_string((unsigned)b_lo) + ", [65535] = 7, [65536] = " +
             std::to_string((unsigned)b_hi) + ", [69999] = 9 };\n";
        s += "unsigned int helper_a(unsigned int x) {\n";
        s += "    unsigned int v = x ^ " + std::to_string(magic) + "u;\n";
        if (add_extra_reloc) {
            s += "    v += g_val;\n";
        }
        if (grow_section) {
            // Grow .text significantly past any alignment padding!
            for (int i = 0; i < 64; ++i) {
                s += "    v = (v * 33u) ^ " + std::to_string(i + 1) + "u;\n";
            }
        }
        s += "    return v;\n";
        s += "}\n";
        return s;
    };

    fs::path a_c = dir / "a.c";
    fs::path a_o_A = dir / "a_A.o";
    fs::path a_o_B = dir / "a_B.o";
    fs::path a_o_C = dir / "a_C.o";
    fs::path a_o_C2 = dir / "a_C2.o";
    fs::path a_o_bad = dir / "a_bad.o";

    CHECK(write_text(a_c, make_a_src(0x11223344u, 0x11u, 0x22u, false, false)), "write a_A.c");
    CHECK(compile_c_to_obj(gpucc_bin, a_c, a_o_A), "compile a_A.c");

    CHECK(write_text(a_c, make_a_src(0x55667788u, 0xAAu, 0xBBu, false, false)), "write a_B.c");
    CHECK(compile_c_to_obj(gpucc_bin, a_c, a_o_B), "compile a_B.c");

    CHECK(write_text(a_c, make_a_src(0x12345678u, 0x33u, 0x44u, true, false)), "write a_C.c");
    CHECK(compile_c_to_obj(gpucc_bin, a_c, a_o_C), "compile a_C.c");

    CHECK(write_text(a_c, make_a_src(0x87654321u, 0xCCu, 0xDDu, true, false)), "write a_C2.c");
    CHECK(compile_c_to_obj(gpucc_bin, a_c, a_o_C2), "compile a_C2.c");

    // Bad object referencing an undefined symbol (same section sizes as C!)
    CHECK(write_text(a_c, R"C(
extern unsigned int nonexistent_undef_sym(unsigned int x);
unsigned int g_val = 0x12345678u;
const unsigned char big_blob[70000] = { [0] = 1, [65534] = 1, [65535] = 7, [65536] = 2, [69999] = 9 };
unsigned int helper_a(unsigned int x) { return nonexistent_undef_sym(x); }
)C"), "write a_bad.c");
    CHECK(compile_c_to_obj(gpucc_bin, a_c, a_o_bad), "compile a_bad.c");

    std::vector<uint8_t> buf_b, buf_A, buf_B, buf_C, buf_C2, buf_bad;
    CHECK(read_bytes(b_o, buf_b) && read_bytes(a_o_A, buf_A) && read_bytes(a_o_B, buf_B) &&
          read_bytes(a_o_C, buf_C) && read_bytes(a_o_C2, buf_C2) && read_bytes(a_o_bad, buf_bad),
          "read compiled objects failed");

    auto make_opts = [&](const std::vector<uint8_t>& abuf) {
        KernelLinkOptions o;
        o.lds_path = lds_path.string();
        o.max_page_size = 0x1000;
        o.build_id_sha1 = true;
        o.enable_kallsyms = false;
        o.enable_sorttable = false;
        o.emit_symtab = true;
        o.reuse_pinned_out = false;
        o.memory_objects.push_back({"b.o", buf_b.data(), buf_b.size(), true, -1, nullptr});
        o.memory_objects.push_back({"a.o", abuf.data(), abuf.size(), true, -1, nullptr});
        return o;
    };

    auto run_fresh_full = [&](const std::vector<uint8_t>& abuf, const fs::path& vm_out, const fs::path& bz_out,
                              IncrementalLinkPlan* cap_plan = nullptr, BzImagePackedLayout* cap_bz = nullptr) -> bool {
        KernelLinkOptions o = make_opts(abuf);
        o.capture_plan_out = cap_plan;
        KernelLinkResult res;
        std::string err;
        if (!gpu_kernel_link(o, res, err)) {
            std::fprintf(stderr, "full link error: %s\n", err.c_str());
            return false;
        }
        int fd = ::open(vm_out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0755);
        if (fd < 0) return false;
        ssize_t w = ::write(fd, res.elf_ptr, res.elf_size);
        ::close(fd);
        if (w != (ssize_t)res.elf_size) return false;

        BzImageVmlinuxInfo vo{
            res.symbols["_text"], res.symbols["__start_rodata"],
            res.symbols["__bss_start"], res.symbols["_end"]
        };
        return build_linux_bzimage(res.elf_ptr, res.elf_size, vo, boot_tree.string(),
                                   bz_out.string(), nullptr, err, 0, cap_bz, cap_bz != nullptr);
    };

    IncrementalLinkCache::instance().clear();

    // 1. State A: fresh full link & store base plan
    fs::path vm_A = dir / "vm_A", bz_A = dir / "bz_A";
    IncrementalLinkPlan plan_A;
    BzImagePackedLayout bzl_A;
    CHECK(run_fresh_full(buf_A, vm_A, bz_A, &plan_A, &bzl_A), "fresh full link A failed");
    std::vector<uint8_t> vm_A_bytes;
    CHECK(read_bytes(vm_A, vm_A_bytes), "read vm_A failed");
    IncrementalLinkCache::instance().store_full_plan(
        std::move(plan_A), vm_A.string(), vm_A_bytes.data(), vm_A_bytes.size(), bz_A.string(), &bzl_A);

    // 2. State A -> B (same-size edit straddling 65,535-byte DEFLATE block boundary!)
    fs::path vm_B_ref = dir / "vm_B_ref", bz_B_ref = dir / "bz_B_ref";
    CHECK(run_fresh_full(buf_B, vm_B_ref, bz_B_ref), "fresh full link B failed");

    fs::path vm_B_inc = dir / "vm_B_inc", bz_B_inc = dir / "bz_B_inc";
    IncrementalPatchReport rep{};
    std::string err;
    PatchOutcome outB = IncrementalLinkCache::instance().try_patch_and_publish(
        make_opts(buf_B), vm_B_inc.string(), boot_tree.string(), bz_B_inc.string(), rep, err);
    CHECK(outB == PatchOutcome::Patched, ("A->B MUST hit Patched, got fallback=" + rep.fallback_reason + " err=" + err).c_str());
    CHECK(rep.dirty_objs == 1, "A->B must have exactly 1 dirty obj");
    CHECK(rep.crc_blocks_rebuilt >= 2, "A->B straddling 65535B boundary must rebuild >=2 DEFLATE blocks");
    CHECK(files_identical(vm_B_inc, vm_B_ref), "A->B patched vmlinux MUST match fresh full link byte-for-byte!");
    CHECK(files_identical(bz_B_inc, bz_B_ref), "A->B patched bzImage MUST match fresh full link byte-for-byte!");
    CHECK(!files_identical(vm_B_inc, vm_A), "B must differ from A!");
    CHECK(file_mode_bits(vm_B_inc) == 0755 && file_mode_bits(bz_B_inc) == 0644, "modes must be 0755/0644");

    // 3. State B -> C (section-growing edit -> MUST explicitly fall back!)
    fs::path vm_C_ref = dir / "vm_C_ref", bz_C_ref = dir / "bz_C_ref";
    CHECK(run_fresh_full(buf_C, vm_C_ref, bz_C_ref), "fresh full link C failed");

    fs::path vm_C_inc = dir / "vm_C_inc", bz_C_inc = dir / "bz_C_inc";
    PatchOutcome outC = IncrementalLinkCache::instance().try_patch_and_publish(
        make_opts(buf_C), vm_C_inc.string(), boot_tree.string(), bz_C_inc.string(), rep, err);
    CHECK(outC == PatchOutcome::Fallback, "B->C growing section MUST fall back");
    CHECK(rep.fallback_reason == "section_layout_changed",
          ("Expected section_layout_changed, got: " + rep.fallback_reason).c_str());

    // Store C's full plan (just like linker.cpp does after fallback)
    IncrementalLinkPlan plan_C;
    BzImagePackedLayout bzl_C;
    CHECK(run_fresh_full(buf_C, vm_C_inc, bz_C_inc, &plan_C, &bzl_C), "full fallback C failed");
    std::vector<uint8_t> vm_C_bytes;
    CHECK(read_bytes(vm_C_inc, vm_C_bytes), "read vm_C failed");
    IncrementalLinkCache::instance().store_full_plan(
        std::move(plan_C), vm_C_inc.string(), vm_C_bytes.data(), vm_C_bytes.size(), bz_C_inc.string(), &bzl_C);
    CHECK(files_identical(vm_C_inc, vm_C_ref) && files_identical(bz_C_inc, bz_C_ref), "C must match ref");

    // 4. Failed link (undefined symbol) AND failed publication (read-only dir) MUST preserve plan C!
    PatchOutcome outBad = IncrementalLinkCache::instance().try_patch_and_publish(
        make_opts(buf_bad), vm_C_inc.string(), boot_tree.string(), bz_C_inc.string(), rep, err);
    CHECK(outBad == PatchOutcome::Fallback || outBad == PatchOutcome::LinkError,
          "bad link must not succeed");

    // Unwritable destination (non-existent parent dir — fails even under root/CAP_DAC_OVERRIDE!)
    fs::path ro_dir = dir / "nonexistent_ro_out";
    fs::path vm_ro = dir / "vm_ro_ok";
    fs::path bz_ro = ro_dir / "bz_ro_fail";
    PatchOutcome outRo = IncrementalLinkCache::instance().try_patch_and_publish(
        make_opts(buf_C2), vm_ro.string(), boot_tree.string(), bz_ro.string(), rep, err);
    CHECK(outRo == PatchOutcome::LinkError, "unwritable bzImage dir MUST return LinkError");
    CHECK(!fs::exists(vm_ro), "failed second output MUST NOT publish first output!");

    // 5. After both failures, C -> C2 MUST still hit Patched and match fresh C2 byte-for-byte!
    fs::path vm_C2_ref = dir / "vm_C2_ref", bz_C2_ref = dir / "bz_C2_ref";
    CHECK(run_fresh_full(buf_C2, vm_C2_ref, bz_C2_ref), "fresh full link C2 failed");

    fs::path vm_C2_inc = dir / "vm_C2_inc", bz_C2_inc = dir / "bz_C2_inc";
    // Also test non-reflink copy fallback (`GPUCC_FORCE_NO_REFLINK=1`) on C -> C2!
    ::setenv("GPUCC_FORCE_NO_REFLINK", "1", 1);
    PatchOutcome outC2 = IncrementalLinkCache::instance().try_patch_and_publish(
        make_opts(buf_C2), vm_C2_inc.string(), boot_tree.string(), bz_C2_inc.string(), rep, err);
    ::unsetenv("GPUCC_FORCE_NO_REFLINK");
    CHECK(outC2 == PatchOutcome::Patched, ("C->C2 after failures MUST hit Patched: " + rep.fallback_reason + " " + err).c_str());
    CHECK(rep.bytes_cloned == 0 && rep.bytes_copied > 0, "GPUCC_FORCE_NO_REFLINK=1 must use checked copy");
    CHECK(files_identical(vm_C2_inc, vm_C2_ref), "C->C2 vmlinux MUST match fresh full link byte-for-byte!");
    CHECK(files_identical(bz_C2_inc, bz_C2_ref), "C->C2 bzImage MUST match fresh full link byte-for-byte!");

    IncrementalLinkCache::instance().clear();
    std::printf("  [PASS] Test 2: Incremental kernel linker (A->B boundary->C fallback->fail->C2 copy) passed!\n");
    return true;
}

// ============================================================================
// TEST 3: End-to-End Daemon Completed-Image Replay (`GPUCC_EXPERIMENTS=replay`)
// ============================================================================
bool test_daemon_image_replay(const std::string& gpucc_bin, const std::string& client_bin, const fs::path& work) {
    std::printf("--- Test 3: Completed-Image Replay Cache (GPUCC_EXPERIMENTS=replay) ---\n");
    fs::path dir = work / "replay_test";
    fs::path src_dir = dir / "src";
    fs::path out_dir = dir / "out";
    fs::create_directories(src_dir);
    fs::create_directories(out_dir);
    fs::path boot_tree = dir / "tree";
    CHECK(copy_boot_tree(boot_tree), "copy_boot_tree failed");

    fs::path lds_path = dir / "kernel.lds";
    CHECK(write_text(lds_path, kMinimalKernelLds), "write lds failed");

    fs::path src_a = src_dir / "a.c";
    fs::path src_ext = src_dir / "ext.c";
    fs::path ext_o = dir / "ext.o";
    CHECK(write_text(src_a, R"C(
extern unsigned int ext_fn(void);
void _start(void) { volatile unsigned int x = ext_fn() + 0x1234u; (void)x; }
)C"), "write a.c failed");
    CHECK(write_text(src_ext, "unsigned int ext_fn(void) { return 0x11111111u; }\n"), "write ext.c failed");
    CHECK(compile_c_to_obj(gpucc_bin, src_ext, ext_o), "compile ext.c failed");

    // Start private daemon with GPUCC_EXPERIMENTS=manifest,replay
    std::string sock = (dir / "replay.sock").string();
    std::vector<std::pair<std::string, std::string>> replay_env = {
        {"GPUCC_EXPERIMENTS", "manifest,replay"},
        {"GPUCC_TRACE", "1"},
        {"GPUCC_DAEMON_BIN", gpucc_bin},
        {"GPUCC_CACHE_DIR", (work / "cache_replay").string()},
        {"GPUCC_MINIGAS_CACHE_DIR", (work / "minigas_replay").string()},
    };
    fs::create_directories(work / "cache_replay");
    fs::create_directories(work / "minigas_replay");

    auto stop_daemon = [&]() {
        run_proc({client_bin, "--daemon-stop", "--daemon-sock", sock}, replay_env);
    };

    auto invoke_replay = [&](const fs::path& vm, const fs::path& bz, std::string& serr, bool no_reflink = false) -> int {
        auto env = replay_env;
        if (no_reflink) env.push_back({"GPUCC_FORCE_NO_REFLINK", "1"});
        std::vector<std::string> args = {
            client_bin, "--daemon-sock", sock,
            "--gpu-ld", "-T", lds_path.string(),
            "--linux-tree", boot_tree.string(),
            "--emit-bzimage", bz.string(),
            "-o", vm.string(),
            "-mcmodel=kernel", "-mno-sse", "-mno-red-zone",
            src_a.string(), ext_o.string()
        };
        return run_proc(args, env, &serr);
    };

    auto invoke_fresh_standalone = [&](const fs::path& vm, const fs::path& bz) -> int {
        std::vector<std::pair<std::string, std::string>> env = {
            {"GPUCC_EXPERIMENTS", "none"},
            {"GPUCC_NO_TU_CACHE", "1"},
            {"GPUCC_CACHE_DIR", (work / "cache_ref").string()},
            {"GPUCC_MINIGAS_CACHE_DIR", (work / "minigas_ref").string()},
        };
        fs::create_directories(work / "cache_ref");
        fs::create_directories(work / "minigas_ref");
        std::vector<std::string> args = {
            gpucc_bin,
            "--gpu-ld", "-T", lds_path.string(),
            "--linux-tree", boot_tree.string(),
            "--emit-bzimage", bz.string(),
            "-o", vm.string(),
            "-mcmodel=kernel", "-mno-sse", "-mno-red-zone",
            src_a.string(), ext_o.string()
        };
        return run_proc(args, env);
    };

    // Baseline reference build
    fs::path vm_ref1 = out_dir / "vm_ref1", bz_ref1 = out_dir / "bz_ref1";
    CHECK(invoke_fresh_standalone(vm_ref1, bz_ref1) == 0, "fresh standalone ref1 failed");

    // 1. Warmup miss (populates replay cache)
    fs::path vm1 = out_dir / "vmlinux", bz1 = out_dir / "bzImage";
    std::string serr;
    CHECK(invoke_replay(vm1, bz1, serr) == 0, ("replay warmup failed: " + serr).c_str());
    CHECK(files_identical(vm1, vm_ref1) && files_identical(bz1, bz_ref1), "warmup outputs must match ref1");

    // 2. Delete ONLY vmlinux (sibling bzImage still exists) -> MUST hit PRE-COMPILE replay & recreate both!
    fs::remove(vm1);
    CHECK(invoke_replay(vm1, bz1, serr) == 0, ("replay after deleting vm1 failed: " + serr).c_str());
    CHECK(serr.find("[TRACE-REPLAY] PRE-COMPILE HIT") != std::string::npos,
          ("Expected PRE-COMPILE HIT after deleting vmlinux, got: " + serr).c_str());
    CHECK(files_identical(vm1, vm_ref1) && files_identical(bz1, bz_ref1), "replay after single delete must match ref1");
    CHECK(file_mode_bits(vm1) == 0755 && file_mode_bits(bz1) == 0644, "replay modes must be 0755/0644");

    // 3. Mutate user output files -> replay MUST restore clean bytes (CoW isolation!)
    {
        int fd = ::open(vm1.c_str(), O_RDWR);
        uint8_t bad = 0xAA;
        CHECK(fd >= 0 && ::pwrite(fd, &bad, 1, 0) == 1, "mutate vm1 failed");
        ::close(fd);
        int fd2 = ::open(bz1.c_str(), O_RDWR);
        CHECK(fd2 >= 0 && ::pwrite(fd2, &bad, 1, 0) == 1, "mutate bz1 failed");
        ::close(fd2);
    }
    CHECK(invoke_replay(vm1, bz1, serr) == 0, ("replay after mutation failed: " + serr).c_str());
    CHECK(serr.find("[TRACE-REPLAY] PRE-COMPILE HIT") != std::string::npos, "Expected PRE-COMPILE HIT after mutation");
    CHECK(files_identical(vm1, vm_ref1) && files_identical(bz1, bz_ref1), "replay MUST restore clean bytes after mutation!");

    // 4. Change output paths -> MUST STILL HIT replay!
    fs::path vm_alt = out_dir / "vmlinux_alt", bz_alt = out_dir / "bzImage_alt";
    CHECK(invoke_replay(vm_alt, bz_alt, serr) == 0, ("replay alt paths failed: " + serr).c_str());
    CHECK(serr.find("[TRACE-REPLAY] PRE-COMPILE HIT") != std::string::npos, "Expected PRE-COMPILE HIT for alt output paths");
    CHECK(files_identical(vm_alt, vm_ref1) && files_identical(bz_alt, bz_ref1), "alt path outputs must match ref1");

    // 5. Unwritable destination dir for bzImage -> MUST fail cleanly WITHOUT publishing vm or poisoning cache!
    fs::path ro_dir = out_dir / "nonexistent_ro_bz";
    fs::path vm_should_not_exist = out_dir / "vm_no_partial";
    fs::path bz_fail = ro_dir / "bz_fail";
    int ro_rc = invoke_replay(vm_should_not_exist, bz_fail, serr);
    CHECK(ro_rc != 0, "unwritable bzImage dir MUST fail");
    CHECK(!fs::exists(vm_should_not_exist), "failed bzImage publish MUST NOT publish vmlinux!");

    // Next valid replay MUST STILL HIT (zero poisoning!)
    fs::remove(vm1); fs::remove(bz1);
    CHECK(invoke_replay(vm1, bz1, serr) == 0, ("replay after ro failure failed: " + serr).c_str());
    CHECK(serr.find("[TRACE-REPLAY] PRE-COMPILE HIT") != std::string::npos, "Expected PRE-COMPILE HIT after ro failure");
    CHECK(files_identical(vm1, vm_ref1) && files_identical(bz1, bz_ref1), "outputs after ro failure must match ref1");

    // 6. Modify external .o WITHOUT changing size -> MUST INVALIDATE replay!
    CHECK(write_text(src_ext, "unsigned int ext_fn(void) { return 0x22222222u; }\n"), "rewrite ext.c failed");
    CHECK(compile_c_to_obj(gpucc_bin, src_ext, ext_o), "recompile ext.o failed");
    fs::path vm_ref2 = out_dir / "vm_ref2", bz_ref2 = out_dir / "bz_ref2";
    CHECK(invoke_fresh_standalone(vm_ref2, bz_ref2) == 0, "fresh ref2 failed");
    CHECK(!files_identical(vm_ref2, vm_ref1), "ref2 must differ from ref1");

    fs::remove(vm1); fs::remove(bz1);
    CHECK(invoke_replay(vm1, bz1, serr) == 0, ("replay after ext.o edit failed: " + serr).c_str());
    CHECK(serr.find("[TRACE-REPLAY] PRE-COMPILE HIT") == std::string::npos,
          "Same-size external .o edit MUST invalidate PRE-COMPILE replay!");
    CHECK(files_identical(vm1, vm_ref2) && files_identical(bz1, bz_ref2), "outputs after ext.o edit must match ref2");

    // 7. Modify setup.bin WITHOUT changing size -> MUST INVALIDATE replay!
    {
        fs::path setup_p = boot_tree / "arch/x86/boot/setup.bin";
        int fd = ::open(setup_p.c_str(), O_RDWR);
        uint8_t b = 0;
        CHECK(fd >= 0 && ::pread(fd, &b, 1, 0x1e1) == 1, "pread setup.bin");
        b ^= 0x33u;
        CHECK(::pwrite(fd, &b, 1, 0x1e1) == 1, "pwrite setup.bin");
        ::close(fd);
    }
    fs::path vm_ref3 = out_dir / "vm_ref3", bz_ref3 = out_dir / "bz_ref3";
    CHECK(invoke_fresh_standalone(vm_ref3, bz_ref3) == 0, "fresh ref3 failed");
    CHECK(!files_identical(bz_ref3, bz_ref2), "bz_ref3 must differ from bz_ref2");

    fs::remove(vm1); fs::remove(bz1);
    CHECK(invoke_replay(vm1, bz1, serr) == 0, ("replay after setup.bin edit failed: " + serr).c_str());
    CHECK(serr.find("[TRACE-REPLAY] PRE-COMPILE HIT") == std::string::npos,
          "Same-size setup.bin edit MUST invalidate replay!");
    CHECK(files_identical(vm1, vm_ref3) && files_identical(bz1, bz_ref3), "outputs after setup.bin edit must match ref3");

    // 8. Modify linker script -T WITHOUT changing size -> MUST INVALIDATE replay!
    {
        std::string lds_mod = kMinimalKernelLds;
        auto pos = lds_mod.find("0xffffffff81000000");
        CHECK(pos != std::string::npos, "find base addr in lds");
        lds_mod.replace(pos, 18, "0xffffffff81001000"); // exact same length!
        CHECK(write_text(lds_path, lds_mod), "rewrite lds");
    }
    fs::path vm_ref4 = out_dir / "vm_ref4", bz_ref4 = out_dir / "bz_ref4";
    CHECK(invoke_fresh_standalone(vm_ref4, bz_ref4) == 0, "fresh ref4 failed");
    CHECK(!files_identical(vm_ref4, vm_ref3), "vm_ref4 must differ from vm_ref3");

    fs::remove(vm1); fs::remove(bz1);
    CHECK(invoke_replay(vm1, bz1, serr) == 0, ("replay after lds edit failed: " + serr).c_str());
    CHECK(serr.find("[TRACE-REPLAY] PRE-COMPILE HIT") == std::string::npos,
          "Same-size linker script edit MUST invalidate replay!");
    CHECK(files_identical(vm1, vm_ref4) && files_identical(bz1, bz_ref4), "outputs after lds edit must match ref4");

    // 9. Modify a.c WITHOUT changing size -> MUST INVALIDATE replay!
    CHECK(write_text(src_a, R"C(
extern unsigned int ext_fn(void);
void _start(void) { volatile unsigned int x = ext_fn() + 0x5678u; (void)x; }
)C"), "rewrite a.c failed");
    fs::path vm_ref5 = out_dir / "vm_ref5", bz_ref5 = out_dir / "bz_ref5";
    CHECK(invoke_fresh_standalone(vm_ref5, bz_ref5) == 0, "fresh ref5 failed");
    CHECK(!files_identical(vm_ref5, vm_ref4), "vm_ref5 must differ from vm_ref4");

    fs::remove(vm1); fs::remove(bz1);
    CHECK(invoke_replay(vm1, bz1, serr) == 0, ("replay after a.c edit failed: " + serr).c_str());
    CHECK(serr.find("[TRACE-REPLAY] PRE-COMPILE HIT") == std::string::npos,
          "Same-size a.c edit MUST invalidate replay!");
    CHECK(files_identical(vm1, vm_ref5) && files_identical(bz1, bz_ref5), "outputs after a.c edit must match ref5");

    stop_daemon();
    std::printf("  [PASS] Test 3: End-to-end daemon replay cache passed!\n");
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <gpucc_bin> <gpucc_client_bin>\n", argv[0]);
        return 1;
    }
    std::string gpucc_bin = argv[1];
    std::string client_bin = argv[2];

    fs::path work = fs::path("/tmp") / ("gpucc_replay_patch_test_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);

    bool ok1 = test_bzimage_cache_validation(work);
    bool ok2 = test_incremental_kernel_linker(gpucc_bin, work);
    bool ok3 = test_daemon_image_replay(gpucc_bin, client_bin, work);

    fs::remove_all(work, ec);

    if (!ok1 || !ok2 || !ok3 || g_failures > 0) {
        std::fprintf(stderr, "\n[TEST_REPLAY_PATCH] FAILED (failures=%d)\n", g_failures);
        return 1;
    }
    std::printf("\n[TEST_REPLAY_PATCH] ALL 3 SUITES PASSED!\n");
    return 0;
}
