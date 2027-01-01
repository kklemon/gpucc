#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace gpucc::klink {

// ============================================================
// Fast (< 3 ms) GPU-Accelerated Linux x86-64 bzImage Packager
// Replaces: objcopy + gzip -9 + mkpiggy + gcc + ld(compressed)
//           + objcopy + gcc(header.S) + ld(setup) + tools/build
// ============================================================

struct BzImageVmlinuxInfo {
    uint64_t vo_text = 0;
    uint64_t vo_start_rodata = 0;
    uint64_t vo_bss_start = 0;
    uint64_t vo_end = 0;
};

struct BzImageTimings {
    double gzip_ms = 0.0;
    double link_compressed_ms = 0.0;
    double patch_crc_write_ms = 0.0;
    double total_ms = 0.0;
};

struct GpuBzBlockCrc {
    uint32_t pay_crc;
    uint32_t bz_crc;
};

// GPU kernel launcher (defined in gpu_kernel_link.cu):
// Formats d_vmlinux[0..vmlinux_sz) into RFC 1952 65,535-byte stored gzip blocks in d_bz_body
// and computes per-block payload & header+payload IEEE 802.3 CRC32 directly in VRAM.
bool gpu_launch_bzimage_gzip_crc32(
    const uint8_t* d_vmlinux,
    size_t vmlinux_sz,
    uint8_t* d_bz_body,
    GpuBzBlockCrc* d_blk_crcs,
    void* cuda_stream,
    std::string& err);

// Build a bootable Linux bzImage directly from an in-memory stripped vmlinux ELF buffer.
bool build_linux_bzimage(
    const uint8_t* vmlinux_elf,
    size_t vmlinux_sz,
    const BzImageVmlinuxInfo& vo,
    const std::string& linux_tree_dir,
    const std::string& out_bzimage_path,
    BzImageTimings* timings_out,
    std::string& err,
    int num_threads = 0);

// GPU-native VRAM-direct bzImage builder:
// Reads complete vmlinux ELF directly from d_vmlinux in VRAM (0 host CPU gzip/CRC32 pass!),
// overlaps vmlinux D2H + vmlinux disk write (via optional on_vmlinux_ready_cb) with
// GPU stored-gzip/CRC32 + bzImage D2H + bzImage disk write on 2 non-blocking CUDA streams!
bool build_linux_bzimage_from_vram(
    const uint8_t* d_vmlinux,
    size_t vmlinux_sz,
    const BzImageVmlinuxInfo& vo,
    const std::string& linux_tree_dir,
    const std::string& out_bzimage_path,
    bool vmlinux_d2h_async_pending,
    std::function<void()> on_vmlinux_d2h_ready,
    BzImageTimings* timings_out,
    std::string& err,
    int num_threads = 0);

// Fast parallel IEEE 802.3 CRC32 (standard init=0xffffffff, final=^0xffffffff)
uint32_t fast_crc32_parallel(const uint8_t* data, size_t len, int num_threads = 0);
uint32_t crc32_combine_gf2(uint32_t crc1, uint32_t crc2, size_t len2);

} // namespace gpucc::klink
