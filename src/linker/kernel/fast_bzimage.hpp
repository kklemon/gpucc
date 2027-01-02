#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <sys/uio.h>
#include <vector>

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
    double vmlinux_write_ms = 0.0;
    double total_ms = 0.0;
    uint64_t bz_d2h_bytes = 0;
    bool used_writev = false;
    bool writev_chunked = false;
};

struct GpuBzBlockCrc {
    uint32_t pay_crc;
    uint32_t bz_crc;
};

// Extract checked iovec spans for raw ELF payload bytes falling inside stored-DEFLATE
// body byte range [chunk_beg, chunk_end) of `body_ptr[0..body_len)`.
// When validate_headers is true, validates every 5-byte RFC 1951 stored-block header
// whose final byte (hdr_rel + 4) lies in [chunk_beg, chunk_end).
inline bool build_stored_deflate_chunk_iovecs(
    const uint8_t* body_ptr,
    size_t body_len,
    size_t elf_size,
    size_t chunk_beg,
    size_t chunk_end,
    std::vector<struct iovec>& out_iovs,
    size_t& out_bytes,
    std::string& err,
    bool validate_headers = true)
{
    out_iovs.clear();
    out_bytes = 0;

    static constexpr size_t kBlockMax = 65535u;
    static constexpr size_t kBlockStride = kBlockMax + 5u;

    const size_t num_blocks = (elf_size == 0) ? 1u : ((elf_size - 1u) / kBlockMax + 1u);
    if (num_blocks > (std::numeric_limits<size_t>::max() - elf_size) / 5u) {
        err = "stored-DEFLATE size overflow";
        return false;
    }
    const size_t expected_body_len = elf_size + num_blocks * 5u;
    if (body_len != expected_body_len) {
        err = "stored-DEFLATE body length mismatch: got " + std::to_string(body_len) +
              ", expected " + std::to_string(expected_body_len);
        return false;
    }
    if (chunk_beg > chunk_end || chunk_end > body_len) {
        err = "stored-DEFLATE chunk range out of bounds";
        return false;
    }
    if (body_len > 0 && !body_ptr) {
        err = "stored-DEFLATE body pointer is null";
        return false;
    }
    if (chunk_beg == chunk_end) {
        return true;
    }

    const size_t b_start = chunk_beg / kBlockStride;
    const size_t b_end = std::min(num_blocks, (chunk_end - 1u) / kBlockStride + 1u);
    out_iovs.reserve(b_end - b_start);

    for (size_t b = b_start; b < b_end; ++b) {
        const size_t src_off = b * kBlockMax;
        const size_t blen = (elf_size > src_off) ? std::min(kBlockMax, elf_size - src_off) : 0u;
        const size_t hdr_rel = b * kBlockStride;
        const size_t pay_beg = hdr_rel + 5u;
        const size_t pay_end = pay_beg + blen;
        if (pay_end > body_len) {
            err = "stored-DEFLATE block bounds exceed body_len";
            return false;
        }
        if (validate_headers && (hdr_rel + 4u) >= chunk_beg && (hdr_rel + 4u) < chunk_end) {
            const uint8_t exp_hdr0 = (b + 1u == num_blocks) ? 0x01u : 0x00u;
            const uint8_t got_hdr0 = body_ptr[hdr_rel + 0u];
            const uint16_t got_len = static_cast<uint16_t>(body_ptr[hdr_rel + 1u]) |
                                     (static_cast<uint16_t>(body_ptr[hdr_rel + 2u]) << 8);
            const uint16_t got_nlen = static_cast<uint16_t>(body_ptr[hdr_rel + 3u]) |
                                      (static_cast<uint16_t>(body_ptr[hdr_rel + 4u]) << 8);
            const uint16_t exp_len = static_cast<uint16_t>(blen);
            const uint16_t exp_nlen = static_cast<uint16_t>(~exp_len);
            if (got_hdr0 != exp_hdr0 || got_len != exp_len || got_nlen != exp_nlen) {
                err = "corrupt stored-DEFLATE block header at block " + std::to_string(b);
                return false;
            }
        }
        const size_t s_beg = std::max(pay_beg, chunk_beg);
        const size_t s_end = std::min(pay_end, chunk_end);
        if (s_beg < s_end) {
            struct iovec v;
            v.iov_base = const_cast<uint8_t*>(body_ptr + s_beg);
            v.iov_len = s_end - s_beg;
            out_iovs.push_back(v);
            out_bytes += v.iov_len;
        }
    }
    return true;
}

// Extract checked iovec spans for the full ELF payload from a stored-DEFLATE body.
inline bool build_stored_deflate_iovecs(
    const uint8_t* body_ptr,
    size_t body_len,
    size_t elf_size,
    std::vector<struct iovec>& out_iovs,
    std::string& err,
    bool validate_headers = true)
{
    size_t total_bytes = 0;
    if (!build_stored_deflate_chunk_iovecs(
            body_ptr, body_len, elf_size, 0, body_len, out_iovs, total_bytes, err, validate_headers)) {
        return false;
    }
    if (total_bytes != elf_size) {
        err = "stored-DEFLATE payload sum mismatch: got " + std::to_string(total_bytes) +
              ", expected " + std::to_string(elf_size);
        return false;
    }
    return true;
}

// Validated content fingerprint of arch/x86/boot inputs for a Linux tree
// (setup.bin, compressed/vmlinux.lds, and all present/absent compressed/*.o).
struct BootTreeStamp {
    std::string canonical_tree;
    uint64_t digest_lo = 0;
    uint64_t digest_hi = 0;
    bool valid = false;
};

// Optional metadata captured during build_linux_bzimage* for incremental stored-block patching
struct BzImagePackedLayout {
    size_t vmlinux_sz = 0;
    size_t total_bz_sz = 0;
    size_t setup_padded_sz = 0;
    size_t body_start = 0;
    size_t body_end = 0;
    size_t gz_trailer_off = 0;
    size_t crc_end = 0;
    size_t num_blocks = 0;
    uint32_t prefix_crc = 0; // CRC32(bz[0 .. body_start))
    uint32_t suffix_crc = 0; // CRC32(bz[gz_trailer_off + 8 .. crc_end))
    size_t suffix_len = 0;   // crc_end - (gz_trailer_off + 8)
    BootTreeStamp boot_stamp;
    std::vector<GpuBzBlockCrc> blk_crcs; // size == num_blocks
    std::vector<uint8_t> bz_bytes;       // Optional full bzImage copy when requested
};

// Validate arch/x86/boot inputs on disk (stat + existence + racy-clean content hash),
// refreshing BzImageCache automatically if any boot input changed, appeared, or disappeared.
bool validate_and_stamp_boot_tree(
    const std::string& linux_tree_dir,
    BootTreeStamp& out_stamp,
    std::string& err);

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

// Range-pipelined variant: formats stored-DEFLATE blocks [block_offset .. block_offset + block_count)
// so chunk 0 D2H can begin immediately while chunks 1..3 compute concurrently on stream 2!
bool gpu_launch_bzimage_gzip_crc32_range(
    const uint8_t* d_vmlinux,
    size_t vmlinux_sz,
    uint8_t* d_bz_body,
    GpuBzBlockCrc* d_blk_crcs,
    uint32_t block_offset,
    uint32_t block_count,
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
    int num_threads = 0,
    BzImagePackedLayout* layout_out = nullptr,
    bool capture_bz_bytes = false);

// GPU-native VRAM-direct bzImage builder:
// Reads complete vmlinux ELF directly from d_vmlinux in VRAM (0 host CPU gzip/CRC32 pass!).
// In baseline mode, overlaps vmlinux D2H + disk write (via on_vmlinux_d2h_ready) with GPU bzImage.
// In single-D2H writev mode (when out_vmlinux_writev_path is non-empty), writes vmlinux directly
// from the pinned h_bz stored-DEFLATE buffer via scatter-gather writev_all overlapped with bzImage chunks!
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
    int num_threads = 0,
    const std::string& out_vmlinux_writev_path = std::string(),
    bool* gpu_fallback_recommended = nullptr,
    BzImagePackedLayout* layout_out = nullptr,
    bool capture_bz_bytes = false);

// Fast parallel IEEE 802.3 CRC32 (standard init=0xffffffff, final=^0xffffffff)
uint32_t fast_crc32_parallel(const uint8_t* data, size_t len, int num_threads = 0);
uint32_t crc32_combine_gf2(uint32_t crc1, uint32_t crc2, size_t len2);

} // namespace gpucc::klink
