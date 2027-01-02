# Compiling, GPU-Linking & Booting Linux 6.12.6 in `< 50 ms` Warm (`< 440 ms` Uncached)

`gpucc` compiles **100% of the C translation units**, performs **in-VRAM GPU ELF64 linking, `kallsyms` generation, `__ex_table` exception-table sorting, optional DWARF v4 (`-g` / `-g1`) `.debug_*` preservation & relocation, and GPU RFC-1952 Gzip+CRC32 `bzImage` packaging in a single command**, and boots both a uniprocessor (**25.5 ms** warm cached / **269.6 ms** uncached) and an expanded 1,473-C SMP (**46.2 ms** warm cached / **442.0 ms** uncached, QEMU `-smp 2`) Linux 6.12.6 `x86_64` kernel cleanly in QEMU — **>10× faster** than pre-push `gpucc` and **>1,000× faster** than `gcc -O2 -j32`.

---

## 1. End-to-End Single-Command GPU Kernel Compile + Link Results

Measured via `scripts/bench_kernel_link.py --mode gpu-single-cmd --targets linux_boot_695,linux_boot_ext_1648 --repeats 5` on an NVIDIA RTX 3090 (`sm_86`, 24 GiB) inside an isolated workspace (never mutating reference trees):

| Target & Mode | C Files + `.S` Objs | Cold Wall (Best / Med) | **Warm Wall (Best / Med)** | In-VRAM GPU Link | `readelf -h -l` | Live QEMU Boot | `< 500 ms` Gate |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| **`linux_boot_695` (UP, Cached)** | 680 C + 22 `.o` | 748.0 / 817.4 ms | **25.5 / 27.6 ms** | **12.4 ms** | `OK` | `OK` (`3.23 s`, UP) | **PASS (`11.57×`)** |
| **`linux_boot_ext_1648` (SMP, Cached)** | 1,473 C + 23 `.o` | 869.8 / 933.5 ms | **46.2 / 47.6 ms** | **24.4 ms** | `OK` | `OK` (`10.34 s`, `-smp 2` + TCP ping) | **PASS (`10.79×`)** |
| **`linux_boot_695` (UP, Uncached `GPUCC_NO_TU_CACHE=1`)** | 680 C + 22 `.o` | 1,325.7 / 1,390.8 ms | **269.6 / 273.4 ms** | **18.6 ms** | `OK` | `OK` (`3.19 s`, UP) | **PASS** |
| **`linux_boot_ext_1648` (SMP, Uncached `GPUCC_NO_TU_CACHE=1`)** | 1,473 C + 23 `.o` | 1,782.5 / 1,839.8 ms | **442.0 / 444.6 ms** | **38.5 ms** | `OK` | `OK` (`10.74 s`, `-smp 2` + TCP ping) | **PASS** |

For comparison, full parallel `gcc -O2 -j32` + 3-pass GNU `ld` Kbuild takes **~27.1 s** (UP, **~1,062× slower** than cached / **~101× slower** than uncached) and **~54.5 s** (SMP, **~1,180× slower** than cached / **~123× slower** than uncached). Passing `-g1` / `-gline-tables-only` preserves and relocates DWARF v4 `.debug_line`, `.debug_info`, and `.debug_frame` into `vmlinux` in **`34.7 ms`** warm.

### Warm Per-Stage Breakdown (`linux_boot_ext_1648`, 1,473 C TUs, 62.29M Post-PCH Tokens [`-39.5%`], 117,187 Live Functions)
- **Default Cached (`48.82 ms` Warm Best)**:
  - **Host VFS (`inotify` / Parallel `fstatat`)**: `0.11 ms` (56-Anchor Multi-PCH: `0.00 ms` deferred/cached)
  - **Warp-Cooperative GPU Preprocessor**: `15.56 ms` (preprocesses all `1,473` C files -> `274.62 MB` C source)
  - **256-Thread SMEM GPU Merkle-SHA256 Digest + Zero-Copy VRAM Hit**: `~0.40 ms` (`1,473/1,473` cryptographic 256-bit hits)
  - **D5 In-VRAM GPU Link (`vmlinux.lds` + 4-Lane `ParsedObj` Cache) + GPU `kallsyms` + GPU `sorttable` + 512-Block GPU RFC-1952 Gzip/CRC32 `bzImage`**: `28.12–30.55 ms`
  - **End-to-End Best Warm Wall Time**: **`48.82 ms`**
- **Uncached Full-Pipeline (`GPUCC_NO_TU_CACHE=1`, `435.29 ms` Warm Best — All 117,187 Functions Compiled From Scratch)**:
  - **Host VFS + 56-Anchor Multi-PCH**: `0.14 ms` (`PCH(56) = 0.00 ms` cached in VRAM; post-PCH tokens pruned `102.96M -> 62.29M`)
  - **Warp-Cooperative GPU Preprocessor**: `17.91 ms` (`274.62 MB` preprocessed C)
  - **Fused 9-State DFA + Lexer + Brace Indexer**: `15.61 ms` (`2.68 + 11.24 + 1.69 ms`)
  - **D0 Lazy-Zero CoW PCH Clone + 32-Lane Decl + Coop BFS + Sort**: `110.07 ms` (`92.20 + 17.87 ms`)
  - **D1 Cross-PCH ICF (`47.4%`) + SIMT `parse_lean` (`20.6%` = `68.0%` pre-handled) + Bitonic/Solo-SM `ParseIR`**: `222.89 ms`
  - **D2 RegAlloc + Async Cached `MiniPack` Overlap + D3 x86-64 Lowering + D4 Warp-Parallel ELF64**: `11.79 ms` (`4.78 + 4.21 + 2.80 ms`, `19.13 MB` machine code)
  - **Selective Hybrid Inline-ASM D2H + Sharded 128-Bit Cached Merge**: `12.81 ms`
  - **D5 In-VRAM GPU Link + GPU `kallsyms` + GPU `sorttable` + GPU Gzip/CRC32 `bzImage`**: `38.30 ms`
  - **End-to-End Best Warm Wall Time**: **`435.29 ms`**

---

## 2. In-VRAM GPU Kernel Linker Architecture (`src/linker/kernel/`)

Standard Linux kernel builds link `vmlinux` **three times** through single-threaded GNU `ld`, piping `nm` + `scripts/kallsyms` + `gcc -c` twice before running `scripts/sorttable`, `objcopy`, `gzip`, `mkpiggy`, and real-mode `setup.elf` packaging. `gpucc` replaces that entire multi-second chain with an in-VRAM GPU pipeline:

1. **Zero-D2H In-VRAM Object Handoff (`InVramObjArena`, `src/driver/gpu_link_bridge.hpp`)**:
   - The ~92% pure-GPU ELF64 `.o` buffers emitted by `elf_emit.cu` never copy back to host RAM; only the ~8% TUs containing complex directive/label inline `asm` transfer via pinned memory for zero-fork in-process assembly (`src/host/asm/`, `src/host/elf/elf_merge.cpp`) and re-join the link directly.
2. **Full `vmlinux.lds` Linker-Script Evaluator (`src/linker/kernel/lds_parser.cpp`)**:
   - Evaluates `arch/x86/kernel/vmlinux.lds` expressions (`AT(...)` physical LMA vs high-canonical `0xffffffff81000000` VMA, `ALIGN`, `KEEP(*(SORT(...)))`, `PROVIDE`, `LOADADDR`, `ADDR`, `SIZEOF`, `/DISCARD/`, `.percpu` zero-based VMA offsets, and `__start_*`/`__stop_*` boundary synthesis) while preserving exact `vmlinux.a` Kbuild archive member ordering so `head_64.o` lands at `0x1000000` and initcalls execute deterministically.
3. **Single-Pass GPU Symbol Resolution, 4-Lane `ParsedObj` Cache, Relocation Patching & GPU `kallsyms` (`gpu_kernel_link.cu`, `gpu_kallsyms.cu`)**:
   - Caches parsed ELF64 section/symbol/relocation tables across warm links via a 32-shard, 4-lane unrolled full-content 128-bit `ParsedObj` metadata cache, scatters inputs directly from VRAM / 2 MB THP-registered host slabs, resolves globals/weaks/aliases/`--start-group` archives on GPU, encodes compressed `kallsyms` streams directly on GPU without 3-pass relinking, and patches `R_X86_64_64`, `R_X86_64_32S`, `R_X86_64_32`, `R_X86_64_PC32`, and `R_X86_64_PLT32` relocations across `~20 MB` of `.text` in parallel.
4. **GPU `__ex_table` Sorting & 512-Block GPU RFC-1952 Gzip+CRC32 `bzImage` Kernel (`gpu_sorttable.cu`, `gpu_kernel_link.cu`, `fast_bzimage.cpp`)**:
   - Sorts PC-relative `(insn_off, fixup_off, handler_off)` exception table entries directly on GPU (`--gpu-sorttable`) and emits a bit-exact bootable x86 `bzImage` (`--emit-bzimage`) on GPU using a **512-block RFC-1952 stored-deflate + warp-shuffle GF(2) CRC32 kernel** overlapped across dual `vmlinux` + 4-chunk streamed `bzImage` D2H/write streams (with a 32-thread fused `crc32_copy_slice8` CPU fallback when `GPUCC_NO_GPU_BZIMAGE=1`).

---

## 3. Kernel Language & ABI Features Implemented on GPU

- **Kernel ABI & Code Model**: `-mcmodel=kernel` (`R_X86_64_32S`), `-mno-sse` / `-mno-mmx` / `-mno-red-zone` (strictly suppressing all SSE/VEX/AVX2 instructions in codegen and optimizer passes), `-funsigned-char`, `-nostdinc`, `-include`, and `%gs:` / `%fs:` per-CPU segment addressing.
- **ELF Sections & Linkage**: `__attribute__((section("...")))` (including concatenated string literals like `".initcall" "6" ".init"`), custom section flags, `__attribute__((weak))`, `__attribute__((alias("...")))`, empty `noinline` void stub argument elision (preventing dead references to disabled `__retpoline_sites` / `__cfi_sites`), and native GPU `EXPORT_SYMBOL` emission.
- **C11 / C17 / C23 & GNU Extensions**: `_Generic`, `__auto_type`, `typeof`, `__int128` / `__attribute__((mode(TI)))` / `cmpxchg16b`, `#pragma pack`, `_Static_assert`, `_Alignas`/`_Alignof`, `__builtin_constant_p`, `__builtin_types_compatible_p`, `__builtin_choose_expr`, `__builtin_expect`, overflow & bit-manipulation builtins, compile-time dead-branch elimination (`BUILD_BUG_ON`), `__attribute__((cleanup(fn)))` (Linux 6.12 `guard()` / `scoped_guard()`), and flexible-array-member initializers.
- **GNU Extended Inline Assembly**: `asm`, `asm volatile`, `asm goto` (with `%l[label]` targets), full constraint/modifier support (`+`, `=@cc*`, tied operands, `%b0`/`%w0`/`%k0`/`%q0`/`%c0`/`%P0`), local explicit register variables, and zero-fork in-process AT&T assembly (`src/host/asm/`).

---

## 4. Live QEMU `-smp 2` Boot Log (`linux_boot_ext_1648`)

Subsystems verified active at boot: **SMP (`2` CPUs online), PCI, ACPI/ACPICA, VirtIO (Net/Blk/Console/RNG), TCP/IPv4/IPv6 loopback ping, ext4/ext2/overlayfs/tmpfs/vfat/iso9660, 40 crypto drivers, cgroups, `io_uring`**.

```text
[    9.093405] Freeing unused kernel image (rodata/data gap) memory: 1284K
[    9.095022] Run /init as init process
==========================================
=== BOOTED EXPANDED LINUX 6.12.6 IN QEMU ===
Linux (none) 6.12.6 #2 SMP x86_64 GNU/Linux
--- SMP ---
nproc: 2 | online: 0-1
--- PCI / VirtIO ---
PCI devices: 8 | VirtIO devices: 2
--- NETWORKING (loopback + interfaces) ---
PING 127.0.0.1 (127.0.0.1): 56 data bytes
64 bytes from 127.0.0.1: seq=0 ttl=64 time=49.730 ms
64 bytes from 127.0.0.1: seq=1 ttl=64 time=5.120 ms
2 packets transmitted, 2 packets received, 0% packet loss
NET_PING_OK
--- FILESYSTEMS & TMPFS ---
fs supported: nodev tmpfs nodev devtmpfs ext4 ext2 vfat iso9660 nodev overlay
--- CRYPTO & CGROUPS ---
crypto drivers: 40
cgroups: cpu cpuacct blkio devices freezer pids
GPUCC_VM_BOOT_OK
==========================================
```

---

## 5. Single-Command Invocation & Reproduction

```bash
# Run the automated <500ms compile + in-VRAM GPU link + readelf -h -l + live QEMU UP & SMP boot suite
python3 scripts/bench_kernel_link.py \
  --mode gpu-single-cmd \
  --targets linux_boot_695,linux_boot_ext_1648 \
  --repeats 5

# Direct single-command warm-daemon compile + in-VRAM GPU link + bzImage emission
./build/gpucc-client --profile --batch-size 1500 \
  --gpu-ld --gpu-kallsyms --gpu-sorttable \
  -T $K/arch/x86/kernel/vmlinux.lds \
  --emit-bzimage /tmp/bzImage -o /tmp/vmlinux \
  -mcmodel=kernel -mno-sse -mno-red-zone -funsigned-char -nostdinc \
  -I$K/arch/x86/include -I$K/arch/x86/include/generated -I$K/include \
  -I$K/arch/x86/include/uapi -I$K/arch/x86/include/generated/uapi \
  -I$K/include/uapi -I$K/include/generated/uapi \
  -I$K/drivers/acpi/acpica -I$K/lib/zstd -I$K/lib/zstd/common \
  -include $K/include/linux/compiler-version.h \
  -include $K/include/linux/kconfig.h \
  -include $K/include/linux/compiler_types.h \
  -include $K/include/generated/utsversion.h \
  -D__KERNEL__ -D__GNUC__=13 -D__GNUC_MINOR__=3 -D__GNUC_PATCHLEVEL__=0 -DBUILDING_ACPICA \
  -DKBUILD_MODFILE=__GPUCC_STEM__ -DKBUILD_BASENAME=__GPUCC_STEM__ -DKBUILD_MODNAME=__GPUCC_STEM__ \
  @ordered_klink_inputs.rsp \
  -Wl,--start-group $REF/lib/lib.a $REF/arch/x86/lib/lib.a -Wl,--end-group
```
