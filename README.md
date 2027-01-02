<p align="center">
  <img src="assets/banner.png" alt="gpucc — compiling C at shader speed" width="100%">
</p>

<p align="center">
  <strong>An experimental C99 / GNU-C compiler that runs its entire pipeline on an NVIDIA or AMD GPU.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p align="center">
  <a href="docs/architecture.md">Architecture</a> &middot;
  <a href="docs/benchmarks.md">Benchmarks</a> &middot;
  <a href="docs/linux-kernel.md">Linux Kernel Boot</a> &middot;
  <a href="docs/daemon.md">Daemon Mode</a>
</p>

---

**`gpucc`** is an end-to-end C compiler written in CUDA (also built with HIP for AMD GPUs) where **preprocessing, lexing, structural indexing, type/declaration analysis, parsing, IR optimization, register allocation, x86-64 code generation, and ELF64 `.o` emission** all execute directly on the GPU.

The host CPU does zero C parsing or codegen: it copies deduplicated source bytes to VRAM once, launches the CUDA compiler kernels, and writes the resulting ELF64 objects to disk.

### What It Compiles

Measured on an **NVIDIA RTX 3090** (warm daemon via `gpucc-client`) vs. **31-vCPU AMD EPYC 7H12** (`-j32`):

| Codebase | Files | LOC | `gpucc` (RTX 3090) | `gcc -j32` (EPYC) | Speedup | Verification |
|---|---:|---:|---:|---:|---:|---|
| **SQLite 3.47** (amalgamation) | 2 | 294K | **~0.06 s** | ~3.8 s (`-O0`) | **~61×** | Bit-identical SQL output |
| **FFmpeg 7.1** (pure C99) | 1,891 | 905K | **~0.21 s** | ~7.5 s (`-O0`) | **~35×** | Bit-exact `libavutil` / `swscale` |
| **Linux 6.12.6 UP** (`x86_64`) | 695 | 614K | **~0.24 s** | ~11.6 s (`-O2`) | **~47×** | Boots live in QEMU |
| **Linux 6.12.6 SMP** (`x86_64`) | 1,648 | 1.46M | **~0.56 s** | ~27.6 s (`-O2`) | **~49×** | Boots live in QEMU (`-smp 2`) |

### Conformance

The combined test suites of [rcc](https://github.com/rurban/rcc#test-results) (TCC compatibility, rcc unit tests, NCC compliance against GCC, c-testsuite, GCC torture and open GCC bugs), run with its `test-all-compilers.sh` on Linux `x86_64`:

| Passed | Failed | Skipped | Notes |
|---:|---:|---:|---|
| 4,508 | 187 | 699 | 96% |

Also verified bit-identical against `gcc -O2` on **zlib**, **Lua 5.4**, **zstd**, and **mbedTLS**. See [docs/benchmarks.md](docs/benchmarks.md) for cold-start numbers, per-stage timings, and generated binary performance.

> [!WARNING]
> **`gpucc` is an experimental, very early-stage implementation.** It was built as a proof of concept to explore compiling real-world C codebases on a GPU. Expect rough edges, incomplete language coverage, and breaking changes. Do not use it for production builds (unless you're in a hurry and need to compile a bootable Linux kernel within a second for whatever reason; who am I to judge).

---

## Quickstart

**Requirements**: Linux (`x86_64`), a host C compiler (`cc`/`gcc`) for linking, and one of:

| GPU | Toolchain | `make` |
|---|---|---|
| NVIDIA (`sm_75`+ tested) | CUDA Toolkit (`nvcc`) | `make` (default when `nvcc` is on `PATH`) |
| NVIDIA | `clang++` + CUDA SDK (untested) | `make BACKEND=clang-cuda CUDA_PATH=/usr/local/cuda` |
| AMD (ROCm-supported `gfx*`) | ROCm: `hipcc`, hipCUB, rocPRIM | `make BACKEND=hip` (default when only `hipcc` is found) |

```bash
# Build gpucc (auto-detects the backend, and the GPU architecture via nvidia-smi / hipcc)
make -j$(nproc)

# Cross-build for another card: NVIDIA compute capability or AMD ISA
make GPU_ARCH=sm_89
make BACKEND=hip GPU_ARCH=gfx1100

# Optional: install to /usr/local (override with PREFIX=...; `make uninstall` removes it)
sudo make install

# Run the C99, kernel-features, and inline-asm torture suites
make test

# Compile and link a C program directly
./build/gpucc hello.c -o hello && ./hello

# Compile a multi-file project into .o files with per-stage GPU profiling
./build/gpucc --profile --outdir /tmp/objs -Iinclude src/*.c
```

For sub-second repeat builds (avoiding ~150 ms CUDA startup), see [Daemon Mode](docs/daemon.md).

---

## How It Works

```mermaid
flowchart LR
    VFS["Host VFS<br/>(1x H2D copy)"] --> PP["GPU Preprocessor<br/>+ Multi-PCH"]
    PP --> LEX["9-State DFA<br/>Monoid Lexer"]
    LEX --> IDX["Radix-Sort<br/>Brace Indexer"]
    IDX --> DECL["GPU Decl Pass<br/>+ Dead-Code BFS"]
    DECL --> CG["GPU Parse → IR<br/>→ RegAlloc → x86-64"]
    CG --> ELF["Parallel GPU<br/>ELF64 Emitter"]
```

- **9-State DFA Monoid Lexing**: C lexical states are packed into a 64-bit finite transformation monoid and resolved across raw source bytes via parallel prefix scan, followed by shared-memory coalesced tokenization.
- **Parallel Structural Indexing**: Brace nesting depth is computed via prefix sum and matched with a radix sort, giving every thread $O(1)$ `{` ↔ `}` jumps to skip function bodies during declaration analysis.
- **Automatic Multi-PCH in VRAM**: Common header closures (like Linux kernel headers) are preprocessed and declaration-parsed once and cloned across translation units on GPU.
- **Function- & Intra-Function Parallelism**: Live functions are work-stolen across SMs, and giant functions (such as SQLite's `sqlite3VdbeExec`) split `switch` arms across parallel GPU workers.

For the full pipeline breakdown and the four explored GPU architectures (`--arch=A|B|C|D`), see [docs/architecture.md](docs/architecture.md).

---

## Booting Linux 6.12.6 in QEMU

All **1,648 C files** of an expanded `x86_64` SMP Linux 6.12.6 kernel (SMP, PCI, ACPI, VirtIO, TCP/IP, ext4, overlayfs, cgroups, io_uring, 40 crypto drivers) compile on GPU and boot cleanly in QEMU (`-smp 2`):

```text
Linux (none) 6.12.6 #2 SMP x86_64 GNU/Linux
nproc: 2 | online: 0-1
PCI devices: 8 | VirtIO devices: 2
PING 127.0.0.1: 2 packets transmitted, 2 received, 0% packet loss
crypto drivers: 40
cgroups: cpu cpuacct blkio devices freezer pids
GPUCC_VM_BOOT_OK
```

Full kernel ABI details, inline-assembly handling, and object accounting are in [docs/linux-kernel.md](docs/linux-kernel.md).

---

## Current Limitations

- **Experimental research compiler**: Built to test how far full-GPU compilation can go, not a drop-in production replacement for GCC or Clang.
- **`-O0` / `-O1` codegen tier**: Optimizes for compile speed (peepholes + loop-weighted register allocation), not `-O2`/`-O3` runtime throughput. Generated code is competitive with `gcc -O0` (and up to 50% smaller on `zstd`), but trails `gcc -O2` by ~2–7× on compute-heavy loops.
- **Minimal diagnostics**: Targets valid C99 / GNU-C codebases and does not yet produce rich human-readable syntax error messages.
- **Size of a function**: The GPU stack is 48 KB per thread, so expressions can be nested about 45 calls deep, and statement expressions and compound literals about 12. The tables of a function have fixed sizes: 128 parameters or call arguments, 128 nested blocks, 2,048 locals, 3,072 `case` labels, 4,096 `return`s and `break`s each, 512 labels, 1,024 `goto`s. A function beyond that is a compile error (`error: function 'f' is nested too deeply`).
- **SIMD**: GNU vector types (`vector_size`, operators, `__builtin_shuffle`, `__builtin_shufflevector`, `__builtin_convertvector`) and the SSE to SSE4.2, AES and CLMUL intrinsics work, without the SSE4.2 string comparisons. There is no AVX: vectors of 32 bytes and more are calculated in halves. The intrinsics, and small `static inline` functions with one expression of vectors, are expanded at the call. Every result still goes through memory, so the speed is below `gcc -O0`. `__SSE2__` and the like are only predefined with `-msse2`, ..., `-msse4.2`.
- **C23 and C2y**: With `-std=c23` or `-std=c2y`. `_BitInt(N)` has up to 128 bits. `_Float16`, `_Float128`, and `_Decimal32`, `64` and `128` calculate with libgcc (conversions between decimal types and `__int128` need the one of GCC 14); static initializers of these types can contain literals and conversions, but no arithmetic. `limit()` and `offset()` of `#embed` need an integer literal. Digit separators are missing in a stringified argument. Variable-length arrays can only have constant inner dimensions. `#line` does not change `__LINE__`, and `nullptr_t` is the same type as `void *`.
- **Inline assembly**: ~92% of kernel functions emit x86-64 machine code and ELF64 directly on the GPU; the ~8% with complex directive/label GNU inline `asm` are lowered to compact slices, assembled in-process on the host CPU (`host_mini_x86_asm.hpp`), and merged in memory with zero `/usr/bin/as` forks.
- **GPU support**: NVIDIA via CUDA (`sm_75`+ tested, plus Maxwell `sm_50` with CUDA 12.4; auto-detected by `Makefile`) and AMD via ROCm/HIP (tested on a `gfx902` Radeon Vega 3 APU: `make test`, zlib, Lua, zstd, SQLite). The benchmark numbers on this page are NVIDIA-only; the AMD build is not tuned. See [GPU Backends](docs/architecture.md#5-gpu-backends-srcgpu_backendcuh).

---

## Roadmap

- [ ] **Full C99 compliance**. Close remaining edge cases in preprocessor, types, and ABI lowering
- [ ] **Broader C standards**. Fuller C11, C17, and C23 support
- [ ] **Optimization levels**. `-O1` / `-O2` GPU IR passes, broader inlining, and improved register allocation
- [ ] **GPU-native linking**. Move symbol resolution and ELF linking onto the GPU alongside compilation
- [ ] **Debug symbols**. DWARF (`-g`) emission for `gdb` / profiling
- [ ] **Better diagnostics**. Source-mapped error messages, warnings, and recovery
- [ ] **Wider GPU support & tuning**. Optimize across more NVIDIA architectures, and tune the AMD (HIP / ROCm) build: wavefront-sized workers, RDNA/CDNA testing
- [ ] **Expanded test suite**. Broader C conformance tests, fuzzing, and automated regression checks
- [ ] **C++ support**. Exploratory frontend/IR work for a practical C++ subset

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — GPU frontend/backend pipeline, Multi-PCH, and repository layout
- [docs/benchmarks.md](docs/benchmarks.md) — Detailed compile-time, per-stage, and generated-binary benchmarks
- [docs/linux-kernel.md](docs/linux-kernel.md) — Compiling and booting Linux 6.12.6 in QEMU
- [docs/daemon.md](docs/daemon.md) — Resident GPU daemon & zero-CUDA `gpucc-client`

## License

[MIT](LICENSE)
