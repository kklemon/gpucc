<p align="center">
  <img src="assets/banner.png" alt="gpucc — compiling C at shader speed" width="100%">
</p>

<p align="center">
  <strong>An end-to-end C99 / C11 / C17 / C23 &amp; GNU-C compiler and ELF64 linker that runs its entire pipeline on an NVIDIA GPU.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p align="center">
  <a href="docs/architecture.md">Architecture</a> &middot;
  <a href="docs/optimizations.md">GPU Optimizations (-O2/-O3)</a> &middot;
  <a href="docs/benchmarks.md">Benchmarks</a> &middot;
  <a href="docs/linux-kernel.md">Linux Kernel (&lt;500 ms)</a> &middot;
  <a href="docs/testing.md">Testing &amp; Fuzzing</a> &middot;
  <a href="docs/daemon.md">Daemon Mode</a>
</p>

---

**`gpucc`** is an end-to-end C compiler and ELF64 linker written in CUDA where **preprocessing, 9-state DFA lexing, structural brace indexing, C99–C23 type/declaration analysis, source-mapped `file:line:col` diagnostics, IR parsing, 8-stage `-O2`/`-O3` IR optimization, linear-scan register allocation, 256-bit `AVX2`/`FMA3` auto-vectorization, $O(1)$ PIC switch jump tables, x86-64 lowering, ELF64 `.o` emission, and ELF64 executable / Linux `vmlinux` linking** all execute directly on the GPU.

---

### Highlights & Measured Performance

Measured on an **NVIDIA GeForce RTX 3090** (`sm_86`, 24 GiB, warm daemon via `gpucc-client`) vs. `gcc 13.3.0` and `clang 18.1.3` on **AMD EPYC 7H12**:

| Target & Mode | Files / Funcs | **`gpucc` Compile+Link** | `gcc` Baseline | Compile Speedup | Output & Code-Quality Highlight |
|---|---:|---:|---:|---:|---|
| **16 Real-World Packages (`-O3` / `-Os`)** | 11 upstream repos | **6.19 s (`-O3`) / 3.45 s (`-Os`)** | 105.70 s (`-O3`) | **17.1× / 30.6×** | **`62.3%–64.2%` GM parity vs `gcc -O2`**; `QOI+DSP` **`150.8%`** (beats `gcc -O3` & `clang -O3`), `xxHash` **`6.94 GB/s`**, `ChaCha20` **`94.1%`**, `-Os` `.text` smaller than `gcc -O3` |
| **16 Compute Microbenchmarks (`-O3`)** | 16 binaries | **26.29 ms GM** (429 ms tot) | 103.97 ms GM (`-O3`) | **4.0×** | **`89.4%` GM parity vs `gcc -O2` (`92.4%` vs `gcc -O3`)**; beats `gcc -O3` & `clang -O3` on `stencil_2d_jacobi` (`1.59×`), `poly_horner` (`1.65×`), `divmod` (`1.18×`) |
| **`SQLite 3.47` (`-O3` / `-Os`)** | 2 TUs / 2,489 funcs | **706.9 ms (`-O3`) / 459.6 ms (`-Os`)** | 30,938.8 ms (`-O3`) | **43.8× / 67.3×** | **`60.5%` OLTP / `57.6%` OLAP** of `gcc -O2`, 60+ `O(1)` jump tables |
| **`Lua 5.4.7` VM (`-O3`)** | 33 TUs / ~1,100 funcs | **288.3 ms** | 1,512.1 ms (`-O3`) | **5.2×** | **`71.3%` of `gcc -O2`** (`10.82 Mops/s`), `LUA_USE_JUMPTABLE` + 96-way diamond split |
| **Linux 6.12.6 UP (`--gpu-ld`)** | 680 C + 22 `.o` | **295.2 ms** *(23.4 ms link)* | ~27.1 s (`make -j32`) | **~92×** | **`< 500 ms`** single-command compile + in-VRAM GPU link + live QEMU UP boot (`3.5s`) |
| **Linux 6.12.6 SMP (`--gpu-ld`)** | 1,473 C + 23 `.o` | **498.2 ms** *(39.9 ms link)* | ~54.5 s (`make -j32`) | **~109×** | **`< 500 ms`** compile + in-VRAM GPU link + live QEMU `-smp 2` boot (`11.1s`) |

See [docs/benchmarks.md](docs/benchmarks.md) and [docs/optimizations.md](docs/optimizations.md) for complete tables, per-stage GPU profiles, and optimization pass breakdowns.

---

## Quickstart

**Requirements**: Linux (`x86_64`), NVIDIA GPU (`sm_75`+ tested; auto-detected via `nvidia-smi`), CUDA Toolkit (`nvcc`), CMake 3.20+, and a host C/C++ compiler (`gcc`/`g++`) for building `gpucc`'s host orchestration modules.

```bash
# Configure and build gpucc, gpucc-client, gpucc-ld, gpucc-kernel-ld, and unit tests
cmake -B build && cmake --build build -j$(nproc)

# Run all 15 CTest targets (~42s: C99/C11/C23 conformance, Cross-ABI, diagnostics, GPU linker, -O0..-Ofast matrix)
ctest --test-dir build --output-on-failure

# Compile and link an optimized C program (-std=gnu17 default, 256-bit AVX2 at -O3)
./build/gpucc -O3 hello.c -o hello && ./hello

# Sub-25ms incremental compile+link via the resident GPU daemon & zero-CUDA thin client
./build/gpucc-client -O3 --profile hello.c -o hello
```

---

## How It Works

```mermaid
flowchart LR
    VFS["Host VFS<br/>+ Guard Cache"] --> PP["GPU Preprocessor<br/>+ Multi-PCH"]
    PP --> LEX["9-State DFA<br/>Monoid Lexer"]
    LEX --> IDX["Vectorized<br/>Brace Indexer"]
    IDX --> DECL["GPU Decl + BFS<br/>+ Cross-TU ICF"]
    DECL --> OPT["Parse → 8-Stage -O3 Opt<br/>→ 27-Reg GP+XMM RA → AVX2"]
    OPT --> LINK["GPU ELF64 Emitter<br/>+ In-VRAM GPU Linker"]
```

- **9-State DFA Monoid Lexing & Vectorized Structural Indexing**: Resolves C99–C23 lexical states via parallel prefix scan (5.8B tokens/s) and matches `{` ↔ `}` delimiters via radix sort (37B tokens/s) for $O(1)$ body skipping and 32-warp intra-function `PAR_SWITCH` splitting.
- **Incremental Pass-0, 6-Level `p1hdr` & Automatic Multi-PCH**: Evaluates `#if` expressions (including `__has_builtin` / `__has_attribute` bytecode) across 6 levels of cached headers (`0.64 ms` warm PP) and clones parsed Multi-PCH environments across hundreds of TUs in VRAM.
- **8-Stage GPU `-O2`/`-O3`/`-Os`/`-Ofast` Optimizer & 32-Opcode 256-Bit `AVX2` Codegen**: 6-round bottom-up non-leaf DAG inlining (`SYMF2_ALWAYS_INLINE`) + cross-TU GPU LTO + 64B/`sret`/epilogue-escape SROA, 128-bit limb scalarization + `ADD` `CF` carry fusion + `ROR`/`ROL` rotate folding, loop LICM / multi-BB struct-field accumulator promotion / IV widening / tail-call opt, 2x/4x loop unrolling, 2-round 8,192-op GVN/CSE + switch-in-loop DFA jump threading, dual-load `CMOVcc` if-conversion, 82-SM $O(1)$-SMEM linear-scan register allocation with 27-register GP-to-XMM spill pool & 96-way computed-goto diamond splitting, 32-opcode 256-bit `AVX2`/`FMA3` auto-vectorization, and $O(1)$ PIC switch jump tables (`IR_JTABLE_JMP`, `MAX_JT_SPAN = 1024`).
- **In-VRAM GPU ELF64 Linking**: Links userspace binaries in `~0.4 ms` warm (`UserspaceLinkerCache`) and links full 1,473-C Linux 6.12.6 SMP `vmlinux` + `kallsyms` + `sorttable` + `bzImage` directly in VRAM in `39.9 ms` (`498.2 ms` total compile+link).

---

## Roadmap & Project Status

- [x] **Full C99 compliance** — Verified across `c-testsuite`, curated GCC `c-torture/execute`, Cross-ABI, and Csmith differential fuzzing
- [x] **C11, C17 & C23 support** — `-std=gnu17` default; `_Atomic`, `_Thread_local` TLS, `_Static_assert`, `_Alignas`/`_Alignof`, `_Generic`, `typeof`/`typeof_unqual`, `constexpr`, `nullptr`, `bool`, `0b` literals, digit separators, `#embed`, `#elifdef`, fixed-underlying-type enums, `[[]]` attributes
- [x] **Source-mapped `file:line:col` diagnostics** — Lock-free `GpuDiagArena` rejecting invalid syntax/types/constraints with exact include/macro source mapping (`159` negative tests + adversarial mutation fuzzer)
- [x] **GPU-parallel `-O2` / `-O3` / `-Os` / `-Ofast` optimizations** — 8-stage in-VRAM optimizer, 27-reg GP+XMM linear-scan allocator with computed-goto diamond splitting, 32-opcode 256-bit `AVX2`/`FMA3` auto-vectorization, and $O(1)$ PIC jump tables (`89.4%` microbench / `62.3%–64.2%` real-world parity vs `gcc -O2`)
- [x] **GPU-native ELF64 linking (`< 500 ms` Linux SMP kernel)** — `gpucc-ld` userspace linker + `gpucc-kernel-ld` single-command in-VRAM `vmlinux` + `kallsyms` + `sorttable` + `bzImage` pipeline (`295.2 ms` UP, `498.2 ms` SMP)
- [x] **9-layer automated test, fuzzing & real-world benchmark suite** — CTest, ASan/UBSan host tests, `--verify-ir`/`--verify-elf`, Cross-ABI, Csmith, `compute-sanitizer`, 100 multi-opt torture tests, 16 microbenchmarks, and 16 real-world pure-C workloads
- [ ] **Debug symbols** — DWARF (`-g`) emission for `gdb` / `perf` source-line profiling
- [ ] **Deeper interprocedural & loop transformations** — Cross-wave whole-program LTO, polyhedral/outer-loop tiling, and SLP superword vectorization to close the remaining real-world gap on complex codecs (`zstd`, `yyjson`)
- [ ] **Wider GPU & target architecture support** — AMD GPU port (HIP / ROCm) and `aarch64` codegen backend
- [ ] **C++ frontend & IR extensions** — Practical C++20 subset on GPU

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — End-to-end GPU frontend, Architecture D backend, GPU linkers, and repository layout
- [docs/optimizations.md](docs/optimizations.md) — Deep dive into the 8-stage `-O2`/`-O3`/`-Os`/`-Ofast` GPU optimizer, $O(1)$-SMEM register allocator, 256-bit AVX2 vectorizer, and PIC jump tables
- [docs/benchmarks.md](docs/benchmarks.md) — Round 1–3 progression, warm-daemon stage profiles, 16-microbenchmark suite, and 16-workload real-world evaluation
- [docs/linux-kernel.md](docs/linux-kernel.md) — Single-command `< 500 ms` Linux 6.12.6 UP & SMP compile + in-VRAM GPU link + live QEMU boot
- [docs/testing.md](docs/testing.md) — 9-layer conformance, Cross-ABI, Csmith, negative diagnostics, GPU linker, multi-opt torture, and PC-sampling gap profiler
- [docs/daemon.md](docs/daemon.md) — Resident GPU daemon, `gpucc-client`, VFS/header/linker caches, and environment variables

## License

[MIT](LICENSE)
