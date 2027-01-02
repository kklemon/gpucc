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
  <a href="docs/linux-kernel.md">Linux Kernel (&lt;50 ms)</a> &middot;
  <a href="docs/testing.md">Testing &amp; Fuzzing</a> &middot;
  <a href="docs/daemon.md">Daemon Mode</a>
</p>

---

**`gpucc`** is an end-to-end C compiler and ELF64 linker written in CUDA where **preprocessing (including GPU-tracked `-MD`/`-MMD` `.d` header dependency closures), 9-state DFA lexing, structural brace indexing, C99–C23 type/declaration analysis, source-mapped `file:line:col` diagnostics, IR parsing, 8-stage `-O2`/`-O3` IR optimization, linear-scan register allocation, 256-bit `AVX2`/`FMA3` auto-vectorization, $O(1)$ PIC switch jump tables, x86-64 lowering, ELF64 `.o` + DWARF v4 (`-g`) debug emission, and 100% GPU-native ELF64 executable, `-shared` (`.so`), `-pie`, `-r`, and Linux `vmlinux` linking** all execute directly on the GPU — acting as a drop-in `CC=gpucc-client` replacement for `gcc` in unmodified **CMake, Ninja, and Make** builds.

---

### Highlights & Measured Performance

Measured on an **NVIDIA GeForce RTX 3090** (`sm_86`, 24 GiB, warm daemon via `gpucc-client`) vs. `gcc 13.3.0` and `clang 18.1.3` on **AMD EPYC 7H12**:

| Target & Mode | Files / Funcs | **`gpucc` Compile+Link** *(Uncached)* | `gcc` Baseline | Compile Speedup | Output & Code-Quality Highlight |
|---|---:|---:|---:|---:|---|
| **16 Real-World Packages (`-O3` / `-Os`)** | 11 upstream repos | **2.77 s / 2.01 s** *(6.09 s / 3.52 s)* | 107.76 s (`-O3`) | **38.8× / 53.5×** *(17.7× / 30.6×)* | **`63.3%–64.2%` GM parity vs `gcc -O2`**; `QOI+DSP` **`151.8%`** (beats `gcc -O3` & `clang -O3`), `xxHash` **`6.94 GB/s` (`100%`)**, `ChaCha20` **`96.0%`**, `zstd` **`30.9%`**, `-Os` `.text` `419 KB` smaller than `gcc -O3` |
| **16 Compute Microbenchmarks (`-O3`)** | 16 binaries | **7.99 ms GM / 128 ms** *(26.8 / 438 ms)* | 102.35 ms GM (`-O3`) | **13.1×** *(3.8×)* | **`92.0%` GM parity vs `gcc -O2` (`95.8%` vs `gcc -O3`)**; beats `gcc -O3` & `clang -O3` on `stencil_2d_jacobi` (`1.59×`), `poly_horner` (`1.65×`), `divmod` (`1.18×`) |
| **`SQLite 3.47` (`-O3` / `-Os`)** | 2 TUs / 2,489 funcs | **162.2 / 102.4 ms** *(712.5 / 466.4 ms)* | 30,938.8 ms (`-O3`) | **190.7× / 302.1×** *(43.4× / 66.3×)* | **`60.7%` OLTP / `56.5%` OLAP** of `gcc -O2`, 60+ `O(1)` jump tables |
| **`Lua 5.4.7` VM (`-O3` / `make -j33`)** | 33 TUs / ~1,100 funcs | **87.2 ms** *(254.2 ms; `make -j33`: **73.9 ms**)* | 1,512.1 ms (`-O3`) | **17.3×** *(5.9×)* | **`69.3%–71.3%` of `gcc -O2`** (`10.82 Mops/s`), `LUA_USE_JUMPTABLE` + 96-way diamond split |
| **5 Upstream CMake+Ninja Repos (`ninja -j16`)** | `xxHash`, `LZ4`, `yyjson`, `zlib`, `mbedTLS` | **50.2 ms – 1.25 s** *(251 ms – 1.32 s)* | 0.76 s – 8.13 s (`-O3`) | **Up to `162.0×`** *(`18.1×` uncached)* | Drop-in `CC=gpucc-client` (`-MD`/`-MMD` `.d` + GPU `-shared` `.so` DAGs); `yyjson` **50.2 ms**, `xxHash` **73.9 ms** |
| **Linux 6.12.6 UP (`--gpu-ld`)** | 680 C + 22 `.o` | **25.5 ms** *(269.6 ms uncached)* | ~27.1 s (`make -j32`) | **~1,062×** *(~101×)* | **`11.57×` faster warm** (`< 30 ms`), in-VRAM GPU link + GPU `bzImage` + live QEMU UP boot (`3.23s`) |
| **Linux 6.12.6 SMP (`--gpu-ld`)** | 1,473 C + 23 `.o` | **46.2 ms** *(442.0 ms uncached)* | ~54.5 s (`make -j32`) | **~1,180×** *(~123×)* | **`10.79×` faster warm** (`< 50 ms`), in-VRAM GPU link + GPU `bzImage` + live QEMU `-smp 2` boot (`10.34s`) |

See [docs/benchmarks.md](docs/benchmarks.md) and [docs/optimizations.md](docs/optimizations.md) for complete tables, per-stage GPU profiles, and optimization pass breakdowns.

---

## Quickstart

**Requirements**: Linux (`x86_64`), NVIDIA GPU (`sm_75`+ tested; auto-detected via `nvidia-smi`), CUDA Toolkit (`nvcc`), CMake 3.20+, and a host C/C++ compiler (`gcc`/`g++`) for building `gpucc`'s host orchestration modules.

```bash
# Configure and build gpucc, gpucc-client, gpucc-ld, gpucc-kernel-ld, and unit tests
cmake -B build && cmake --build build -j$(nproc)

# Run all 18 CTest targets (~58s: C99–C23 conformance, Cross-ABI, diagnostics, depfile/driver, 63-case GPU linker, CMake/Ninja, DWARF -g/gdb, -O0..-Ofast matrix)
ctest --test-dir build --output-on-failure

# Drop-in CC=gpucc-client build of any unmodified CMake + Ninja C project (with GPU -MD .d depfiles & GPU -shared .so linking)
CC="$PWD/build/gpucc-client" cmake -S /path/to/c_project -B /tmp/c_build -G Ninja -DBUILD_SHARED_LIBS=ON
ninja -C /tmp/c_build

# Compile and link an optimized C program (-std=gnu17 default, 256-bit AVX2 at -O3; add -g for DWARF v4 debug info)
./build/gpucc -O3 -g hello.c -o hello && ./hello

# Sub-25ms incremental compile+link via the resident GPU daemon & zero-CUDA thin client
./build/gpucc-client -O3 --profile hello.c -o hello
```

---

## How It Works

```mermaid
flowchart LR
    VFS["inotify VFS + /dev/shm WC-DMA<br/>+ 56-PCH Tail-Shaving"] --> PP["Warp-Coop GPU Preprocessor<br/>+ Merkle-SHA256 TU Cache"]
    PP -- "Cache Hit (~0.4 ms)" --> LINK
    PP --> LEX["Fused 9-State DFA<br/>Monoid Lexer"]
    LEX --> IDX["Vectorized<br/>Brace Indexer"]
    IDX --> DECL["Lazy-Zero CoW PCH<br/>+ Decl + Cross-PCH ICF"]
    DECL --> OPT["Parse / SIMT Lean → 8-Stage -O3 Opt<br/>→ 27-Reg GP+XMM RA → AVX2"]
    OPT --> LINK["Warp ELF64 Emitter + In-VRAM GPU Linker<br/>+ GPU Gzip/CRC32 bzImage"]
```

- **`inotify` VFS, `/dev/shm` WC-DMA Persistent Cache & 56-PCH Tail-Shaving**: Validates `1,473` kernel files/directories in `0.11 ms` via Linux `inotify` + parallel `O_PATH`/`fstatat`, persists VFS/Pass-0/Multi-PCH slabs in `/dev/shm` via multi-stream Write-Combined pinned DMA, and prunes `#ifdef`-dead headers across up to `56` critical-path & tail-shaving Multi-PCH anchors (`-39.5%` post-PCH kernel tokens).
- **Warp-Cooperative Preprocessor, GPU Merkle-SHA256 TU Cache & Fused 9-State DFA Lexer**: Evaluates `#if` bytecode (`__has_builtin`/`__has_attribute`), expands macro misses across 32-lane cooperative warps (`15.6 ms` across `1,473` kernel TUs), hashes every preprocessed byte via a 256-thread bank-conflict-free SMEM Merkle-SHA256 kernel (`~0.4 ms` for instant incremental/warm object reuse), and tokenizes uncached TUs via a fused emit+classify 9-state DFA monoid scan and radix-sorted brace indexer.
- **Lazy-Zero CoW PCH, Cross-PCH ICF (`47.4%`), SIMT `parse_lean` & 8-Stage `-O3` AVX2 Optimizer**: Clones PCH environments without dead zeroing (`4.47 ms`), folds `47.4%` of kernel functions via 2-stage Cross-PCH ICF (preserving non-leaf `static inline` helpers at `-O2+`) + `20.6%` via SIMT `parse_lean` (`< -O2`), and runs a zero-D2H-sync 8-stage `-O2`/`-O3`/`-Os`/`-Ofast` optimizer (6-round non-leaf DAG inlining, 64B/`sret`/epilogue SROA, 128-bit `ADD`-`CF` limb carry & `ROL`/`ROR`, LICM/field accumulators, 2x/4x unroll, 2-round 8,192-op GVN + DFA jump threading, dual-load `CMOVcc`, 27-reg GP+XMM linear-scan RegAlloc with 96-way computed-goto splitting, and 32-opcode 256-bit `AVX2`/`FMA3` + $O(1)$ PIC jump tables).
- **Warp-Parallel ELF64 Emission, Concurrent `-c` Micro-Batcher & GPU-Native `bzImage` Linking**: Emits relocatable ELF64 `.o` slices across 32-lane warps (`1.98–2.80 ms`), coalesces concurrent `make -jN` `-c` invocations in `daemon_ipc.cpp` (`make -j33` Lua in `73.9 ms`), links userspace binaries in `~0.4–0.6 ms`, and links 1,496-object Linux 6.12.6 SMP `vmlinux` + GPU `kallsyms` + GPU `sorttable` + 512-block GPU RFC-1952 stored-deflate/GF(2)-CRC32 `bzImage` in **`27.5 ms` UP / `48.8 ms` SMP** warm (**`267.7 ms` / `435.3 ms` uncached**).

---

## Roadmap & Project Status

- [x] **Full C99 compliance** — Verified across `c-testsuite`, curated GCC `c-torture/execute`, Cross-ABI, and Csmith differential fuzzing
- [x] **C11, C17 & C23 support** — `-std=gnu17` default; `_Atomic`, `_Thread_local` TLS, `_Static_assert`, `_Alignas`/`_Alignof`, `_Generic`, `typeof`/`typeof_unqual`, `constexpr`, `nullptr`, `bool`, `0b` literals, digit separators, `#embed`, `#elifdef`, fixed-underlying-type enums, `[[]]` attributes
- [x] **Source-mapped `file:line:col` diagnostics** — Lock-free `GpuDiagArena` rejecting invalid syntax/types/constraints with exact include/macro source mapping (`159` negative tests + adversarial mutation fuzzer)
- [x] **GPU-parallel `-O2` / `-O3` / `-Os` / `-Ofast` optimizations** — 8-stage in-VRAM optimizer, 27-reg GP+XMM linear-scan allocator with computed-goto diamond splitting, 32-opcode 256-bit `AVX2`/`FMA3` auto-vectorization, and $O(1)$ PIC jump tables (`92.0%` microbench / `63.3%–64.2%` real-world parity vs `gcc -O2`)
- [x] **GPU-native ELF64 linking (`-shared` `.so`, `-pie`, `-r`, static/dynamic exes & `< 50 ms` Linux SMP kernel)** — 100% GPU-native `gpucc-ld` userspace linker (`ET_EXEC`, `ET_DYN` `.so` with `.gnu.hash`/`.dynsym`/`DT_SONAME`/`DT_RUNPATH`/`STV_HIDDEN`/`.init_array`/`.fini_array`/`--as-needed`, `-pie` ASLR, and `-r` relocatable partial linking) + `gpucc-kernel-ld` single-command in-VRAM `vmlinux` + `kallsyms` + `sorttable` + GPU Gzip/CRC32 `bzImage` pipeline (`25.5 ms` UP / `46.2 ms` SMP cached; `269.6 ms` UP / `442.0 ms` SMP uncached)
- [x] **Drop-in `CC=gpucc-client` GCC build-system compatibility (CMake / Ninja / Make)** — GPU-tracked `-MD`/`-MMD`/`-M`/`-MM`/`-MG`/`-MP`/`-MF`/`-MT`/`-MQ` `.d` header dependency emission (including `.gtup` cache-hit emission and 64-way `-c -MD` daemon micro-batching), GCC driver introspection (`--version`, `-v`, `-dumpversion`, `-dumpmachine`, `-print-*`, `-E -dM`), and unmodified multi-library CMake/Ninja builds (`xxHash`, `LZ4`, `yyjson`, `zlib`, `mbedTLS`)
- [x] **11-layer automated test, fuzzing & real-world benchmark suite** — 18 CTest targets, ASan/UBSan host tests, `--verify-ir`/`--verify-elf`, Cross-ABI, Csmith, `compute-sanitizer`, 32 depfile/driver tests, 63 GPU linker tests, 8 CMake/Ninja upstream integration suites, 61 DWARF v4 `gdb`/`addr2line`/profiler tests, 100 multi-opt torture tests, 16 microbenchmarks, and 16 real-world pure-C workloads
- [x] **Debug symbols** — Full DWARF v4 (`-g`, `-g1`/`-gline-tables-only`, `-ggdb`, `-gdwarf-4`, `-Wl,-S`, `-s`) emission across GPU compiler & GPU ELF64 linkers for `gdb`, `addr2line`, `objdump -d -S`, and `perf` / `ITIMER_PROF` source-line profiling (bit-identical `.text` under `-fcompare-debug`; `Lua 5.4 -O3 -g` in `10.2 ms` cached / `217.7 ms` uncached)
- [ ] **Deeper interprocedural & loop transformations** — Cross-wave whole-program LTO, polyhedral/outer-loop tiling, and SLP superword vectorization to close the remaining real-world gap on complex codecs (`zstd`, `yyjson`)
- [ ] **Wider GPU & target architecture support** — AMD GPU port (HIP / ROCm) and `aarch64` codegen backend
- [ ] **C++ frontend & IR extensions** — Practical C++20 subset on GPU

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — End-to-end GPU frontend, Architecture D backend, GPU linkers, and repository layout
- [docs/optimizations.md](docs/optimizations.md) — Deep dive into the 8-stage `-O2`/`-O3`/`-Os`/`-Ofast` GPU optimizer, $O(1)$-SMEM register allocator, 256-bit AVX2 vectorizer, and PIC jump tables
- [docs/benchmarks.md](docs/benchmarks.md) — Round 1–3 progression, warm-daemon stage profiles, 16-microbenchmark suite, and 16-workload real-world evaluation
- [docs/linux-kernel.md](docs/linux-kernel.md) — Single-command `< 50 ms` warm (`< 440 ms` uncached) Linux 6.12.6 UP & SMP compile + in-VRAM GPU link + GPU `bzImage` + live QEMU boot
- [docs/testing.md](docs/testing.md) — 10-layer conformance, Cross-ABI, Csmith, negative diagnostics, GPU linker, DWARF v4 (`gdb`/`addr2line`/profiling), multi-opt torture, and PC-sampling gap profiler
- [docs/daemon.md](docs/daemon.md) — Resident GPU daemon, `gpucc-client`, `inotify` VFS, `/dev/shm` WC-DMA persistent cache, GPU Merkle-SHA256 TU cache, `-c` micro-batcher, and environment variables

## License

[MIT](LICENSE)
