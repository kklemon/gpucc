# Architecture

`gpucc` is an end-to-end **C99 / C11 / C17 / C23 & GNU-C** compiler and **GPU-native ELF64 linker** built as a modular CMake project (`-rdc=false` across all CUDA translation units for peak SASS/register efficiency). Pure-host C++ orchestration (`gpucc_host`) manages VFS caching, IPC, and async CUDA memory pools, while preprocessing, lexing, structural indexing, type/declaration analysis, diagnostics, IR generation, 8-stage `-O2`/`-O3` IR optimization, register allocation, x86-64/SSE2/AVX2/FMA3 machine-code lowering, ELF64 object emission, and ELF64 executable/kernel linking all execute directly on the GPU.

---

## End-to-End GPU Compilation & Linking Pipeline

```mermaid
flowchart TD
    VFS["Host VFS + Header Guard Cache<br/>(src/host/vfs/, 0.03 ms warm)"] --> PP["GPU Preprocessor + Incremental Pass-0<br/>+ 6-Level p1hdr + Multi-PCH (src/frontend/preprocess/)"]
    PP --> LEX["9-State DFA Monoid Lexer<br/>(src/frontend/lexer.cu, 5.8B tok/s)"]
    LEX --> IDX["Vectorized Brace Indexer<br/>(src/frontend/struct_index.cu, 37B tok/s)"]
    IDX --> D0["D0: GPU Decl Pass + Dead-Func BFS + Cross-TU ICF<br/>(src/backend/decl/)"]
    D0 --> D1["D1: Work-Stealing Parse → 16B IrOp Arena<br/>+ PAR_SWITCH O(log K) Split (src/backend/codegen/)"]
    D1 --> D2["D2: 8-Stage GPU -O2/-O3/-Os/-Ofast Optimizer<br/>Inliner/LTO/SROA → Loop/TCO → Unroll → CFG/GVN<br/>→ CMOV → O(1)-SMEM RegAlloc → Post-RA → AVX2/JTABLE<br/>(src/backend/ir/)"]
    D2 --> D3["D3: Parallel GPU x86-64 / SSE2 / AVX2 / FMA3 Encoder<br/>(src/backend/ir/ir_lower_x86.cu)"]
    D3 --> D4["D4: Parallel GPU ELF64 Emitter + In-VRAM Arena<br/>+ Zero-Fork In-Process Mini-GAS Merge (src/backend/elf/)"]
    D4 --> D5["D5: GPU-Native ELF64 Linkers<br/>Userspace (gpucc-ld / UserspaceLinkerCache)<br/>Full Linux Kernel (gpucc-kernel-ld + kallsyms + sorttable + bzImage)"]
    PP -.-> DIAG["Source-Mapped GpuDiagArena<br/>exact file:line:col errors & warnings"]
    D0 -.-> DIAG
    D1 -.-> DIAG
```

---

## 1. Host VFS, Immutable System-Header Cache & Multi-PCH Planner (`src/host/vfs/`)

Before launching GPU kernels, the host discovers reachable headers via multi-threaded POSIX `open/fstat/read` and SIMD `memchr('#')` BFS (`vfs_scanner.cpp`), detects `#ifndef` / `#pragma once` guards, deduplicates files, plans automatic Multi-PCH header closures (`pch_planner.cpp`, enabled automatically on multi-TU builds `>= 16` TUs), and uploads the deduplicated source slab into VRAM (`vfs_upload.cpp`).

In resident daemon mode (`vfs_cache.cpp`):
- Immutable system headers under `/usr/include` and compiler builtin directories bypass redundant `stat()` syscalls while mutable project headers and `.c` inputs remain strictly `mtime` + `size` + `inode` validated (`HostVFS+H2D` drops to **`0.01–0.04 ms`** on single-TU builds and **`5.4 ms`** across `1,473` Linux kernel TUs).
- CUDA transient allocations across both the preprocessor and backend share `cudaDeviceGetDefaultMemPool` (`cudaMallocAsync` / `cudaFreeAsync`) with `ReleaseThreshold = UINT64_MAX` and TU-growth-gated emergency trimming, paired with persistent double-buffered pinned host staging slabs (`s_wide_pinned[2]`, `s_mini_pinned[2]`, `s_mini_ctrl_pinned`), eliminating OS page-table teardown and `mmap`/`munmap` page-fault storms on warm waves.

---

## 2. Shared GPU Frontend & Source-Mapped Diagnostics (`src/frontend/`, `src/core/diag.hpp`)

Orchestrated by `src/frontend/frontend.cpp` and `src/frontend/preprocess/pp_driver.cpp`:

### GPU Preprocessor (`src/frontend/preprocess/`)
- **Pass 0 & Incremental Header-Suffix Rebase (`pp_pass0.cu`)**: Indexes `#` directives across VFS files using the 9-state lexical DFA, builds the shared macro table (`VfsMacroDef`), compiles `#if` bytecode (`pp_if_bc.cuh`, `pp_if_expr.cuh`, including `IBC_CALL_HAS_PRED` non-mutating bytecode evaluation of `__has_builtin` / `__has_attribute` so `compiler_attributes.h` and glibc headers stay 100% cacheable), evaluates constant function-like macro invocations in `#if` expressions (such as glibc `__GNUC_PREREQ` / `__GLIBC_PREREQ` and Linux `IS_ENABLED`), defines userspace GNU-C 4.2.1 feature macros (`__GNUC__=4`, `__GNUC_MINOR__=2`, `__GNUC_PATCHLEVEL__=1`, `__GNUC_STDC_INLINE__=1`, `_GCC_LIMITS_H_`), and supports C23 `#elifdef`, `#elifndef`, `#embed`, `#warning`, and `__VA_OPT__`. On warm single-TU compiles with unchanged headers, a 5-kernel single-sync incremental header-suffix Pass 0 scans only `fid=0` (`0.57 ms`) while rebasing cached header directives in place.
- **Pre-split (`pp_presplit.cu`)**: Splits large source gaps across parallel GPU blocks for load-balanced expansion.
- **Pass 1 Fast & Fallback (`pp_pass1_fast.cu`, `pp_pass1_fallback.cu`)**: `pp_pass1_fast.cu` stays isolated from the full macro expander (~30 KB SASS) for L1I locality and caches up to **6 levels of nested pure-guarded headers** (`p1hdr`, `44/44` standard glibc headers cached in VRAM). Complex `#if` expressions fall back to `pp_pass1_fallback.cu`.
- **Pass 2 (`pp_pass2.cu`)**: 2-phase chunk expander backed by a lock-free 2-way header expansion cache in VRAM (`pp_expand_iter.cuh`, `pp_expand_rec.cuh`). Warm single-TU glibc preprocessing completes in **`0.57–0.70 ms`**.

### 9-State DFA Monoid Lexer (`src/frontend/lexer.cu`)
- Packs C99/C11/C17/C23 lexical states (normal, `//` comment, `/*` comment, string/char literals, UTF-8/UTF-16/UTF-32 prefixes, binary literals `0b`, C23 digit separators `'`, escapes) into a 64-bit finite transformation monoid resolved via parallel prefix scan.
- Shared-memory-staged tokenization emits coalesced Structure-of-Arrays (`TokenStreamSoA`) tokens and classifies standard-gated keywords (`-std=c89`..`-std=gnu23`, default `-std=gnu17`) via FNV-1a hash dispatch.

### Vectorized Structural Brace Indexer (`src/frontend/struct_index.cu`)
- Computes `( )`, `[ ]`, and `{ }` nesting depth via vectorized `uint4` scan and `cub::DeviceRadixSort` (`gpu_primitives.cu`) to build an $O(1)$ delimiter match table (`d_match[]`), enabling $O(1)$ body skipping in `D0` and intra-function parallel splitting in `D1`.

### Lock-Free GPU Source-Mapped Diagnostics (`src/core/diag.hpp`, `src/host/diag/diag_printer.cpp`)
- Every GPU stage (`PP`, `Lexer`, `Decl`, `ParseIR`) records structured `GpuDiagRec` entries (`DIAG_ERROR`, `DIAG_WARNING`, `DIAG_NOTE`) atomically into a device `GpuDiagArena` without halting sibling TUs.
- On the host, `diag_printer.cpp` reconstructs exact `file:line:col` coordinates across `#include` chains, macro expansions, `#line` directives, and Multi-PCH slabs (`PpSourceMapSnapshot`) and renders GCC/Clang-compatible caret diagnostics (`-pedantic-errors`, `-Werror`, `-fsyntax-only`).

---

## 3. GPU Backend Pipeline — Architecture D (`src/backend/`)

Orchestrated by pure-host `src/backend/arch_d/` (`arch_d_driver.cpp`, `multi_pch.cpp`, `hybrid_finalize.cpp`, `arch_d_pool.hpp`):

1. **D0 — Declaration Pass, Dead-Function BFS & Cross-TU ICF (`src/backend/decl/`)**:
   - `decl_pass.cu` (`decl_top_fast.cuh`, `decl_warp_scan.cuh`, `decl_deferred.cuh`, `decl_warp_inits.cuh`): Multi-PCH cloning, giant-TU and small-wave (1–4 TU) 16-warp parallel read-only prescan, full C11/C23 type/declaration semantics (`_Static_assert`, `_Alignas`/`_Alignof`, `_Atomic`, `_Thread_local`, `typeof`/`typeof_unqual`, `constexpr`, `nullptr_t`, `bool`, fixed-underlying-type enums, `[[]]` attributes, `SYMF2_ALWAYS_INLINE`, leading & trailing `__attribute__((mode(TI)))` 128-bit integers, anonymous structs/unions, bitfields), and warp-cooperative global initializers.
   - `reach_classify.cu`: GPU-parallel reachability BFS pruning dead `static inline` header helpers, lazy deferred signature parsing, and const/inline classification.
   - `icf.cu`: Lock-free cross-TU GPU Identical-Code-Folding deduplication for identical PCH and `static inline` functions (including `IR_ASM_BARRIER`-containing Linux kernel helpers, with token-inlined asm pre-filtering and descending token-length fallback sorting).

2. **D1 — Parallel Parse to IR (`src/backend/codegen/`)**:
   - `parse_ir.cu` + `func_compiler.cuh` (`fc_*.cuh`): Work-stealing + dedicated `Solo-SM` (16–32 SMs at 1 warp/SM for zero-L1D-contention straggler execution) C-to-IR compiler emitting compact 16-byte `IrOp` micro-ops (~228 opcodes). Giant functions (e.g., `sqlite3VdbeExec`, `luaV_execute`) split across 32-warp parallel chunks (`PAR_SWITCH` with $O(\log_2 K)$ range-merged binary-search skeletons and disjoint 16B-aligned escaped-chunk frame slicing, `PAR_IF`, `PAR_SEQ`) and stitch in parallel.
   - At `-O2+`, `D1` lowers small constant-size `memcpy`/`memset`/`memcmp` (`0..32 B`, including trivial static forwarding wrappers) and `<= 64 B` struct assignments inline without `IR_LEA` stack escapes or `rep movsb`, scalarizes local `__int128` variables into `(lo, hi)` pairs with `ADD` `CF` carry-flag fusion and 1-instruction `64x64->128` widening `IR_MUL64`/`IR_IMUL64`, folds 32/64-bit shifts into `ROL`/`ROR` rotates, zero-extends `&&label` block addresses (`UINT32_MAX` sentinel for `LUA_USE_JUMPTABLE`), emits Hacker's Delight magic-multiplier division with per-BB `div+mod` quotient reuse, and eliminates cross-diamond `%rsp` pushes.
   - `mini_gas_pack.cu`: Compacts complex directive/label GNU inline-`asm` functions on a non-blocking CUDA stream (`s_mini_stream`) into zero-copy double-buffered pinned host memory (`MiniPinnedVec<T>`) concurrently with `D3` x86 lowering and `D4` ELF layout, waking 48 host worker threads for zero-fork in-process assembly (`src/host/asm/`).

3. **D2 — 8-Stage GPU-Parallel `-O2` / `-O3` / `-Os` / `-Ofast` Optimizer & Register Allocator (`src/backend/ir/`)**:
   - Executed completely in VRAM with **zero blocking host D2H synchronizations** between passes (see [docs/optimizations.md](optimizations.md) for pass algorithms and invariants):
     1. `ir_opt_inline_sroa.cu` — 6-round device-gated bottom-up non-leaf DAG inliner (`SYMF2_ALWAYS_INLINE`, I-cache-aware multi-caller budgets, `IR_CLABEL` remapping, cross-TU same-wave GPU LTO), `<= 64 B` SROA, zero-domain-crossing hidden-`sret` FP promotion, constant-offset local-array `IR_LEA` folding, `Step S2d` call-free loop array-window scalarization, and `Step S2e` epilogue `zeroize(&local)` un-escaping.
     2. `ir_opt_loop_tco.cu` — Natural-loop & `Pass 3D` `while`/`do-while` struct-load LICM, `IMUL_RR32` row-offset hoisting, 0-trip-guarded memory & multi-BB output-struct field accumulator promotion, non-negative 4-byte IV `MOVSXD -> MOV_RM32` widening, nested `PUSH/POP` promotion, and tail-call elimination.
     3. `ir_opt_unroll.cu` — Sibling-scope full unrolling and `-O3` runtime-remainder-guarded 2x/4x loop unrolling with 2-way associative accumulator splitting and vectorizer-aware `1x` stripe/filter loop preservation.
     4. `ir_opt_cfg.cu` — 2-round 8,192-op epoch-SMEM forward CFG dataflow + 8-entry `MemCache`, paired `div+mod` `MUL64`/`IMUL64` GVN CSE, local-array SIB base hoisting, constant/copy propagation, and switch-in-loop DFA jump threading.
     5. `ir_opt_o3_select.cu` — Fault-safe branchless `CMOVcc` & dual-load select diamond if-conversion.
     6. `ir_opt_regalloc.cu` — 512B `__constant__ OpEffLut` + 13-GP (`RCX` unbanned), `XMM6..XMM15` FP, & 27-register GP-to-XMM scalar spill pool (`u64`/`s32`/`u16`/`u8`) with unlimited streaming dead-gap interval splitting, sound computed-goto regalloc + 96-way 192-op must-def diamond splitting, `.p2align`/`IR_ASM_BARRIER` precision, EFLAGS-safe constant rematerialization, and 32-lane $O(1)$ SMEM Step-3 liveness across 82 SMs (`984` warps).
     7. `post_ra_finish` — Leaf frame elision, post-RA basic-block heap load CSE, and multi-hop register shuttle/post-inc coalescing.
     8. `ir_opt_simd.cu` — 32-opcode integer/media/crypto + IEEE-754 FP 256-bit `AVX2`/`FMA3` post-RA auto-vectorizer (forwarding both `[rbp-disp]` stack spills and `MOVQ_XR`/`VMOVQ_XR` XMM spills, `2x`-unrolled YMM bodies, 4-lane `XMM` ChaCha20, 32-`u16` `VPSUBUSW`, 5-tap Gaussian/Sobel RGBA, `libswscale` `yuv2planeX_8_c`/`rgb32ToUV_half_c`, `XXH3` stripe, pure-VEX CSR `SpMV`, and `IR_VZEROUPPER`) + 32-lane warp-parallel $O(1)$ PIC switch jump-table collapser (`IR_JTABLE_JMP`, `MAX_JT_SPAN = 1024`).

4. **D3 — Parallel GPU x86-64 / SSE2 / AVX2 / FMA3 Lowering (`src/backend/ir/ir_lower_x86.cu`)**:
   - Two-pass exact-offset encoder (`X64EncoderBase` CRTP in `src/core/x86_defs.hpp`) supporting baseline x86-64, C11 atomics (`LOCK CMPXCHG`/`XADD`/`XCHG`, `MFENCE`), TLS (`%fs:0`, `R_X86_64_TPOFF32`/`GOTTPOFF`), SSE2, 256-bit VEX/VEX-SIB `AVX2` + `FMA3`, zero-relocation PIC jump tables (`leaq table(%rip), r_base; movslq (r_base, r_idx, 4), r_idx; addq r_base, r_idx; jmp *r_idx`), and strict `-mno-sse` / `-mcmodel=kernel` kernel mode.

5. **D4 — Parallel GPU ELF64 Emission & Zero-D2H In-VRAM Arena (`src/backend/elf/elf_emit.cu`)**:
   - Emits complete relocatable ELF64 `.o` images in VRAM at 45–88 GB/s. When linking on GPU (`--gpu-ld`), object slices remain directly in VRAM (`InVramObjArena`) with selective pinned D2H only for the ~8% hybrid inline-`asm` TUs (`hybrid_finalize.cpp`).

---

## 4. GPU-Native ELF64 Linkers (`src/linker/`)

`gpucc` includes both a general-purpose userspace ELF64 linker (`gpucc-ld` / `--gpu-ld`) and a dedicated Linux kernel linker (`gpucc-kernel-ld`):
- **Userspace Linker (`src/linker/userspace_linker.cpp`, `gpu_elf_index.cu`, `gpu_sym_resolve.cu`, `gpu_reloc_patch.cu`, `elf_archive_loader.cpp`)**: Supports static (`-static`), dynamic (`libc.so.6`, `libm`, `libpthread`, `.plt`/`.got`/`.dynsym`/`.rela.dyn`, `R_X86_64_COPY`), freestanding (`-nostdlib`), `_Thread_local` `PT_TLS`, GNU `ar` & thin archives (`--whole-archive`, `--start-group`/`--end-group`), and custom `.lds` linker scripts (`AT(...)`, `PROVIDE`, `__start_<sec>`/`__stop_<sec>`, `/DISCARD/`). In daemon mode, `UserspaceLinkerCache` (`src/daemon/daemon_link_cache.cpp`) caches parsed CRT startup objects and system DSO exports across builds, linking warm executables in **`0.37–0.50 ms`**.
- **In-VRAM Linux Kernel Linker (`src/linker/kernel/`)**: Evaluates `arch/x86/kernel/vmlinux.lds` (`lds_parser.cpp`), links `1,496` kernel objects directly from VRAM (`gpu_kernel_link.cu`), synthesizes `kallsyms` (`gpu_kallsyms.cu`) and sorts `__ex_table` (`gpu_sorttable.cu`) on GPU without 3-pass GNU `ld` relinking, and packages a bootable x86 `bzImage` (`fast_bzimage.cpp`, fused single-pass 32-thread copy + IEEE CRC32) in **`23.4–39.9 ms`** (`295.2 ms` UP / `498.2 ms` 1,473-C SMP total compile + link for Linux 6.12.6).

---

## 5. Source Layout

```text
src/
├── core/                         # POD types, IR opcodes (~228 ops), x86-64/AVX2/ELF64 defs, diagnostics, CUB
│   ├── macros.hpp, types.hpp, c_types.hpp, ir_op.hpp, diag.hpp
│   ├── elf_format.hpp, x86_defs.hpp, compiler_api.hpp
│   └── dev_utils.cuh, gpu_primitives.{hpp,cu}
├── frontend/                     # GPU preprocessor, 9-state DFA monoid lexer, vectorized brace indexer
│   ├── frontend.cpp, lexer.{hpp,cu}, struct_index.{hpp,cu}
│   └── preprocess/               # pp_driver.cpp, pp_cache.hpp, pp_stages.hpp, pp_if_{bc,expr}.cuh,
│                                 # pp_expand_{common,iter,rec}.cuh, pp_{pass0,presplit,pass1_fast,pass1_fallback,pass2}.cu
├── backend/
│   ├── shared/                   # type_pool, x86_enc_dev, ir_rec, tok_cursor, const_eval, c_type_parser, global_init
│   ├── decl/                     # decl_pass.{hpp,cu}, decl_{top_fast,warp_scan,deferred,warp_inits}.cuh,
│   │                             # reach_classify.{hpp,cu}, icf.{hpp,cu}
│   ├── codegen/                  # parse_ir.{hpp,cu}, parse_lean.{hpp,cu}, mini_gas_pack.{hpp,cu},
│   │                             # func_compiler.cuh + fc_{builtins,emit_helpers,expr_binop,expr_primary,
│   │                             #   inline_asm,local_decl,opt_arith,scope_const,stmt}.cuh
│   ├── ir/                       # ir_passes.hpp, ir_opt_inline_sroa.{hpp,cu}, ir_opt_loop_tco.{hpp,cu},
│   │                             # ir_opt_unroll.{hpp,cu}, ir_opt_cfg.{hpp,cu}, ir_opt_o3_select.{hpp,cu},
│   │                             # ir_opt_regalloc.cu, ir_opt_simd.{hpp,cu}, ir_lower_x86.cu
│   ├── elf/                      # elf_emit.{hpp,cu}
│   └── arch_d/                   # arch_d_pool.hpp, multi_pch.cpp, arch_d_driver.cpp, hybrid_finalize.{hpp,cpp}
├── linker/                       # GPU-native ELF64 userspace & full-kernel linkers
│   ├── gpu_linker.hpp, gpu_linker_types.hpp, elf_archive_loader.{hpp,cpp}, userspace_linker.cpp
│   ├── gpu_elf_index.cu, gpu_sym_resolve.cu, gpu_reloc_patch.cu, gpu_ld_main.cpp
│   └── kernel/                   # lds_parser.{hpp,cpp}, gpu_klink_pool.hpp, gpu_kernel_link.{hpp,cu},
│                                 # gpu_kallsyms.{hpp,cu}, gpu_sorttable.{hpp,cu}, fast_bzimage.{hpp,cpp}, gpu_kernel_ld_main.cpp
├── host/
│   ├── vfs/                      # thread_pool.hpp, vfs_builder.hpp, vfs_cache.{hpp,cpp}, vfs_scanner.cpp, pch_planner.cpp, vfs_upload.cpp
│   ├── asm/                      # att_{expr,parser,encoder}.{hpp,cpp}, gas_serialize.{hpp,cpp}, mini_elf_builder.{hpp,cpp}, inproc_asm.{hpp,cpp}
│   ├── diag/                     # diag_printer.{hpp,cpp}
│   ├── elf/                      # ar_reader.{hpp,cpp}, ar_writer.{hpp,cpp}, elf_merge.{hpp,cpp}
│   └── verify/                   # ir_elf_verify.{hpp,cpp} (--verify-ir & --verify-elf structural validators)
├── daemon/                       # protocol.h, daemon_state.{hpp,cpp}, daemon_ipc.{hpp,cpp}, daemon_link_cache.{hpp,cpp}, gpucc_client.c
└── driver/                       # cli.{hpp,cpp}, gpu_link_bridge.hpp, linker.{hpp,cpp}, output_writer.{hpp,cpp}, wave_runner.{hpp,cpp}, main.cpp
```
