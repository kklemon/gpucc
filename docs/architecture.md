# Architecture

`gpucc` is an end-to-end **C99 / C11 / C17 / C23 & GNU-C** compiler and **GPU-native ELF64 linker** built as a modular CMake project (`-rdc=false` across all CUDA translation units for peak SASS/register efficiency). Pure-host C++ orchestration (`gpucc_host`) manages VFS caching, IPC, and async CUDA memory pools, while preprocessing, lexing, structural indexing, type/declaration analysis, diagnostics, IR generation, 8-stage `-O2`/`-O3` IR optimization, register allocation, x86-64/SSE2/AVX2/FMA3 machine-code lowering, ELF64 object emission, and ELF64 executable/kernel linking all execute directly on the GPU.

---

## End-to-End GPU Compilation & Linking Pipeline

```mermaid
flowchart TD
    VFS["Host VFS + inotify / Parallel fstatat + /dev/shm WC-DMA<br/>+ 56-PCH Tail-Shaving Planner (src/host/vfs/, 0.01–0.11 ms warm)"] --> PP["GPU Preprocessor + Incremental Pass-0 + 2-Way p1hdr<br/>+ Warp-Coop Pass-2 + 56-Anchor Multi-PCH (src/frontend/preprocess/)"]
    PP --> TUC["256-Thread SMEM Merkle-SHA256 TU ELF Cache<br/>(src/driver/tu_elf_cache*, ~0.4 ms digest + lookup)"]
    TUC -- "100% / Partial Cache Hit" --> D5
    TUC -- "Uncached / Modified TUs" --> LEX["Fused 9-State DFA Monoid Lexer<br/>(src/frontend/lexer.cu, emit+classify)"]
    LEX --> IDX["Vectorized Brace Indexer<br/>(src/frontend/struct_index.cu, 37B tok/s)"]
    IDX --> D0["D0: Lazy-Zero CoW PCH Clone + 32-Lane Decl<br/>+ Coop Reachability BFS + 2-Stage Cross-PCH ICF (src/backend/decl/)"]
    D0 --> D1["D1: SIMT parse_lean (< -O2) + Work-Stealing Parse → 16B IrOp Arena<br/>+ Bitonic Sched + PAR_SWITCH O(log K) Split (src/backend/codegen/)"]
    D1 --> D2["D2: 8-Stage GPU -O2/-O3/-Os/-Ofast Optimizer (Dynamic SM Grid)<br/>Inliner/LTO/SROA → Loop/TCO → Unroll → CFG/GVN<br/>→ CMOV → O(1)-SMEM RegAlloc → Post-RA → AVX2/JTABLE (src/backend/ir/)"]
    D2 --> D3["D3: Zero-Sync Parallel GPU x86-64 / SSE2 / AVX2 / FMA3 Encoder<br/>(src/backend/ir/ir_lower_x86.cu)"]
    D3 --> D4["D4: Warp-Parallel GPU ELF64 Emitter + In-VRAM Arena<br/>+ Async Cached Mini-GAS Merge (src/backend/elf/)"]
    D4 --> TUC
    D4 --> D5["D5: GPU-Native ELF64 Linkers<br/>Userspace (gpucc-ld / UserspaceLinkerCache)<br/>Full Linux Kernel (gpucc-kernel-ld + kallsyms + sorttable + GPU Gzip/CRC32 bzImage)"]
    PP -.-> DIAG["Source-Mapped GpuDiagArena<br/>exact file:line:col errors & warnings"]
    D0 -.-> DIAG
    D1 -.-> DIAG
```

---

## 1. Host VFS, `inotify` Validation, Two-Tier Persistent WC-DMA Cache & 56-PCH Planner (`src/host/vfs/`)

Before launching GPU kernels, the host discovers reachable headers via multi-threaded POSIX `open/fstat/read` and SIMD `memchr('#')` BFS (`vfs_scanner.cpp`), detects `#ifndef` / `#pragma once` guards, deduplicates files, plans config-aware `#ifdef`-pruned Multi-PCH header closures (`pch_planner.cpp`, up to **56 composite, single-TU critical-path pre-define, and Phase-6 tail-shaving PCH anchors** on `>= 1,000`-TU builds — cutting Linux 6.12.6 SMP post-PCH tokens by **`-39.5%`**, from `102.96M` to `62.29M`), and uploads the deduplicated source slab into VRAM (`vfs_upload.cpp`).

Across both resident daemon (`daemon_state.cpp`) and standalone builds (`persistent_cache.cpp`):
- **Linux `inotify` + Parallel `O_PATH`/`fstatat` 4-Slot LRU VFS Snapshots**: Resident `DaemonVfsSnapshot` slots arm kernel `inotify` watches on tracked directories and fall back to multi-threaded directory-grouped `O_PATH`/`fstatat()` sweeps, dropping warm `HostVFS+H2D` to **`0.01 ms`** on single-TU builds and **`0.11 ms`** across `1,473` Linux kernel TUs (`~60×` faster than serial `stat()`).
- **Two-Tier Persistent Content-Addressed Cache (`/dev/shm/gpucc_cache` L1 + Opt-In `/var/tmp/gpucc_cache` L2)**: Persists validated VFS snapshots (`.gvfs`), Preprocessor Pass-0 + `PpPchState` macro tables (`.gpp0`), 2-way `p1hdr` expansion caches (`.gpphc`), and Multi-PCH `TuEnv` slabs (`.gpch`) across process restarts using a 4-stream Write-Combined (`cudaHostAllocWriteCombined`) pinned GDDR6X DMA engine (`WcH2dPool`).
- **Lazy `cudaLimitStackSize` Escalation & Reusable VRAM Accounting**: Initializes CUDA threads with a compact `16 KB` frontend stack (`ensure_cuda_stack_size`, escalating lazily to `20 KB` in `D0` and `56 KB` in `D1` only when uncached functions compile) and defers loading the `1.90 GiB` Arch-D `GpuPchContext` slab whenever `GpuTuElfCache` hits, saving **~4.35+ GiB VRAM** on cached builds while `cudaDeviceGetDefaultMemPool` + reusable slab accounting (`gpu_arch_d_reusable_vram_bytes()`) keeps `1,473`-TU uncached waves single-wave with zero OS page-table churn.

---

## 2. Shared GPU Frontend & Source-Mapped Diagnostics (`src/frontend/`, `src/core/diag.hpp`)

Orchestrated by `src/frontend/frontend.cpp` and `src/frontend/preprocess/pp_driver.cpp`:

### GPU Preprocessor (`src/frontend/preprocess/`)
- **Pass 0 & Incremental Header-Suffix Rebase (`pp_pass0.cu`)**: Indexes `#` directives across VFS files using the 9-state lexical DFA, builds the shared macro table (`VfsMacroDef`), compiles `#if` bytecode (`pp_if_bc.cuh`, `pp_if_expr.cuh`, including `IBC_CALL_HAS_PRED` non-mutating bytecode evaluation of `__has_builtin` / `__has_attribute` so `compiler_attributes.h` and glibc headers stay 100% cacheable), evaluates constant function-like macro invocations in `#if` expressions (such as glibc `__GNUC_PREREQ` / `__GLIBC_PREREQ` and Linux `IS_ENABLED`), defines userspace GNU-C 4.2.1 feature macros (`__GNUC__=4`, `__GNUC_MINOR__=2`, `__GNUC_PATCHLEVEL__=1`, `__GNUC_STDC_INLINE__=1`, `_GCC_LIMITS_H_`), and supports C23 `#elifdef`, `#elifndef`, `#embed`, `#warning`, and `__VA_OPT__`. On warm single-TU compiles with unchanged headers, a 5-kernel single-sync incremental header-suffix Pass 0 scans only `fid=0` (`0.57 ms`) while rebasing cached header directives in place.
- **Pre-split (`pp_presplit.cu`)**: Splits large source gaps across parallel GPU blocks for load-balanced expansion.
- **Pass 1 Fast & Fallback (`pp_pass1_fast.cu`, `pp_pass1_fallback.cu`) & GPU `#include` Closure Bitset (`-MD`/`-MMD` Depfiles)**: `pp_pass1_fast.cu` stays isolated from the full macro expander (~30 KB SASS) for L1I locality and caches up to **6 levels of nested pure-guarded headers** in a 2-way set-associative VRAM + persistent `/dev/shm` header cache (`p1hdr`, `44/44` standard glibc headers cached). Complex `#if` expressions fall back to `pp_pass1_fallback.cu`. When `-M`/`-MM`/`-MD`/`-MMD` is active, both Pass-1 kernels record an exact per-TU `#include` closure bitset (`d_tu_inc_bits`, inheriting Multi-PCH header dependencies via `d_tmpl_fids` and classifying `-isystem`/`-idirafter`/builtin system headers vs. `-I`/`-iquote` user headers for `-MM`/`-MMD`), emitting Make/Ninja-escaped `.d` files (`-MF`, `-MT`, `-MQ`, `-MP`, `-MG`) on both cold waves and `.gtup` TU cache hits while `daemon_ipc.cpp` coalesces up to 64 concurrent `ninja -jN` `-c -MD -MF <out>.d -MT <out>.o` invocations into a single GPU wave.
- **Warp-Cooperative Pass 2 (`pp_pass2.cu`)**: GPU tile builder (`k_pp_build_tiles`) + CTA early-cull + 32-lane warp-cooperative miss expansion (`k_pp_expand_misses<<<workers, 32>>>`, `5.0×` faster on wide kernel waves) backed by a lock-free 2-way header expansion cache (`pp_expand_iter.cuh`, `pp_expand_rec.cuh`). Warm single-TU glibc preprocessing completes in **`0.57–0.70 ms`**, and all `1,473` Linux 6.12.6 SMP TUs (`274.6 MB` output) preprocess in **`15.6 ms`**.

### Post-Preprocessor GPU Merkle-SHA256 TU ELF Cache (`src/driver/tu_elf_cache*`)
- After running full VFS disk validation and full GPU preprocessing on every TU, `tu_elf_cache_gpu.cu` computes a **256-bit cryptographic Merkle-SHA256 digest** over every preprocessed byte (`ts.d_src[pp_off..+pp_len]`) + compiler binary ABI salt + `compile_flags` + per-TU PCH signature using a 256-thread bank-conflict-free SMEM-coalesced (`s_tile[256 * 17]`) GPU kernel (`~0.4 ms` across `1,473` TUs).
- Hits map zero-copy directly into persistent VRAM + monotonic host slabs (and L1 `/dev/shm` `.gtup` packs filtered by wanted missing digests prior to VRAM upload); partial incremental hits (`1..75%` modified TUs) repack and compile only the changed TUs as a compact sub-wave (`GPUCC_NO_TU_CACHE=1` or `GPUCC_COLD_CACHE=1` forces full uncached compilation).

### Fused 9-State DFA Monoid Lexer (`src/frontend/lexer.cu`)
- Packs C99/C11/C17/C23 lexical states (normal, `//` comment, `/*` comment, string/char literals, UTF-8/UTF-16/UTF-32 prefixes, binary literals `0b`, C23 digit separators `'`, escapes) into a 64-bit finite transformation monoid resolved via parallel prefix scan (`CHK_HAS_CONT` line-splice cached).
- Shared-memory-staged tokenization fuses token emission and inline keyword/literal classification into coalesced Structure-of-Arrays (`TokenStreamSoA`) arrays across `-std=c89`..`-std=gnu23` (default `-std=gnu17`).

### Vectorized Structural Brace Indexer (`src/frontend/struct_index.cu`)
- Computes `( )`, `[ ]`, and `{ }` nesting depth via vectorized `uint4` scan and `cub::DeviceRadixSort` (`gpu_primitives.cu`) to build an $O(1)$ delimiter match table (`d_match[]`), enabling $O(1)$ body skipping in `D0` and intra-function parallel splitting in `D1`.

### Lock-Free GPU Source-Mapped Diagnostics (`src/core/diag.hpp`, `src/host/diag/diag_printer.cpp`)
- Every GPU stage (`PP`, `Lexer`, `Decl`, `ParseIR`) records structured `GpuDiagRec` entries (`DIAG_ERROR`, `DIAG_WARNING`, `DIAG_NOTE`) atomically into a device `GpuDiagArena` without halting sibling TUs.
- On the host, `diag_printer.cpp` reconstructs exact `file:line:col` coordinates across `#include` chains, macro expansions, `#line` directives, and Multi-PCH slabs (`PpSourceMapSnapshot`) and renders GCC/Clang-compatible caret diagnostics (`-pedantic-errors`, `-Werror`, `-fsyntax-only`).

---

## 3. GPU Backend Pipeline — Architecture D (`src/backend/`)

Orchestrated by pure-host `src/backend/arch_d/` (`arch_d_driver.cpp`, `multi_pch.cpp`, `hybrid_finalize.cpp`, `arch_d_pool.hpp`):

1. **D0 — Lazy-Zero CoW PCH Clone, Declaration Pass, Dead-Function BFS & 2-Stage Cross-PCH ICF (`src/backend/decl/`)**:
   - `decl_pass.cu` (`decl_top_fast.cuh`, `decl_warp_scan.cuh`, `decl_deferred.cuh`, `decl_warp_inits.cuh`): Lazy-zero `uint4` vectorized L2-grouped Multi-PCH cloning (`k_clone_pch_envs`, `11.57 -> 4.47 ms`, eliminating ~1.95 GB/wave dead zeroing) with per-TU right-sized `TuEnv` slabs (`>= 256` TUs), 16-warp giant/small-wave prescan, 32-lane `is_expr` enum evaluation & 128-bit struct bloom filtering, full C11/C23 type/declaration semantics (`_Static_assert`, `_Alignas`/`_Alignof`, `_Atomic`, `_Thread_local`, `typeof`/`typeof_unqual`, `constexpr`, `nullptr_t`, `bool`, fixed-underlying-type enums, `[[]]` attributes, `SYMF2_ALWAYS_INLINE`, ELF64 symbol visibility via `__attribute__((visibility(...)))` / `[[gnu::visibility(...)]]` / `#pragma GCC visibility push/pop` / `-fvisibility=*`, priority `.init_array`/`.fini_array` `__attribute__((constructor(P)/destructor(P)))`, `-fcommon` `SHN_COMMON` tentative globals, shared `-fPIC` GOT/TLS & interposition-safe `SYMF_NOINLINE` semantics, leading & trailing `__attribute__((mode(TI)))` 128-bit integers, anonymous structs/unions, bitfields), and warp-cooperative global initializers.
   - `reach_classify.cu`: Race-free warp-cooperative reachability BFS (`k_reach_expand_coop`) pruning dead `static inline` header helpers, lazy deferred signature parsing, and const/inline classification.
   - `icf.cu`: 2-stage lock-free **Cross-PCH + cross-TU GPU Identical-Code-Folding** (`47.4%` net live functions folded on Linux 6.12.6 SMP, including `IR_ASM_BARRIER` kernel helpers with `TK_ASM` / PCH `is_inline_asm` pre-filtering and descending token-length fallback sorting; non-leaf `SYMF_INLINE` / `SYMF2_ALWAYS_INLINE` functions are exempted at userspace `-O2+` so 6-round non-leaf DAG inlining across PCH headers is never impeded).

2. **D1 — SIMT `parse_lean` & Work-Stealing Parse to IR (`src/backend/codegen/`)**:
   - `parse_lean.cu`: Lightweight warp-SIMT fast-path compiler active by default on `< -O2` and Linux kernel waves (`+20.6%` of live kernel functions — pre-handling **68.0%** of all live kernel functions alongside Cross-PCH ICF; gated off at `-O2+` so `-O2`/`-O3`/`-Os` builds always receive full `func_compiler.cuh` arithmetic/SROA lowering).
   - `parse_ir.cu` + `func_compiler.cuh` (`fc_*.cuh`): GPU SMEM bitonic-scheduled (`k_par_sort_sched`), persistent cross-function SMEM symbol/field-cached (`s_sym_cache`/`s_field_cache`), work-stealing + dedicated `Solo-SM` (16–32 SMs at 1 warp/SM) C-to-IR compiler emitting compact 16-byte `IrOp` micro-ops (~228 opcodes), followed by 4× device-gated post-IR reachability. Giant functions (e.g., `sqlite3VdbeExec`, `luaV_execute`) split across 32-warp parallel chunks (`PAR_SWITCH` with $O(\log_2 K)$ range-merged binary-search skeletons and disjoint 16B-aligned escaped-chunk frame slicing, `PAR_IF`, `PAR_SEQ`) and stitch in parallel.
   - At `-O2+`, `D1` lowers small constant-size `memcpy`/`memset`/`memcmp` (`0..32 B`, including trivial static forwarding wrappers) and `<= 64 B` struct assignments inline without `IR_LEA` stack escapes or `rep movsb`, scalarizes local `__int128` variables into `(lo, hi)` pairs with `ADD` `CF` carry-flag fusion and 1-instruction `64x64->128` widening `IR_MUL64`/`IR_IMUL64`, folds 32/64-bit shifts into `ROL`/`ROR` rotates, zero-extends `&&label` block addresses (`UINT32_MAX` sentinel for `LUA_USE_JUMPTABLE`), emits Hacker's Delight magic-multiplier division with per-BB `div+mod` quotient reuse, and eliminates cross-diamond `%rsp` pushes.
   - `mini_gas_pack.cu` + `hybrid_finalize.cpp`: Compacts complex directive/label GNU inline-`asm` functions on a dedicated non-blocking CUDA stream (`MiniPackAsyncState`) into zero-copy THP-backed double-buffered pinned host memory (`MiniPinnedVec<T>`) concurrently with `D3` x86 lowering and `D4` ELF layout, backed by 32-shard 128-bit RAM + `/dev/shm` Mini-GAS / Merged-ELF64 caches for zero-fork in-process assembly (`src/host/asm/`).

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

5. **D4 — Warp-Parallel GPU ELF64 Emission, Zero-Overhead DWARF v4 (`-g`) Injection & Zero-D2H In-VRAM Arena (`src/backend/elf/elf_emit.cu`, `src/backend/dwarf/dwarf_builder.cpp`)**:
   - 32-lane warp-cooperative layout and ELF64 emitter generating complete relocatable `.o` images in VRAM in **`1.98–2.80 ms`** across `1,473` Linux kernel TUs (`4.5×` faster than single-thread-per-TU emission). When linking on GPU (`--gpu-ld`), object slices remain directly in VRAM (`VramLinkArena`) with selective pinned D2H only for the ~8% hybrid inline-`asm` TUs (`hybrid_finalize.cpp`).
   - **Zero-Divergence DWARF v4 Debug Pipeline (`-g`, `-g1`/`-gline-tables-only`, `-ggdb`, `-gdwarf-4`)**: When `CF_DEBUG_INFO` is inactive, all debug sidecar pointers (`d_ir_loc`, `d_ir_to_byte`, `d_dbg_vars`, `d_dbg_func_meta`) remain `nullptr` (0 bytes VRAM, 0 extra IR ops). When enabled, `IrRec` records out-of-band `tagged_pp_off` source offsets (`DBG_LOC_PROLOGUE_END`) without inserting pseudo-ops into the `IrOp` stream — guaranteeing **bit-identical `.text` machine code** with vs. without `-g` (`-fcompare-debug`) across `-O0..-O3,-Os`. All 8 `-O2`/`-O3` IR passes propagate `d_ir_loc` (`ir_loc_util.cuh`), `ir_opt_regalloc.cu` updates `DbgLocalVar::reg_dwarf` / `DBG_VAR_CONST_VAL` for register-promoted locals and parameters, `k_compact_func_line_samples` (`ir_lower_x86.cu`) compacts monotonic `(code_off, tagged_pp_off)` samples on GPU, and `dwarf_builder.cpp` synthesizes DWARF v4 `.debug_str`, `.debug_abbrev`, `.debug_line`, `.debug_info` (covering full C types, `const_mask` `DW_TAG_const_type` chains, bitfields, enums, functions, parameters, locals, and globals), `.debug_aranges`, `.debug_frame` (CIE v4 + FDEs for framed and frameless leaf functions), and `.rela.debug_*` in parallel across host worker threads before `.gtup` TU ELF caching.

---

## 4. GPU-Native ELF64 Linkers (`src/linker/`)

`gpucc` includes both a general-purpose userspace ELF64 linker (`gpucc-ld` / `--gpu-ld`) and a dedicated Linux kernel linker (`gpucc-kernel-ld`):
- **Userspace Linker (`src/linker/userspace_linker.cpp`, `gpu_elf_index.cu`, `gpu_sym_resolve.cu`, `gpu_reloc_patch.cu`, `elf_archive_loader.cpp`)**: 100% GPU-native across all userspace ELF64 output modes (`GPUCC_STRICT_GPU_LD=1` verified with zero host-`ld` fallback):
  - **Shared libraries (`-shared`, `ET_DYN` `.so`)**: Base-`0` `PT_LOAD` + `PT_DYNAMIC` + `PT_GNU_RELRO` + `PT_GNU_STACK` + `PT_TLS` layout (`crti.o`/`crtbeginS.o`..`crtendS.o`/`crtn.o`), `.gnu.hash` Bloom filter + bucket/chain table, exported `.dynsym`/`.dynstr`, `DT_SONAME` (`-Wl,-soname`), `DT_RUNPATH`/`DT_RPATH` (`-Wl,-rpath`, `$ORIGIN`, `--disable-new-dtags`), `R_X86_64_RELATIVE` base-relocation synthesis for `R_X86_64_64` data pointers & sorted `.init_array`/`.fini_array` priority constructors/destructors, ELF visibility enforcement (`STV_DEFAULT`, `STV_HIDDEN`, `STV_PROTECTED`, `STV_INTERNAL`, `-Bsymbolic`, `-Bsymbolic-functions`), and positional `--as-needed`/`--no-as-needed` + transitive `DT_NEEDED` symbol resolution via `-Wl,-rpath-link`/`DT_RUNPATH`.
  - **Position-independent & standard executables (`-pie` `ET_DYN`, `-no-pie` `ET_EXEC`, `-static`, `-nostdlib`, `-rdynamic`)**: ASLR `Scrt1.o` startup, `.interp`, `.plt`/`.got`/`.rela.dyn`/`R_X86_64_COPY`, `_Thread_local` `PT_TLS`, GNU `ar` & thin archives (`--whole-archive`, `--start-group`/`--end-group`), and custom `.lds` linker scripts (`AT(...)`, `PROVIDE`, `__start_<sec>`/`__stop_<sec>`, `/DISCARD/`).
  - **Relocatable partial linking (`-r` / `--relocatable`, `ET_REL` `.o`)**: Merges input sections, resolves intra-module local references while preserving `SHT_RELA` sections with remapped offsets/symbol indices and `SHN_COMMON` tentative symbols (`-fcommon`), and concatenates/relocates DWARF v4 `.debug_*` sections (`-Wl,-S`/`--strip-debug`/`-s`/`--strip-all`) across both the `host_fast` path and the 82-SM `k_patch_relocs` GPU kernel (`GPUCC_FORCE_GPU_USER_LD=1`). In daemon mode, `UserspaceLinkerCache` (`src/daemon/daemon_link_cache.cpp`) caches parsed CRT startup objects and system DSO exports across builds, linking warm executables and shared libraries in **`0.37–0.60 ms`**.
- **In-VRAM Linux Kernel Linker & GPU `bzImage` Emitter (`src/linker/kernel/`)**: Evaluates `arch/x86/kernel/vmlinux.lds` (`lds_parser.cpp`, preserving non-`SHF_ALLOC` `.debug_*` sections and relocating them into `vmlinux` unless `--strip-debug`/`-s` is requested), caches parsed object headers/relocations via a 32-shard 4-lane full-content 128-bit `ParsedObj` cache, scatters `1,496` kernel objects directly from VRAM / 2 MB THP-pinned buffers (`gpu_kernel_link.cu`), synthesizes `kallsyms` (`gpu_kallsyms.cu`) and sorts `__ex_table` (`gpu_sorttable.cu`) on GPU without 3-pass GNU `ld` relinking, and emits a bit-exact bootable x86 `bzImage` on GPU via a **512-block RFC-1952 stored-deflate + warp-shuffle GF(2) CRC32 kernel** streamed across dual `vmlinux`/`bzImage` CUDA streams (`12.4–24.4 ms` link+`bzImage`; **`25.51 ms` UP / `46.18 ms` SMP total cached compile+link**, **`269.61 ms` UP / `442.00 ms` SMP uncached**).

---

## 5. Source Layout

```text
src/
├── core/                         # POD types, IR opcodes (~228 ops), x86-64/AVX2/ELF64/DWARF4 defs, diagnostics, CUB
│   ├── macros.hpp, types.hpp, c_types.hpp, ir_op.hpp, diag.hpp, dbg_ir.hpp, dwarf_defs.hpp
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
│   ├── ir/                       # ir_passes.hpp, ir_loc_util.cuh, ir_opt_inline_sroa.{hpp,cu}, ir_opt_loop_tco.{hpp,cu},
│   │                             # ir_opt_unroll.{hpp,cu}, ir_opt_cfg.{hpp,cu}, ir_opt_o3_select.{hpp,cu},
│   │                             # ir_opt_regalloc.cu, ir_opt_simd.{hpp,cu}, ir_lower_x86.cu
│   ├── elf/                      # elf_emit.{hpp,cu}
│   ├── dwarf/                    # dwarf_builder.{hpp,cpp} (parallel DWARF v4 .debug_* builder & ET_REL injector)
│   └── arch_d/                   # arch_d_pool.hpp, multi_pch.cpp, arch_d_driver.cpp, hybrid_finalize.{hpp,cpp}
├── linker/                       # GPU-native ELF64 userspace & full-kernel linkers
│   ├── gpu_linker.hpp, gpu_linker_types.hpp, elf_archive_loader.{hpp,cpp}, userspace_linker.cpp
│   ├── gpu_elf_index.cu, gpu_sym_resolve.cu, gpu_reloc_patch.cu, gpu_ld_main.cpp
│   └── kernel/                   # lds_parser.{hpp,cpp}, gpu_klink_pool.hpp, gpu_kernel_link.{hpp,cu},
│                                 # gpu_kallsyms.{hpp,cu}, gpu_sorttable.{hpp,cu}, fast_bzimage.{hpp,cpp}, gpu_kernel_ld_main.cpp
├── host/
│   ├── vfs/                      # thread_pool.hpp, vfs_builder.hpp, vfs_cache.{hpp,cpp}, persistent_cache.{hpp,cpp},
│   │                             # vfs_scanner.cpp, pch_planner.cpp, vfs_upload.cpp
│   ├── asm/                      # att_{expr,parser,encoder}.{hpp,cpp}, gas_serialize.{hpp,cpp}, mini_elf_builder.{hpp,cpp}, inproc_asm.{hpp,cpp}
│   ├── diag/                     # diag_printer.{hpp,cpp}
│   ├── elf/                      # ar_reader.{hpp,cpp}, ar_writer.{hpp,cpp}, elf_merge.{hpp,cpp}
│   └── verify/                   # ir_elf_verify.{hpp,cpp} (--verify-ir & --verify-elf structural validators)
├── daemon/                       # protocol.h, daemon_state.{hpp,cpp}, daemon_ipc.{hpp,cpp}, daemon_link_cache.{hpp,cpp}, gpucc_client.c
└── driver/                       # cli.{hpp,cpp}, gpu_link_bridge.hpp, linker.{hpp,cpp}, output_writer.{hpp,cpp},
                                  # tu_elf_cache.{hpp,cpp}, tu_elf_cache_gpu.cu, wave_runner.{hpp,cpp}, main.cpp
```
