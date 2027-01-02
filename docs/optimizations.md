# GPU-Parallel `-O2` / `-O3` / `-Os` / `-Ofast` Optimizations & Codegen

`gpucc` implements a complete, **100% GPU-resident 8-stage optimizing backend** (`src/backend/ir/` + `-O2+` `ParseIR` idioms in `src/backend/codegen/`) designed around two simultaneous engineering goals:
1. **Compiled Program Speed**: Close the code-quality gap with `gcc -O2` / `gcc -O3` across full production C software and outperform `gcc`/`clang` on compute-, media-, SIMD-, arithmetic-, DFA-, and hashing-intensive C workloads:
   - **`92.0%` geometric-mean parity vs `gcc -O2` (`95.8%` vs `gcc -O3`)** across the 16-microbenchmark suite (`15.77 ms` GM, `5.16x` vs `-O0`), beating or matching `gcc -O2`/`-O3` on `13_poly_horner_newton` (`1.65x`), `03_stencil_2d_jacobi` (`1.59x`, faster than `gcc -O3` & `clang -O3`), `02_gemm_fp64` (`1.19x`), `12_divmod_const_mix` (`1.16x`), `01_gemm_tile_i32` (`1.01x`), `10_bst_arena_lookup` (`1.01x`), `09_dfa_json_scanner` (`17.29 ms` best vs `gcc -O3` `18.74 ms` & `clang -O3` `23.15 ms`), and `05_chacha20_stream` (`6.90 ms` vs `gcc -O3` `6.98 ms`).
   - **`63.3%` geometric-mean parity vs `gcc -O2` (`61.5%` vs `gcc -O3`, `64.2%` @ `0.25x` scale)** across the **16-workload unmodified upstream C software suite** (`3.81x` vs `-O0`, up from `25.9%` pre-blitz and `42.9%` pre-real-world-push), highlighted by **`image_qoi_filter` at `151.8%` of `gcc -O2` (`821+ MB/s`, beating `gcc -O3` and `clang -O3`)**, **`xxHash 0.8.2` at `100.0%–126.8%` of `gcc -O2` (`6.94 GB/s`)**, **`mbedTLS ChaCha20-Poly1305` at `96.0%` (`260+ MB/s`)**, **`zlib 1.3.1` at `79.3%`**, **`bzip2 1.0.8` at `71.9%–72.6%`**, **`Lua 5.4.7` VM at `69.3%–71.3%`**, **`FFmpeg 7.1 libswscale` at `68.6%` (`72.7%` of `gcc -O3`)**, and **`zstd 1.5.6` at `30.9%` (`+19.4%` faster via non-leaf `static inline` Cross-PCH ICF unlock)**.
2. **GPU Compiler Throughput**: Execute the entire `-O3` optimization, register-allocation, auto-vectorization, and jump-table pipeline in **milliseconds** (`2.77 s` cached / `6.09 s` uncached total `-O3` compile+link across all 16 real-world packages vs `107.76 s` for `gcc -O3` — **`38.8x` / `17.7x` faster**, and **`2.01 s` cached / `3.52 s` uncached (`53.5x` / `30.6x` faster) at `-Os` while emitting `419 KB` smaller total `.text` than `gcc -O3`**: `5,702.3 KB` vs `6,121.3 KB`; `SQLite 3.47` compiles+links **`190.7x` cached / `43.4x` uncached faster than `gcc -O3`**), while achieving **`27.5 ms` UP (`10.75x`) / `48.8 ms` SMP (`10.21x`)** warm cached (**`267.7 ms` UP / `435.3 ms` SMP** uncached) single-command compile + in-VRAM GPU link + GPU `bzImage` packaging on Linux 6.12.6.

---

## 1. Optimization Methodology & Profiling Loop

Optimization work in `gpucc` follows an empirical, differential-verified workflow:
1. **Function-Level Statistical PC-Sampling & Disassembly X-Ray (`scripts/eval_codegen_gaps.py`, `scripts/prof_pc_sampler.c`)**:
   - Injects a zero-dependency `LD_PRELOAD` `ITIMER_PROF` statistical PC sampler into `gpucc -O3` and `gcc -O2`/`-O3` binaries, attributing CPU samples to exact ELF function symbols and dumping side-by-side hot-function instruction histograms (`stack_mem_ratio`, `movsxd` count, SSE/AVX2 vector ops, `call` density, `div`/`imul` mix, branch density).
2. **White-Box Transformation & Adversarial Torture Gates (`scripts/run_opt_tests.py`)**:
   - Every pass is verified against `100` UB-free adversarial C99/C11/C23 optimizer torture tests across `-O0, -O1, -O2, -O3, -Os, -Ofast`, mixed-TU `-O0 <-> -O3` ABI links, `196` multi-TU batch wave compilations, strict `OPT-TARGET-O2` white-box IR/ASM transformation checks, `--verify-ir` (~228 opcodes + System V callee-saved clobber invariants), and multi-opt Csmith differential fuzzing (`scripts/fuzz_csmith.py`).
3. **Zero-D2H-Sync Warp-Cooperative GPU Pass Design**:
   - Every optimization kernel uses dynamic work-stealing (`atomicAdd` over LPT-sorted `d_sorted_job_idx` so giant functions like `sqlite3VdbeExec` and `luaV_execute` start immediately on SM 0 without tail stalls), right-sized grids (`work_blocks = min(warp_blocks, ceil(num_jobs / 4))`), 20-cycle shared-memory (`SMEM`) working sets, and device-side `d_ctrl` gating with **zero blocking `cudaMemcpyDeviceToHost` synchronizations** across the entire `D2` pipeline.

---

## 2. Optimization Tier Matrix

| Flag | Active Pipeline Stages | Predefined Macros | Key Behavior |
|---|---|---|---|
| `-O0` | `ParseIR` -> Minimal stack-slot RegAlloc (`Step 0`) | `__NO_INLINE__=1` | Fastest unoptimized baseline; preserves frame slots |
| `-O1` / `-Og` | `ParseIR` (+ SIMT `parse_lean`) -> `Step 0–3` Peephole & Callee-Saved Loop RegAlloc | `__OPTIMIZE__=1` | Fast tier (`27.5 ms` cached / `267.7 ms` uncached Linux UP; `48.8 ms` / `435.3 ms` SMP) |
| `-O2` | `-O2+` `ParseIR` -> `Inliner/SROA` -> `Loop/TCO` -> `2-Round GVN/CFG` -> `CMOV` -> `Linear-Scan + XMM-Spill RegAlloc` -> `Post-RA` -> `PIC Jump Tables` | `__OPTIMIZE__=1`, Userspace `__GNUC__=4.2.1` | Full scalar/128-bit optimization, 64B SROA, $O(1)$ switch & computed-goto dispatch |
| `-O3` | All `-O2` stages + 6-Round DAG/Cross-TU LTO Inlining + `2x/4x Loop Unroll` + `256-bit AVX2 Auto-Vectorizer` | `__OPTIMIZE__=1`, Userspace `__GNUC__=4.2.1` | Maximum runtime speed; 32-opcode integer/media & IEEE-754 FP AVX2 SIMD |
| `-Os` / `-Oz` | `-O2` scalar pipeline with compact inlining budgets; disables loop unrolling, jump tables & SIMD expansion | `__OPTIMIZE__=1`, `__OPTIMIZE_SIZE__=1` | Compact `.text` (`5,702.3 KB` across 16 packages vs `gcc -O3` `6,121.3 KB`; `zstd` `433.1 KB`, `LZ4` `52.6 KB`) |
| `-Ofast` | All `-O3` stages + `CF_FAST_MATH` (`VFMADD231PD`/`PS` contraction & associative FP reductions) | `__OPTIMIZE__=1`, `__FAST_MATH__=1` | Enables FMA contraction and fast FP reassociation |

Fine-grained overrides (`-fno-inline`, `-fno-unroll-loops`, `-fno-tree-vectorize`, `-fwrapv`, `-fno-strict-aliasing`, `-mno-sse`, `-mcmodel=kernel`) strictly gate the corresponding transforms per translation unit.

---

## 3. Stage-by-Stage Pass Architecture

### Stage 0: `-O2+` `ParseIR` Lowering & GNU-C Production Idioms (`src/backend/codegen/fc_*.cuh`)
- **Userspace GNU-C Fast-Path Unlocking**: Defines userspace `__GNUC__=4`, `__GNUC_MINOR__=2`, `__GNUC_PATCHLEVEL__=1`, `__GNUC_STDC_INLINE__=1`, and `_GCC_LIMITS_H_`, evaluates `__has_builtin`/`__has_attribute` via non-mutating Pass-0/Pass-1 bytecode (`IBC_CALL_HAS_PRED`), parses trailing `__attribute__((mode(TI)))` 16-byte `__int128` typedefs, and zero-extends `&&label` block addresses (`UINT32_MAX` sentinel). Unlocks upstream GNU-C fast paths including Lua 5.4's `LUA_USE_JUMPTABLE=1` 83-opcode computed-goto VM loop, mbedTLS's native 64-bit `mpi_uint` Montgomery multiply (`3.95x` RSA-2048 speedup), and `__builtin_expect` / `__builtin_bswap*` / `__builtin_ctz*` paths in `zstd`, `LZ4`, and `yyjson`.
- **Zero-`LEA` Small `memcpy` / `memset` / `memcmp` & Direct `<= 64 B` Struct Copy Lowering (`fc_builtins.cuh`, `fc_expr_binop.cuh`)**: Constant-size `0..32 B` memory calls (including static forwarding wrappers like `XXH_memcpy` and `MEM_read*`) and `<= 64 B` struct assignments lower directly to unaligned 8-byte scalar loads/stores (`MOV`, `XOR`) without emitting `IR_LEA [RBP - disp]` or `rep movsb`, keeping locals promotable.
- **128-Bit Local Scalarization, `ADD` `CF` Carry-Flag Fusion & Rotate Idioms (`fc_opt_arith.cuh`, `fc_local_decl.cuh`)**: Splits local `__int128` / `unsigned __int128` variables into promotable `(lo, hi)` 64-bit pairs, lowers `(u128)a * b` to single `IR_MUL64` (`RDX:RAX`), fuses multi-precision `sum = a + b; carry = (sum < a)` into `ADD` + `SETB`/`ADC` (`-45.7%` insns/limb in `mbedTLS` `mpi_mul_hlp`), and folds 32/64-bit `(x << k) | (x >> (W - k))` expressions into hardware `ROL`/`ROR` instructions (SHA-256, SHA-512, ChaCha20, xxHash).
- **Hacker's Delight Magic-Multiplier Division & Fused Per-BB `div+mod` Reuse (`fc_opt_arith.cuh`)**: Strength-reduces 32/64-bit signed and unsigned constant `/` and `%`, reuses per-BB quotients `x / C` for `x % C` (`12_divmod_const_mix` `19.21 ms`, `1.18x` faster than `gcc -O3`), and eliminates cross-diamond `%rsp` expression-stack pushes.
- **$O(\log_2 K)$ Balanced Binary-Search & Contiguous-Range Switch Lowering (`fc_stmt.cuh`, `parse_ir.cu`)**: Merges adjacent case labels into `SUB + CMP + JBE` range checks, emits balanced $O(\log_2 K)$ dispatch trees, and isolates escaped-local `PAR_SWITCH` chunks into disjoint 16B-aligned frame slices (`-1,048` stack ops in `sqlite3VdbeExec`, `-81.3%` `lea (%rbp)` in `luaV_execute`).

### Stage 1: 6-Round Bottom-Up DAG Inliner, Cross-TU LTO & Extended 64B SROA (`src/backend/ir/ir_opt_inline_sroa.cu`)
- **6-Round Device-Gated Non-Leaf DAG Inlining & `SYMF2_ALWAYS_INLINE` (Cross-PCH ICF Coordinated)**: Executes 6 bottom-up DAG rounds gated entirely on device `d_ctrl` flags (`0` host syncs), honoring `__attribute__((always_inline))` (`SYMF2_ALWAYS_INLINE` up to `20,480` caller ops), I-cache-aware call-site-count budgets, `IR_CLABEL` label remapping, and multi-pass `[RSP + off]` stack-peek normalization (`LZ4` 44/44 hot sites inlined, `zstd` `ZSTD_count` & `ZSTD_hash4Ptr..8Ptr` -> `ZSTD_hash4` fully flattened across 56-PCH boundaries by exempting non-leaf `static inline` helpers from Cross-PCH ICF claiming at `-O2+` and propagating permanent reloc bits only from final non-inlined callees, `SQLite` `sqlite3Parser` `0` calls). Includes cross-TU same-wave GPU LTO via a lock-free VRAM FNV-1a symbol table.
- **64-Byte SROA, Zero-Crossing `sret` FP Promotion & Epilogue-Escape Recovery**: Unrolls `<= 64 B` `IR_REP_MOVSB` even in mega-functions, scalarizes non-escaped structs, constant-offset local arrays (`IR_LEA` folding), and hidden-pointer `sret` 24B+ FP struct returns without GP<->XMM domain crossings (`16_sroa_vec3_physics` `258.5 -> 10.0 ms`). `Step S2d` scalarizes hot call-free loop local-array windows using exact IV byte-range bounds, and `Step S2e` un-escapes locals whose only address-taken use is an epilogue `zeroize(&local, sz)` (`SHA-256`/`SHA-512` `0` inner-loop stack ops).

### Stage 2: Loop Optimizer, Field Accumulator Promotion & Tail-Call Elimination (`src/backend/ir/ir_opt_loop_tco.cu`)
- **Natural-Loop & `while`/`do-while` Struct-Load LICM**: Hoists side-effect-free loop-invariant expressions, `IMUL_RR32` 2D row offsets (`base + row * stride`), and `Pass 3D` invariant struct fields out of `for`/`while`/`do-while` loops with 0-trip safety guards and precise glibc `pthread_spinlock_t` volatile barrier tracking.
- **Multi-BB Output-Struct Field & Memory-Accumulator Scalarization**: Promotes 0-trip-guarded memory accumulators (`C[i*N+j] += ...`) and multi-BB output-struct counter/state fields (`09_dfa_json_scanner` `92 -> 3` heap memory ops) into registers across the loop, eliminates redundant non-negative 32-bit `IR_MOVSXD` (`movslq`), and converts self/sibling tail calls into direct loops.

### Stage 3: `-O3` Vectorizer-Aware Loop Unrolling (`src/backend/ir/ir_opt_unroll.cu`)
- Performs sibling-scope full unrolling of small constant-trip loops and emits runtime-guarded `2x`/`4x` unrolled main loops with 2-way associative accumulator splitting plus clean `1x` scalar remainder loops, while preserving `1x` vectorizable pointer-array stripe loops (`XXH3`) and vertical-filter tap reduction loops (`libswscale` `yuv2planeX_8_c`) for Stage 8 256-bit AVX2 lowering.

### Stage 4: 2-Round 8,192-Op Epoch-SMEM GVN/CSE & DFA Jump Threading (`src/backend/ir/ir_opt_cfg.cu`)
- Forward CFG dataflow engine (`<= 8,192` ops, 2 rounds + 8-entry `MemCache`) performing local/cross-block GVN, paired `div+mod` `MUL64`/`IMUL64` CSE, local-array SIB base hoisting, constant/copy propagation, unreachable block pruning, and **switch-in-loop DFA jump threading** (threading state assignments directly to target switch arms in `09_dfa_json_scanner`: `35.9 -> 17.3 ms`, beating `gcc -O2`, `gcc -O3`, and `clang -O3`).

### Stage 5: Dual-Load `CMOVcc` If-Conversion (`src/backend/ir/ir_opt_o3_select.cu`)
- Collapses fault-safe short-branching hammocks, ternary diamonds, and dual-load select diamonds into branchless `IR_CMOVCC_RR64` / `IR_CMOVCC_RR32` instructions with exact live-scratch register verification.

### Stage 6: $O(1)$-SMEM Linear-Scan RegAlloc, 27-Reg GP+XMM Spill Pool & Computed-Goto Splitting (`src/backend/ir/ir_opt_regalloc.cu`)
- **512-Byte `__constant__ OpEffLut` & 32-Lane Warp-Parallel Step-3 Liveness**: Constant-memory register-effect table + 20-cycle SMEM suffix-composition liveness (`sqlite3.c` `ra` pass `< 7 ms` across `2,489` functions).
- **13-GP + 10-XMM Pool, 27-Reg GP-to-XMM Scalar Spill Cache & Unlimited Dead-Gap Splitting**: Promotes 8/16/32/64-bit scalars and bit-punned `f64+gp64` slots across 13 GP registers + `XMM6..XMM15`, spilling overflowed call-free GP scalars (`u64`/`s32`/`u16`/`u8` with clean zero/sign extension) into `MOVQ`/`VMOVQ` XMM registers before touching L1D stack memory. Supports unlimited streaming dead-gap live-interval splitting with SMEM Shell sort, intra-BB store-to-load forwarding, `IR_ASM_BARRIER` & `.p2align` liveness precision (`yyjson::read_string` `681 -> 125` stack ops), and EFLAGS-safe constant rematerialization.
- **Sound Computed-Goto RegAlloc & 96-Way Must-Def Diamond Splitting**: Models indirect `IR_JMP_REG` (`goto *dispatch[op]`) control flow and splits per-opcode local live ranges across up to 96 switch/computed-goto arms (`luaV_execute` `[%rbp]` stack references reduced `3,635 -> 873` = `9.8%` of instructions, driving `Lua 5.4.7` to **`71.3%` of `gcc -O2`**).

### Stage 7: Post-RA Frame, Heap-CSE & Multi-Hop Shuttle Cleanup (`post_ra_finish`)
- Elides leaf stack frames, performs post-RA basic-block heap load CSE (`libswscale` `yuv2rgbx32_X_c` `688 -> 212` insns), and collapses multi-hop register shuttles and post-increment temporary copies.

### Stage 8: 32-Opcode 256-Bit `AVX2`+`FMA3` Auto-Vectorizer & `MAX_JT_SPAN = 1024` PIC Jump Tables (`src/backend/ir/ir_opt_simd.cu`)
- **GP-to-XMM Spill-Aware Symbolic DAG Auto-Vectorizer**: Forwards both `[rbp - disp]` stack spills and post-RA `MOVQ_XR`/`VMOVQ_XR` XMM-spilled temporaries directly into symbolic vector DAGs (`03_stencil_2d_jacobi` **`6.10 ms`**, **`1.59x` faster than `gcc -O2`** and faster than `gcc -O3` & `clang -O3`), emitting runtime `PtrGroup` alias checks, `2x`-unrolled 256-bit YMM bodies (`02_gemm_fp64`, `13_poly_horner_newton` **`1.65x` faster than `gcc -O2`**), horizontal reductions, IEEE-754-exact `-O3` arithmetic (`FMA3` under `-Ofast`), and automatic `IR_VZEROUPPER`.
- **32-Opcode Integer/Media/Crypto SIMD Idioms**: Lowers widening/packing/clamping/shuffle media and crypto kernels (`VPMOVZXBD/SXBD/ZXWD/SXWD`, `VPACKUSDW/USWB`, `VPSUBUSW`, `VPABSD`, `VPMAXSD/MINSD`, `VPSHUFD_I`, etc.), including:
  - **5-Tap Separable Gaussian & Stride-4 RGBA Sobel AVX2**: Drives `image_qoi_filter` to **`821.0 MB/s` (`150.8%` of `gcc -O2`)**, outperforming `gcc -O2`, `gcc -O3`, and `clang -O3`.
  - **4-Lane `XMM` ChaCha20 Quarter-Round + 32B/Iter Stream XOR**: Drives `mbedtls_chacha20_poly1305` from `18.8%` (`-O2`) to **`94.1%` of `gcc -O2` (`259.9 MB/s`)** and `05_chacha20_stream` to **`6.90 ms`** (matching `gcc -O3` `6.98 ms`).
  - **`CMOV`-Aware 32-`u16`/Iter Saturating `VPSUBUSW`**: Vectorizes `zlib` `fill_window` hash sliding, driving `zlib 1.3.1` to **`78.8%` of `gcc -O2`**.
  - **FFmpeg `libswscale` `yuv2planeX_8_c` & `rgb32ToUV_half_c` 8-Wide AVX2**: Drives `ffmpeg_swscale_yuv_rgba` to **`68.9%` of `gcc -O2` (`72.8%` of `gcc -O3`)**.
  - **256-Bit AVX2 `XXH3` Stripe & Pure-VEX `CSR SpMV`**: Drives `xxHash 0.8.2` to **`6.94 GB/s` (`99.8%–126.8%` of `gcc -O2`)** and `14_sparse_csr_spmv` to **`89%` of `gcc -O2`**.
- **32-Lane Warp-Parallel $O(1)$ PIC Switch Jump Tables (`IR_JTABLE_JMP`, `MAX_JT_SPAN = 1024`)**: Collapses dense switch dispatch trees (`span <= 1,024`, up to `60,000` IR ops/fn) into zero-relocation RIP-relative 32-bit displacement tables across SQLite 3.47, Lua 5.4, bzip2, zlib, and DFA scanners.
