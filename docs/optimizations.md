# GPU-Parallel `-O2` / `-O3` / `-Os` / `-Ofast` Optimizations & Codegen

`gpucc` implements a complete, **100% GPU-resident 8-stage optimizing backend** (`src/backend/ir/` + `-O2+` `ParseIR` idioms in `src/backend/codegen/`) designed around two simultaneous engineering goals:
1. **Compiled Program Speed**: Close the code-quality gap with `gcc -O2` / `gcc -O3` and outperform `gcc` on compute-, SIMD-, inlining-, arithmetic-, and hashing-intensive C workloads (`82.2%` geometric-mean parity vs `gcc -O2` across the 16-microbenchmark suite, beating `gcc -O2`/`-O3` on `gemm_fp64`, `poly_horner_newton`, `stencil_2d_jacobi`, `inline_call_chain`, `crc32_adler32`, `introsort_u64`, `divmod_const_mix`, and real-world `xxHash 0.8.2` `XXH32/XXH64/XXH3`).
2. **GPU Compiler Throughput**: Execute the entire `-O3` optimization, register-allocation, auto-vectorization, and jump-table pipeline in **milliseconds** (`11.14 ms` `OptRA` / `16.93 ms` total warm compile+link on `ChaCha20`; `66.09 ms` `OptRA` / `137.14 ms` total warm compile+link on `SQLite 3.47`'s `2,489` functions — **`229x` faster than `gcc -O3`**; `77.60 ms` total on `zstd 1.5.6`'s `33` TUs — **`101x` faster than `gcc -O3`**).

---

## 1. Optimization Methodology & Profiling Loop

Optimization work in `gpucc` follows an empirical, differential-verified workflow:
1. **Function-Level Statistical PC-Sampling & Disassembly X-Ray (`scripts/eval_codegen_gaps.py`, `scripts/prof_pc_sampler.c`)**:
   - Injects a zero-dependency `LD_PRELOAD` `ITIMER_PROF` statistical PC sampler into `gpucc -O3` and `gcc -O2`/`-O3` binaries, attributing CPU samples to exact ELF function symbols and dumping side-by-side hot-function instruction histograms (`stack_mem_ratio`, `movsxd` count, SSE/AVX2 vector ops, `call` density, `div`/`imul` mix, branch density).
2. **White-Box Transformation & Adversarial Torture Gates (`scripts/run_opt_tests.py`)**:
   - Every pass is verified against `100` UB-free adversarial C99/C11/C23 optimizer torture tests across `-O0, -O1, -O2, -O3, -Os, -Ofast`, mixed-TU `-O0 <-> -O3` ABI links, `196` multi-TU batch wave compilations, `10/10` strict `OPT-TARGET-O2` white-box IR/ASM transformation checks, `--verify-ir` (~196 opcodes + System V callee-saved clobber invariants), and multi-opt Csmith differential fuzzing (`scripts/fuzz_csmith.py`).
3. **Zero-D2H-Sync Warp-Cooperative GPU Pass Design**:
   - Every optimization kernel uses dynamic work-stealing (`atomicAdd` over LPT-sorted `d_sorted_job_idx` so giant functions like `sqlite3VdbeExec` start immediately on SM 0 without tail stalls), right-sized grids (`work_blocks = min(warp_blocks, ceil(num_jobs / 4))`), 20-cycle shared-memory (`SMEM`) working sets, and device-side `d_ctrl` gating with **zero blocking `cudaMemcpyDeviceToHost` synchronizations** across the entire `D2` pipeline.

---

## 2.Optimization Tier Matrix

| Flag | Active Pipeline Stages | Predefined Macros | Key Behavior |
|---|---|---|---|
| `-O0` | `ParseIR` -> Minimal stack-slot RegAlloc (`Step 0`) | `__NO_INLINE__=1` | Fastest unoptimized baseline; preserves frame slots |
| `-O1` / `-Og` | `ParseIR` -> `Step 0–3` Peephole & Callee-Saved Loop RegAlloc | `__OPTIMIZE__=1` | Default fast tier (`< 500 ms` 1,473-TU Linux SMP builds) |
| `-O2` | `-O2+` `ParseIR` -> `Inliner/SROA` -> `Loop/TCO` -> `CFG/GVN` -> `CMOV` -> `Linear-Scan RegAlloc` -> `Post-RA` -> `PIC Jump Tables` | `__OPTIMIZE__=1` | Full scalar optimization, 64B SROA, $O(1)$ switch jump tables |
| `-O3` | All `-O2` stages + Aggressive/Cross-TU LTO Inlining + `2x/4x Loop Unroll` + `256-bit AVX2 Auto-Vectorizer` | `__OPTIMIZE__=1` | Maximum runtime speed; IEEE-754-exact 256-bit AVX2 SIMD |
| `-Os` / `-Oz` | `-O2` scalar pipeline with compact inlining budgets; disables loop unrolling, jump tables & SIMD expansion | `__OPTIMIZE__=1`, `__OPTIMIZE_SIZE__=1` | Compact `.text` footprint (`zstd` `478.4 KB` vs `gcc -O2` `586.0 KB`) |
| `-Ofast` | All `-O3` stages + `CF_FAST_MATH` (`VFMADD231PD`/`PS` contraction & associative FP reductions) | `__OPTIMIZE__=1`, `__FAST_MATH__=1` | Enables FMA contraction and fast FP reassociation |

Fine-grained overrides (`-fno-inline`, `-fno-unroll-loops`, `-fno-tree-vectorize`, `-fwrapv`, `-fno-strict-aliasing`, `-mno-sse`, `-mcmodel=kernel`) strictly gate the corresponding transforms per translation unit.

---

## 3. Stage-by-Stage Pass Architecture

### Stage 0: `-O2+` `ParseIR` Lowering Idioms (`src/backend/codegen/fc_*.cuh`)
- **Zero-`LEA` Small `memcpy` / `memset` / `memcmp` Inlining (`fc_builtins.cuh`)**: Constant-size `0..32 B` memory calls — including trivial static 3-parameter forwarding wrappers such as `XXH_memcpy` in `xxHash` and `MEM_read*` in `LZ4`/`zstd` — lower directly to unaligned scalar loads/stores (`MOV`, `XOR`) without emitting `IR_LEA [RBP - disp]`, keeping local scalars eligible for register promotion (`xxHash` `7.0x` speedup in Round 1 alone).
- **Hacker's Delight Magic-Multiplier Division & Fused Per-BB `div+mod` Reuse (`fc_opt_arith.cuh`, `fc_expr_binop.cuh`)**: Strength-reduces 32/64-bit signed and unsigned constant `/` and `%` (including 5-op `IR_IMUL64` 64-bit signed magic multiply), reuses an earlier basic-block quotient `x / C` to compute `x % C` in 1 multiply-subtract (or `LEA`), and derives `x / (d_odd * 2^k)` from a cached `x / d_odd` quotient (`12_divmod_const_mix` `31.7 -> 19.25 ms`, beating `gcc -O3`).
- **1-Instruction Widening `64x64 -> 128` Multiply & Promotable `__int128` (`fc_opt_arith.cuh`, `c_type_parser.cuh`)**: Supports `__int128` and `__attribute__((mode(TI)))`, lowering `(unsigned __int128)a * b` to a single `IR_MUL64` / `IR_IMUL64` (`RDX:RAX`) and `((unsigned __int128)a * b) >> 64` to 4 instructions with zero `REP_MOVSB` stack copies.
- **$O(\log_2 K)$ Balanced Binary-Search & Contiguous-Range Switch Lowering (`fc_stmt.cuh`, `parse_ir.cu`)**: Merges adjacent case labels into `SUB + CMP + JBE` range checks and emits balanced $O(\log_2 K)$ dispatch trees in both single-warp `fc_stmt.cuh` and 32-warp `PAR_SWITCH` skeletons (keeping `sqlite3VdbeExec` `ParseIR` at `~21 ms`).

### Stage 1: Snapshot-Isolated Bottom-Up GPU Inliner, Cross-TU LTO & 64B SROA (`src/backend/ir/ir_opt_inline_sroa.cu`)
- **100% Async Device-Gated Multi-Round Inlining**: Runs bottom-up leaf rounds plus an acyclic sink-caller round gated entirely on device `d_ctrl` flags (`0` host D2H syncs). Supports callees with balanced `[RSP + off]` compound-assignment stack peeks and multiple internal `IR_LEAVE; IR_RET` early exits (`chacha20_quarter_round`, `XXH3_scalarRound`, `BIT_addBits`).
- **Call-Site-Count-Aware `-O3` Budgets & Cross-TU Same-Wave GPU LTO**: Single-caller static helpers inline up to `2,048` IR ops at `-O3`; multi-TU single-command/batch builds inline pure external functions (`<= 192` ops) across translation units via a lock-free FNV-1a symbol hash table in VRAM.
- **64-Byte SROA, `sret` Scalarization & `[RSP+off]` Peek Elimination**: Parallel 32-lane SMEM slot classification unrolls `IR_REP_MOVSB` struct copies up to `64 B`, scalarizes non-escaped structs and hidden-pointer `sret` returns (e.g., `Vec3` math in `16_sroa_vec3_physics`, `258 ms -> 10.3 ms`), eliminates redundant `[RSP+off]` push/peek/pop sequences, performs basic-block store-to-load forwarding and reverse-CFG dead-store elimination, and promotes hot FP scalars into `XMM6..XMM15`.

### Stage 2: Loop Optimizer & Tail-Call Elimination (`src/backend/ir/ir_opt_loop_tco.cu`)
- **Natural Loop LICM & Row-Base Hoisting**: Detects back-edge natural loops (`<= 4,096` ops), hoists side-effect-free loop-invariant expressions and 2D row pointers (`base + row * stride`) into loop preheaders, and guards hoisted loads against 0-trip execution.
- **Memory-Accumulator Scalarization & Non-Negative 4-Byte IV Widening**: Promotes 0-trip-guarded loop-invariant memory accumulators (`*acc += ...`, `C[i*N+j] += ...`) into registers across the loop body and replaces signed `IR_MOVSXD` (`movslq`) on provably non-negative 32-bit induction variables with zero-extending 32-bit operations (`-96%` `movslq` in `02_gemm_fp64`, `-2,835` `movslq`s in `sqlite3.c`).
- **Nested `PUSH/POP` Scratch Promotion & Sibling/Self Tail-Call Optimization**: Rewrites balanced `[RSP + 8*d]` expression stacks into scratch GP registers inside loops and converts non-escaping self/sibling tail calls into direct argument-permuted loop jumps (`JMP`).

### Stage 3: `-O3` Remainder-Guarded Loop Unrolling (`src/backend/ir/ir_opt_unroll.cu`)
- Emits a fast runtime trip-count guard, a `2x` or `4x` unrolled main loop (with 2-way associative integer accumulator splitting to break serial dependency chains), and a clean `1x` scalar remainder loop (`[ld.H .. ld.B]`) engineered for seamless replacement (`Case B`) when Stage 8 upgrades the loop to 256-bit AVX2.

### Stage 4: Epoch-SMEM Forward CFG Dataflow, GVN/CSE & Branch Threading (`src/backend/ir/ir_opt_cfg.cu`)
- Compact `2,139`-line PTX forward dataflow engine using epoch-versioned SMEM hash tables for local value numbering (GVN/CSE), constant/copy propagation, strength reduction, constant conditional branch folding, jump threading, and unreachable basic-block pruning.

### Stage 5: Branchless `CMOVcc` Diamond If-Conversion (`src/backend/ir/ir_opt_o3_select.cu`)
- Collapses fault-safe short-branching hammocks and ternary diamonds (`JCC + MOV + JMP + MOV`) into branchless `IR_CMOVCC_RR64` / `IR_CMOVCC_RR32` instructions with exact live-scratch register verification (`04_introsort_u64`, `10_bst_arena_lookup`).

### Stage 6: $O(1)$-SMEM Warp-Parallel Linear-Scan Register Allocator (`src/backend/ir/ir_opt_regalloc.cu`)
- **512-Byte `__constant__ OpEffLut`**: Replaces giant opcode switches with a 512-byte constant-memory register-effect lookup table + `__noinline__` rare-opcode fallback, shrinking kernel SASS from `~121K` lines (`242` regs) to `~38K` lines (`141` regs) and eliminating SM L1I thrashing.
- **13-GP Pool (`RCX` Unbanned), Dead-Gap Live-Interval Splitting & Constant Rematerialization**: Allocates across 13 GP registers (`RBX, R12–R15` callee-saved + `RSI, RDI, R8, R9, R10, R11, RDX, RCX` in call-free intervals) and `XMM6..XMM15` up to `65,536` IR ops per function. Splits multi-phase stack locals across dead gaps (`RA_CAND_MAX = 384`, verified via the Single-Entry Store-Headed Theorem and 64-bit `ht_touch_mask`/`ht_def_mask` pre-filters) with zero extra register-to-register copies, and rematerializes EFLAGS-safe single-def constants in place (`0` GP registers consumed).
- **32-Lane Warp-Parallel $O(1)$ SMEM Step-3 Liveness (`opt_regalloc_step3_o2`)**: Computes exact per-instruction register and EFLAGS liveness in 20-cycle zero-bank-conflict SMEM tiles (`ws.s3_u`, `ws.s3_k`, `ws.s3_fl`, union-aliased with `0` extra SMEM) via 5-step `__shfl_down_sync` warp suffix composition, accelerating Step 3 **`22.5x`** on ChaCha20 and cutting `sqlite3.c` `ra` wall time from **`~488 ms` to `6.88 ms` (`70.9x` faster)**. Runs at `3` blocks/SM (`100 KB` SMEM carveout, `246` blocks = `984` warps across all 82 SMs) using `cudaMallocAsync` pooled scratch.

### Stage 7: Post-RA Frame & Shuttle Cleanup (`post_ra_finish`)
- Parallel post-RA pass that elides `push rbp; mov rbp, rsp; sub rsp, N; leave` on stack-free leaf functions and eliminates residual self-moves and dead stores.

### Stage 8: 256-Bit `AVX2`+`FMA3` Auto-Vectorizer & Post-RA $O(1)$ PIC Jump Tables (`src/backend/ir/ir_opt_simd.cu`)
- **Spill-Aware Symbolic DAG Auto-Vectorizer**: Analyzes post-RA counted loops (`4`-wide `double`/`int64_t` and `8`-wide `float`/`int32_t` in `YMM0..YMM15`), including loops where GP register pressure forced iteration-private SSA temporaries onto `[rbp - disp]` stack slots (`03_stencil_2d_jacobi` `25.2 -> 8.4 ms`). Emits runtime pointer-overlap alias guards (`PtrGroup` interval checks falling back to the exact scalar loop on overlap), **`2x`-unrolled 256-bit AVX2 vector bodies** using disjoint YMM register pairs (`02_gemm_fp64` `5.14 ms`, `13_poly_horner_newton` `11.40 ms`), associative horizontal vector reductions, IEEE-754-exact `vmulpd`+`vaddpd` at `-O3` (`vfmadd231pd`/`ps` gated on `-Ofast`), specialized 4-wide VEX gather for CSR `SpMV` (`14_sparse_csr_spmv`), bit-exact 256-bit AVX2 `VPMULUDQ`+`VPADDQ`+`VPERMPD` stripe vectorization for `XXH3` (`xxHash` `104.4%` of `gcc -O2`), and automatic `IR_VZEROUPPER` insertion to prevent AVX-SSE transition penalties. Strictly disabled under `-mno-sse` / `-mcmodel=kernel` / `-fno-tree-vectorize` / `-Os`.
- **32-Lane Warp-Parallel & 16-GP Bit-Parallel Post-RA $O(1)$ PIC Switch Jump-Table Collapser (`IR_JTABLE_JMP`)**: Runs as the final IR transform before `ir_lower_x86.cu` (immune to upstream `IR_NOP` index shifts) on functions up to `60,000` IR ops at `-O2` and `-O3`. Scans candidate switch trees in 32-lane coalesced parallel, validates external branch isolation in one coalesced pass, and evaluates 16-register bit-parallel dead-scratch masks across all unique case targets in 32-lane parallel (`SQLite simd` pass `147.0 ms -> 8.6 ms`). Emits zero-relocation RIP-relative 32-bit signed displacement tables (`IR_JTABLE_JMP` + `IR_JTABLE_TARGET`), collapsing all **83 VM opcodes of Lua 5.4's `luaV_execute`** into a single indirect jump and **60+ switches in SQLite 3.47**.
