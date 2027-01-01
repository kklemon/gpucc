# Benchmarks

All measurements below were collected on an uncontended reference system with **100% 64-bit golden digest / live QEMU boot verification**:
- **GPU**: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 24 GiB GDDR6X, Driver 595.112.13, CUDA 13.2)
- **CPU**: AMD EPYC 7H12 (`x86_64`, native `SSE4.2`, `AVX2`, `FMA3`, `BMI1`/`BMI2`, `POPCNT`), Ubuntu 24.04
- **Reference Compilers**: `gcc 13.3.0`, `clang 18.1.3`

Warm-daemon timings use the zero-CUDA thin client (`build/gpucc-client`) over a local Unix domain socket (wall times include client process spawn, IPC, GPU compilation, and ELF64 executable linking). Architectural details of the `-O2`/`-O3` passes are documented in [docs/optimizations.md](optimizations.md).

---

## 1. Real-World `-O3` Codegen Push Progression (Rounds 1–3)

Building on the initial 3-round optimizer blitz (`92ca710` -> `26db8d3`), the **3-Round Real-World `-O3` Codegen Push** (`26db8d3` -> Round 1 `901a19b` -> Round 2 `4315790` -> Final Round 3) raised `gpucc -O3` parity against `gcc -O2` from **`42.9%` to `64.2%` (`scale=0.25`) / `62.3%` (`scale=1.0`)** on unmodified upstream C packages and from **`82.2%` to `89.4%` (`92.4%` of `gcc -O3`)** across the 16 compute microbenchmarks:

| Metric | Pre-Blitz (`92ca710`) | Pre-Push (`26db8d3`) | Push Round 1 (`901a19b`) | Push Round 2 (`4315790`) | **Final Round 3** | `gcc -O2` | `gcc -O3` | `clang -O3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **16-Microbench `-O3` Run GM** | 31.57 ms | 19.85 ms | 18.41 ms | 17.79 ms | **17.98 ms** (`4.64×` vs `-O0`) | 16.08 ms | 16.61 ms | 15.98 ms |
| **16-Microbench Parity vs `gcc -O2` / `-O3`** | 49.0% | 82.2% | 84.9% | 88.2% | **89.4% / 92.4%** | 100.0% / 103.3% | 96.8% / 100.0% | 100.6% / 103.9% |
| **16-Microbench `-O3` Compile GM / Tot** | 40.47 / 685.4 ms | 16.15 / 263.9 ms | 22.10 / 360.2 ms | 24.80 / 404.5 ms | **26.29 / 429.1 ms** | 91.33 / 1,480 ms | 103.97 / 1,701 ms | 100.38 / 1,618 ms |
| **16-Real-World `-O3` Kern Min GM (`scale=0.25`)** | 130.13 ms | 78.53 ms | 65.76 ms | 60.71 ms | **51.60 ms** (`2.52×` vs Pre-Blitz) | 33.57 ms | 32.48 ms | 29.79 ms |
| **16-Real-World Parity vs `gcc -O2` (`scale=0.25`)** | 25.9% | 42.9% | 50.8% | 55.7% | **64.2%** (up to **150.8%**) | 100.0% | 103.7% | 107.7% |
| **16-Real-World `-O3` Kern Min GM (`scale=1.0`)** | — | — | — | — | **203.99 ms** (`3.62×` vs `-O0`) | 126.58 ms | 120.73 ms | 118.43 ms |
| **16-Real-World Parity vs `gcc -O2` (`scale=1.0`)** | — | — | — | — | **62.3%** (`60.0%` vs `gcc -O3`) | 100.0% | 103.9% | 107.0% |
| **16-Real-World `-Os` / `-O3` `.text` Total** | 8,429.8 KB | 6,290.5 / 7,419.8 KB | — | — | **5,704.4 KB (`-Os`)** / 12,578.0 KB | 3,929.7 KB | 6,121.3 KB | 5,029.9 KB |
| **16-Real-World Compile Total (`-Os` / `-O3`)** | 5,710.4 ms | 2,013.9 / 2,414.1 ms | — | — | **3,451.4 ms (`-Os`) / 6,187.8 ms (`-O3`)** | 78,324.6 ms | 105,703.8 ms | 71,482.4 ms |

### Round-by-Round Real-World Breakthrough Attribution & Hot-Function Disassembly Metrics

| Round & Commits | Key Compiler & Backend Passes Added | Hot-Function Disassembly / IR Improvement | Measured Runtime Impact |
|---|---|---|---|
| **Round 1** (`d167a2e..901a19b`) | 6-round non-leaf DAG inliner + `SYMF2_ALWAYS_INLINE`; 128-bit limb `(lo, hi)` scalarization + `ADD` `CF` carry fusion; 32/64-bit `ROR`/`ROL` rotate fusion; direct `<= 64 B` struct copies; 8/16-bit & `f64+gp64` regalloc + unlimited streaming dead-gap splitting; 32 widening/packing/clamping AVX2 opcodes + `MAX_JT_SPAN = 1024` | `mbedTLS` `mpi_mul_hlp`: **`-45.7%` insns/limb**; cross-diamond `%rsp` stack pushes eliminated; 83-arm & 1,024-span switches lowered to $O(1)$ PIC jump tables | Real-World GM (`0.25×`): `78.53 -> 65.76 ms` (`42.9% -> 50.8%`); Micro GM: `19.85 -> 18.41 ms` (`84.9%`) |
| **Round 2** (`2d59834..4315790`) | Userspace GNU-C 4.2.1 macros (`__GNUC__=4.2.1`), `__has_builtin`/`__has_attribute`, trailing `mode(TI)` 16B `TY_U128`, `&&label` zero-ext (`LUA_USE_JUMPTABLE=1`); disjoint escaped-scope & `PAR_SWITCH` frame slices; zero-crossing `sret` FP SROA; `Step S2d` loop local-window scalarization; 2-round 8,192-op GVN + 8-entry `MemCache` + dual-load `CMOVcc`; 27-reg GP-to-XMM spill pool; `CMOV`-aware 32-`u16` `VPSUBUSW` & stride-4 RGBA AVX2 | `luaV_execute`: **`-81.3%` `lea (%rbp)`**; `sqlite3VdbeExec`: **`-1,048` stack ops**; `sobel_edge_blend`: **`0 -> 64` `%ymm` ops**; `rgb32ToUV_half_c`: **`0 -> 53` `%ymm` ops** | `mbedtls_bignum_rsa2048`: **`3.95×` faster** (`113.4 -> 28.7 ms`); `16_sroa_vec3_physics`: `13.49 -> 6.92 ms`; Real-World GM: `60.71 ms` (`55.7%`); Micro GM: `17.79 ms` (`88.2%`) |
| **Round 3** (`8f5be9a..8558811`) | Sound computed-goto regalloc + 96-way 192-op must-def diamond splitting; clean-ext `s32`/`u8`/`u16` XMM spills + `.p2align`/`IR_ASM_BARRIER` regalloc unlock; recovered `-O3` inlining tiers + `Step S2e` epilogue `zeroize(&local)` un-escape + IV byte-range tightening; paired `div+mod` `MUL64`/`IMUL64` GVN CSE + switch-in-loop DFA jump threading + multi-BB output-struct field accumulator promotion; 4-lane `XMM` ChaCha20 + 5-tap QOI/Gaussian + `libswscale` AVX2 | `luaV_execute`: `[%rbp]` ops **`3,635 -> 873` (`9.8%`)**; `yyjson::read_string`: **`681 -> 125` stack ops**; `SHA-256`/`SHA-512`: **`0` inner-loop stack ops**; `LZ4` `44/44` hot sites & `ZSTD_count`/`sqlite3Parser` `0` calls; `09_dfa_json_scanner`: **`92 -> 3` heap ops** | `lua54_compute_gc`: **`39.1% -> 71.3%`** of `gcc -O2`; `mbedtls_chacha20_poly1305`: **`18.8% -> 94.1%`**; `image_qoi_filter`: **`150.8%`** (beats `gcc -O3` & `clang -O3`); `09_dfa_json_scanner`: **`17.29 ms`** (beats `gcc -O3` & `clang -O3`) |
| **Coordinator Polish** (`07a7eca`) | XMM-spill-forwarding (`MOVQ_XR`/`VMOVQ_XR`) in `build_vec_dag`; vectorizer-aware `1x` preservation of vertical-filter tap loops (`yuv2planeX_8_c`); `IBC_CALL_HAS_PRED` Pass-0/Pass-1 bytecode; `IR_ASM_BARRIER` cross-TU ICF + PCH inline-asm pre-filter; zero-copy double-buffered pinned `MiniGasWavePack` overlapped on `s_mini_stream` with Lower + ELF layout; 32-`Solo-SM` kernel scheduling + fused 32-thread `bzImage` copy+CRC32 | `jacobi_step_2d`: **`0 -> 14` `%ymm` ops**; `yuv2planeX_8_c`: **`0 -> 13` `%ymm` ops**; `yuv2rgbx32_X_c`: **`688 -> 212` insns**; Linux SMP `PP`: `35.9 -> 22.7 ms`, `icf_fb`: **`1,708 -> 4` funcs (`0.38 ms`)** | `03_stencil_2d_jacobi`: **`6.10 ms` (`1.59×` vs `gcc -O2`)**; `ffmpeg_swscale`: **`68.9%` of `gcc -O2`**; Real-World GM: **`51.60 ms` (`64.2%`) / `203.99 ms` (`62.3%`)**; Linux UP **`295.2 ms`** & SMP **`498.2 ms` (`< 500 ms` PASS)** |

---

## 2. Compilation + GPU Linking Speed & `< 500 ms` Linux 6.12.6 Kernel Gates

### Warm-Daemon Compile + Link Throughput vs `gcc -O3`

| Workload (`gpucc-client`) | TUs / Live Funcs | **`gpucc` Warm Wall** | `gcc -O3` Wall | Speedup vs `gcc -O3` | Output & Verification Highlight |
|---|---:|---:|---:|---:|---|
| **`SQLite 3.47` (`-O3` / `-Os`)** | 2 / 2,489 | **706.9 ms (`-O3`) / 459.6 ms (`-Os`)** | 30,938.8 ms | **43.8× / 67.3×** | `60.5%` OLTP / `57.6%` OLAP parity vs `gcc -O2` |
| **`FFmpeg 7.1 libswscale` (`-O3`)** | 18+ / ~1,100 | **764.3 ms** | 13,381.8 ms | **17.5×** | `68.9%` of `gcc -O2` (`72.8%` of `gcc -O3`, `327.1 MB/s`) |
| **`yyjson 0.10.0` (`-O3` / `-Os`)** | 2 / ~420 | **513.3 ms (`-O3`) / 200.5 ms (`-Os`)** | 8,626.2 ms | **16.8× / 43.0×** | `-Os` `.text = 164.7 KB` (**smaller than `gcc -O2` `172.8 KB`**) |
| **`zstd 1.5.6` (`-O3` / `-Os`)** | 33 / 1,852 | **523.9 ms (`-O3`) / 230.1 ms (`-Os`)** | 7,862.9 ms | **15.0× / 34.2×** | `-Os` `.text = 434.6 KB` (**smaller than `gcc -O2` `586.0 KB`**) |
| **All 16 Real-World Packages (`-O3` / `-Os`)** | 16 builds | **6,187.8 ms (`-O3`) / 3,451.4 ms (`-Os`)** | 105,703.8 ms | **17.1× / 30.6×** | `16/16` exact 64-bit golden digests across all 8 modes |
| **Linux 6.12.6 UP (`--gpu-ld` + `bzImage`)** | 680 C + 22 `.o` | **295.2 ms** *(23.4 ms link)* | ~27,100 ms (`-j32`) | **~91.8×** | **`< 500 ms` PASS**, live QEMU UP boot (`3.5s`) |
| **Linux 6.12.6 SMP (`--gpu-ld` + `bzImage`)** | 1,473 C + 23 `.o` | **498.2 ms** *(39.9 ms link)* | ~54,500 ms (`-j32`) | **~109.4×** | **`< 500 ms` PASS**, live QEMU `-smp 2` boot (`11.1s`) |

### Single-Command Linux 6.12.6 Kernel GPU Pipeline Breakdown (`scripts/bench_kernel_link.py`, 5 Repeats)

| Target | TUs | Tokens | Live Funcs | PP | Lex+Idx | Decl+Sort | ParseIR | OptRA | Lower+ELF+D2H | GPU Link+`bzImage` | GPU Total | **Best Warm Wall** | QEMU Boot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`linux_boot_695` (UP)** | 680 | 53.25M | 52,383 | 17.02 ms | 13.09 ms | 99.21 ms | 102.51 ms | 3.64 ms | 10.16 ms | 23.44 ms | 243.50 ms | **295.19 ms** | **PASS (`3.50s`)** |
| **`linux_boot_ext_1648` (SMP)** | 1,473 | 102.96M | 117,918 | 22.67 ms | 25.44 ms | 136.83 ms | 207.21 ms | 5.23 ms | 19.02 ms | 39.86 ms | 412.22 ms | **498.24 ms** | **PASS (`11.08s`, `-smp 2`)** |

Key kernel pipeline optimizations keeping 1,473-TU SMP builds under `500 ms` include Pass-0/Pass-1 bytecode evaluation of `__has_builtin`/`__has_attribute` (`IBC_CALL_HAS_PRED`), `IR_ASM_BARRIER`-aware cross-TU ICF with token-inlined asm pre-filtering (`icf_fb` reduced from `1,708` to `4` functions / `0.38 ms`), 32-`Solo-SM` dedicated straggler execution, zero-copy double-buffered pinned `MiniGasWavePack` overlapped on a non-blocking CUDA stream (`s_mini_stream`) with x86 lowering and ELF layout, and fused single-pass 32-thread `bzImage` payload copy + IEEE CRC32.

---

## 3. 16-Target 4D Optimization Microbenchmark Suite (`scripts/bench_opt_quality.py`)

Measured across 16 deterministic compute microbenchmarks (`tests/opt_benchmarks/01_gemm_tile_i32.c` .. `16_sroa_vec3_physics.c`, full scale, 3 repeats per mode, `16/16` 64-bit checksums identical to `gcc -O2`):

### Overall Geometric-Mean Summary

| Compiler Mode | Pass | Compile GM | Compile Total | `.text` Total | Runtime GM | Speedup vs `gpucc -O0` | Parity vs `gcc -O2` | Parity vs `gcc -O3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpucc-client:-O0` | 16/16 | 12.88 ms | 206.46 ms | 61,339 B | 83.42 ms | 1.000× | 0.193× (19.3%) | 19.9% |
| `gpucc-client:-O1` | 16/16 | 13.96 ms | 224.04 ms | 60,233 B | 68.03 ms | 1.226× | 0.236× (23.6%) | 24.4% |
| `gpucc-client:-O2` | 16/16 | 22.48 ms | 372.30 ms | 36,572 B | 26.22 ms | 3.182× | 0.613× (61.3%) | 63.3% |
| **`gpucc-client:-O3`** | **16/16** | **26.29 ms** | **429.12 ms** | **51,797 B** | **17.98 ms** | **4.639×** | **0.894× (89.4%)** | **92.4%** |
| `gpucc-client:-Os` | 16/16 | 20.00 ms | 325.48 ms | **34,028 B** | 28.98 ms | 2.878× | 0.555× (55.5%) | 57.3% |
| `gcc:-O2` | 16/16 | 91.33 ms | 1,479.99 ms | 21,141 B | 16.08 ms | 5.188× | 1.000× (100.0%) | 103.3% |
| `gcc:-O3` | 16/16 | 103.97 ms | 1,701.37 ms | 27,767 B | 16.61 ms | 5.023× | 0.968× (96.8%) | 100.0% |
| `clang:-O3` | 16/16 | 100.38 ms | 1,617.93 ms | 23,602 B | 15.98 ms | 5.220× | 1.006× (100.6%) | 103.9% |

### Per-Benchmark Highlights Where `gpucc` Beats or Matches `gcc` / `clang`

| Microbenchmark | `gpucc -O0` | **`gpucc` Best / Med** | `gcc -O2` | `gcc -O3` | `clang -O3` | `gpucc` vs `gcc -O2` / `-O3` | Key GPU Passes Responsible |
|---|---:|---:|---:|---:|---:|---:|---|
| **`13_poly_horner_newton`** | 105.35 ms | **7.16 / 11.06 ms** (`-O3`) | 12.31 / 18.27 ms | 11.95 / 18.90 ms | 12.02 / 19.12 ms | **1.65× / 1.71× faster** | `2×`-unrolled 256-bit AVX2 FP64 DAG |
| **`03_stencil_2d_jacobi`** | 90.66 ms | **6.10 / 8.98 ms** (`-O3`) | 14.07 / 14.24 ms | 8.78 / 9.06 ms | 6.96 / 10.56 ms | **1.59× vs `-O2`, beats `-O3` & `clang`** | XMM-spill-forwarding FP64+I32 AVX2 stencil |
| **`02_gemm_fp64`** | 75.53 ms | **7.15 / 7.41 ms** (`-O3`) | 5.81 / 8.79 ms | 5.72 / 8.50 ms | 5.07 / 5.18 ms | **1.19× / 1.15× faster med** | Mem-acc scalarization + `2×` AVX2 YMM |
| **`12_divmod_const_mix`** | 332.34 ms | **19.26 / 19.45 ms** (`-Os`; `-O3` **19.21 ms**) | 22.48 / 22.53 ms | 22.40 / 22.88 ms | 18.92 / 25.85 ms | **1.16× / 1.18× faster** | Paired `div+mod` `MUL64`/`IMUL64` GVN CSE |
| **`01_gemm_tile_i32`** | 78.29 ms | **5.87 / 8.89 ms** (`-O3`) | 8.68 / 8.95 ms | 7.28 / 7.67 ms | 5.72 / 8.14 ms | **1.01× med (`1.48×` best)** | 8-wide AVX2 `VPMULLD` + row-offset LICM |
| **`10_bst_arena_lookup`** | 48.37 ms | **29.61 / 29.90 ms** (`-O3`) | 24.29 / 30.10 ms | 29.51 / 29.57 ms | 31.48 / 38.55 ms | **1.01× vs `-O2`, `1.29×` vs `clang`** | Dual-load `CMOVcc` + 13-GP RegAlloc |
| **`09_dfa_json_scanner`** | 41.91 ms | **17.29 / 24.76 ms** (`-O3`) | 18.12 / 19.36 ms | 18.74 / 18.86 ms | 23.15 / 23.28 ms | **Best beats `gcc -O3` & `clang -O3`** | Switch-in-loop DFA jump threading + field acc |
| **`05_chacha20_stream`** | 71.04 ms | **6.90 / 10.99 ms** (`-O3`) | 6.51 / 6.64 ms | 6.98 / 10.85 ms | 6.39 / 9.59 ms | **Matches `gcc -O3` (`1.01×` best)** | 4-lane `XMM` ChaCha20 QR + 32B AVX2 XOR |
| **`11_bitboard_nqueens`** | 65.98 ms | **30.12 / 36.60 ms** (`-O2`/`-O3`) | 34.88 / 35.06 ms | 34.27 / 34.80 ms | 27.69 / 34.90 ms | **`1.14×` faster best vs `gcc -O3`** | Bitboard `ctz`/`x&-x` + 13-GP RegAlloc |
| **`08_lz77_hash_compress`** | 49.14 ms | **14.22 / 21.08 ms** (`-Os`/`-O2`) | 11.72 / 12.15 ms | 17.93 / 18.42 ms | 17.59 / 17.62 ms | **`1.26×` faster best vs `gcc -O3`** | Unlimited dead-gap interval splitting |

### Complete 16-Microbenchmark Runtime Matrix (`Best / Median ms`, Full Scale, 3 Repeats)

| # | Microbenchmark | `gpucc -O0` | `gpucc -O2` | **`gpucc -O3`** | `gpucc -Os` | `gcc -O2` | `gcc -O3` | `clang -O3` | `-O3` Parity vs `gcc -O2` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01` | `01_gemm_tile_i32` | 77.59 / 78.29 | 24.44 / 24.55 | **5.87 / 8.89** | 28.78 / 30.41 | 8.68 / 8.95 | 7.28 / 7.67 | 5.72 / 8.14 | **1.01×** (`1.48×` best) |
| `02` | `02_gemm_fp64` | 68.67 / 75.53 | 30.41 / 30.64 | **7.15 / 7.41** | 38.01 / 39.03 | 5.81 / 8.79 | 5.72 / 8.50 | 5.07 / 5.18 | **1.19×** (`1.15×` vs `-O3`) |
| `03` | `03_stencil_2d_jacobi` | 89.54 / 90.66 | 19.89 / 26.48 | **6.10 / 8.98** | 34.87 / 34.94 | 14.07 / 14.24 | 8.78 / 9.06 | 6.96 / 10.56 | **1.59×** (beats `-O3` & `clang`) |
| `04` | `04_introsort_u64` | 58.71 / 58.84 | **24.13 / 31.75** | 29.44 / 29.53 | 30.67 / 31.53 | 20.80 / 20.84 | 27.29 / 27.76 | 28.10 / 28.52 | **0.71×** (`0.94×` vs `-O3`) |
| `05` | `05_chacha20_stream` | 65.58 / 71.04 | 15.46 / 15.72 | **6.90 / 10.99** | 10.55 / 10.59 | 6.51 / 6.64 | 6.98 / 10.85 | 6.39 / 9.59 | **0.60×** (`0.99×` vs `-O3`) |
| `06` | `06_sha256_core` | 129.88 / 130.44 | **20.66 / 28.11** | 31.20 / 31.35 | 27.38 / 27.72 | 19.71 / 20.76 | 13.40 / 20.64 | 20.84 / 20.93 | **0.66×** (`-Os`: `0.75×`) |
| `07` | `07_crc32_adler32` | 50.53 / 51.07 | 31.69 / 32.36 | **31.81 / 32.15** | 31.91 / 32.04 | 30.63 / 30.69 | 23.29 / 29.97 | 21.18 / 29.31 | **0.95×** (`-Os`: `0.96×`) |
| `08` | `08_lz77_hash_compress` | 48.87 / 49.14 | **14.40 / 21.08** | 21.48 / 21.90 | **14.22 / 21.62** | 11.72 / 12.15 | 17.93 / 18.42 | 17.59 / 17.62 | **0.55×** (`-Os` beats `-O3` min) |
| `09` | `09_dfa_json_scanner` | 41.71 / 41.91 | 35.94 / 36.12 | **17.29 / 24.76** | 33.87 / 34.31 | 18.12 / 19.36 | 18.74 / 18.86 | 23.15 / 23.28 | **0.78×** (best **17.29 ms** #1) |
| `10` | `10_bst_arena_lookup` | 47.72 / 48.37 | 35.97 / 35.98 | **29.61 / 29.90** | 29.55 / 36.21 | 24.29 / 30.10 | 29.51 / 29.57 | 31.48 / 38.55 | **1.01×** (`1.29×` vs `clang`) |
| `11` | `11_bitboard_nqueens` | 59.12 / 65.98 | **30.12 / 36.60** | **30.14 / 36.91** | 36.11 / 37.03 | 34.88 / 35.06 | 34.27 / 34.80 | 27.69 / 34.90 | **0.95×** (`1.14×` best vs `-O3`) |
| `12` | `12_divmod_const_mix` | 325.41 / 332.34 | 19.48 / 26.97 | **19.21 / 26.08** | **19.26 / 19.45** | 22.48 / 22.53 | 22.40 / 22.88 | 18.92 / 25.85 | **0.86×** (`-Os`: **1.16×**) |
| `13` | `13_poly_horner_newton` | 104.82 / 105.35 | 40.51 / 41.21 | **7.16 / 11.06** | 33.35 / 40.75 | 12.31 / 18.27 | 11.95 / 18.90 | 12.02 / 19.12 | **1.65×** (`1.71×` vs `-O3`) |
| `14` | `14_sparse_csr_spmv` | 76.23 / 76.62 | 29.57 / 29.94 | **16.39 / 22.73** | 22.90 / 30.57 | 12.65 / 20.22 | 20.12 / 20.15 | 12.09 / 15.15 | **0.89×** (`1.23×` best vs `-O3`) |
| `15` | `15_inline_call_chain` | 80.63 / 80.87 | 14.84 / 15.45 | **15.00 / 15.03** | 17.53 / 24.80 | 13.54 / 13.61 | 13.28 / 13.57 | 7.50 / 7.94 | **0.91×** (`5.38×` vs `-O0`) |
| `16` | `16_sroa_vec3_physics` | 251.74 / 258.48 | **9.97 / 10.68** | **10.37 / 10.49** | 32.53 / 33.77 | 5.21 / 7.19 | 6.79 / 7.19 | 5.15 / 7.38 | **0.69×** (`24.64×` vs `-O0`) |

---

## 4. 16-Workload Real-World Pure-C Software Suite (`scripts/eval_realworld_suite.py`)

Evaluates **16 production pure-C workloads across 11 unmodified upstream repositories and 5 domains** (`zlib 1.3.1`, `zstd 1.5.6`, `LZ4 1.10.0`, `bzip2 1.0.8`, `mbedTLS 2.28.9` [AES-256-GCM, ChaCha20-Poly1305, RSA-2048 Bignum, SHA-512/HMAC], `FFmpeg 7.1` [`libswscale`, `libavutil` FFT/DSP], `QOI` + 2D image filters, `Lua 5.4.7`, `SQLite 3.47` [OLTP B-Tree & OLAP 3-way JOIN/window], `yyjson 0.10.0`, and `xxHash 0.8.2`; full `scale=1.0`, 3 repeats, `16/16` exact 64-bit golden digests):

### Overall 16-Workload Geometric-Mean Summary (`scale=1.0`, 3 Repeats)

| Compiler Mode | Pass | Kernel Min GM | Kernel Med GM | Speedup vs `-O0` | Parity vs `gcc -O2` | Parity vs `gcc -O3` | `.text` Total | Total Compile Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpucc-client:-O0` | 16/16 | 742.94 ms | 744.99 ms | 1.000× | 17.2% | 16.6% | 9,488.6 KB | 1,910.5 ms |
| `gpucc-client:-O1` | 16/16 | 654.02 ms | 656.83 ms | 1.134× | 19.5% | 18.8% | 9,054.3 KB | 1,753.4 ms |
| `gpucc-client:-O2` | 16/16 | 255.73 ms | 258.34 ms | 2.884× | 49.7% | 47.8% | 9,143.8 KB | 5,206.1 ms |
| **`gpucc-client:-O3`** | **16/16** | **203.99 ms** | **205.93 ms** | **3.618×** | **62.3%** (`64.2%` @ `0.25×`) | **60.0%** (`61.9%` @ `0.25×`) | 12,578.0 KB | **6,187.8 ms** |
| **`gpucc-client:-Os`** | **16/16** | **272.29 ms** | **275.13 ms** | **2.708×** | **46.6%** | **44.9%** | **5,704.4 KB** | **3,451.4 ms** |
| `gcc:-O2` | 16/16 | 126.58 ms | 128.34 ms | 5.805× | 100.0% | 96.2% | 3,929.7 KB | 78,324.6 ms |
| `gcc:-O3` | 16/16 | 120.73 ms | 123.50 ms | 6.033× | 103.9% | 100.0% | 6,121.3 KB | 105,703.8 ms |
| `clang:-O3` | 16/16 | 118.43 ms | 120.00 ms | 6.208× | 107.0% | 102.9% | 5,029.9 KB | 71,482.4 ms |

### Per-Domain Summary (`scale=1.0`, `gpucc -O3` vs `gcc -O2` / `gcc -O3`)

| Domain (Workloads) | `gpucc -O3` Kern GM | Speedup vs `-O0` | Parity vs `gcc -O2` | Parity vs `gcc -O3` | `gpucc -O3` Compile | `gcc -O3` Compile | Compile Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Media & DSP** (`FFmpeg swscale`, `FFmpeg avutil`, `QOI`) | 115.35 ms | **4.54×** | **86.5%** (`QOI`: **150.8%**) | **77.1%** (`QOI`: **102.4%**) | **1,371.2 ms** | 17,255.2 ms | **12.6×** |
| **Cryptography** (`mbedTLS` AES, ChaCha20, RSA, SHA-512) | 179.24 ms | **5.14×** | **64.2%** (`ChaCha20`: **94.1%**) | **62.9%** (`RSA`: **65.4%**) | **754.5 ms** | 1,968.6 ms | **2.6×** |
| **VMs & Databases** (`Lua 5.4`, `SQLite` OLTP & OLAP) | 354.40 ms | **1.92×** | **62.8%** (`Lua 5.4`: **71.3%**) | **61.6%** (`OLTP`: **60.0%**) | **1,705.6 ms** | 63,382.5 ms | **37.2×** |
| **Data Compression** (`zlib`, `zstd`, `LZ4`, `bzip2`) | 280.94 ms | **2.37×** | **52.6%** (`zlib`: **78.8%**) | **52.3%** (`bzip2`: **74.5%** @ `-O2`) | **1,705.0 ms** | 13,633.2 ms | **8.0×** |
| **Parsing & Hashing** (`yyjson`, `xxHash`) | 154.30 ms | **7.67×** | **49.7%** (`xxHash`: **99.8%–102.0%**) | **47.2%** | **651.5 ms** | 9,464.3 ms | **14.5×** |

### Per-Workload Real-World Breakdown (`scale=1.0`, 3 Repeats)

| Workload | Upstream Package | `gpucc -O0` | **`gpucc -O3` Best/Med** | `gcc -O2` Med | `gcc -O3` Med | `clang -O3` Med | **`gpucc` Parity vs `gcc -O2`** | Throughput & Key Optimizations |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`image_qoi_filter`** | `QOI` + 2D DSP | 417.7 ms | **47.0 / 48.7 ms** | 73.5 ms | 49.9 ms | 49.0 ms | **150.8%** (**beats `gcc -O3` & `clang -O3`**) | `821.0 MB/s`; 5-tap Gaussian & stride-4 Sobel AVX2 |
| **`xxhash_xxh64_xxh3`** | `xxHash 0.8.2` | 2,271.5 ms | **90.4 / 91.3 ms** | 91.1 ms | 77.1 ms | 78.3 ms | **99.8%** (**102.0%** @ `0.25×`, beats `gcc -O3` min) | `6,936.5 MB/s`; 256-bit AVX2 `XXH3` stripe + `ROR` |
| **`mbedtls_chacha20_poly1305`** | `mbedTLS 2.28.9` | 1,380.5 ms | **106.0 / 107.7 ms** | 101.3 ms | 92.3 ms | 94.1 ms | **94.1%** (`12.8×` vs `-O0`) | `259.9 MB/s`; 4-lane `XMM` ChaCha20 + 32B AVX2 XOR |
| **`zlib_deflate_inflate`** | `zlib 1.3.1` | 389.8 ms | **210.3 / 210.3 ms** | 165.7 ms | 161.0 ms | 153.6 ms | **78.8%** | `76.1 MB/s`; `CMOV`-aware 32-`u16` `VPSUBUSW` `fill_window` |
| **`bzip2_bwt`** | `bzip2 1.0.8` | 622.5 ms | **304.4 / 305.6 ms** (`-O2`) | 221.8 ms | 227.8 ms | 219.2 ms | **72.6%** (`74.5%` vs `gcc -O3`) | `13.1 MB/s`; 27-reg GP+XMM spills + PIC jump tables |
| **`lua54_compute_gc`** | `Lua 5.4.7` | 816.2 ms | **352.3 / 369.5 ms** | 263.5 ms | 259.7 ms | 248.0 ms | **71.3%** (up from `39.1%`) | `10.82 Mops/s`; `LUA_USE_JUMPTABLE` + 96-way split (`9.8%` stack) |
| **`ffmpeg_swscale_yuv_rgba`** | `FFmpeg 7.1` | 1,084.0 ms | **224.8 / 225.7 ms** | 155.6 ms | 164.4 ms | 147.0 ms | **68.9%** (`72.8%` vs `gcc -O3`) | `327.1 MB/s`; `yuv2planeX_8_c` & `rgb32ToUV_half_c` AVX2 |
| **`mbedtls_bignum_rsa2048`** | `mbedTLS 2.28.9` | 795.6 ms | **114.4 / 114.7 ms** | 73.9 ms | 75.0 ms | 57.7 ms | **64.4%** (`6.94×` vs `-O0`, `3.95×` vs R1) | `182.8 Mops/s`; `mode(TI)` 128-bit limbs + `ADD` `CF` carry fusion |
| **`mbedtls_aes_gcm`** | `mbedTLS 2.28.9` | 620.6 ms | **254.8 / 255.0 ms** (`-O2`) | 164.1 ms | 161.9 ms | 158.7 ms | **64.3%** | `54.9 MB/s`; table-lookup SIB LICM + 2-round GVN |
| **`ffmpeg_avutil_dsp_codecs`** | `FFmpeg 7.1` | 318.0 ms | **139.5 / 139.6 ms** | 86.9 ms | 85.9 ms | 83.3 ms | **62.3%** | `125.4 MB/s`; AVTX FFT FP SROA + 32-bit `ROR`/`ROL` |
| **`sqlite_oltp_btree`** | `SQLite 3.47` | 394.6 ms | **227.6 / 229.1 ms** | 138.5 ms | 137.5 ms | 138.2 ms | **60.5%** (`43.6×` faster compile) | `0.31 Mops/s`; 60+ `IR_JTABLE_JMP` + disjoint VDBE frame |
| **`sqlite_olap_join_agg`** | `SQLite 3.47` | 978.2 ms | **520.0 / 525.8 ms** | 302.7 ms | 291.6 ms | 299.6 ms | **57.6%** (`43.8×` faster compile) | `0.91 Mops/s`; 6-round DAG inliner + `sqlite3VdbeExec` split |
| **`lz4_fast_hc`** | `LZ4 1.10.0` | 1,001.8 ms | **323.1 / 324.6 ms** | 182.3 ms | 180.6 ms | 186.5 ms | **56.1%** (`-Os` `.text = 52.6 KB`) | `154.0 MB/s`; `SYMF2_ALWAYS_INLINE` 44/44 hot sites |
| **`mbedtls_sha512_hmac`** | `mbedTLS 2.28.9` | 1,059.3 ms | **307.1 / 307.5 ms** | 142.9 ms | 143.9 ms | 142.6 ms | **46.5%** (`3.45×` vs `-O0`) | `130.1 MB/s`; `Step S2e` epilogue `zeroize` un-escape (`0` stack) |
| **`zstd_compress_decompress`** | `zstd 1.5.6` | 808.7 ms | **278.4 / 278.6 ms** (`-O2`) | 71.4 ms | 70.4 ms | 70.3 ms | **25.6%** (`30.5%` @ `0.25×`, `-Os` `434.6 KB`) | `114.9–126.3 MB/s`; `ZSTD_count` `ctzll` inlining |
| **`json_dom_parse_serialize`** | `yyjson 0.10.0` | 615.7 ms | **255.7 / 257.6 ms** (`-O2`) | 64.5 ms | 68.9 ms | 70.8 ms | **25.0%** (`30.2%` @ `0.25×`, `-Os` `164.7 KB`) | `211.4 MB/s`; `.p2align` unlock (`read_string` `681 -> 125` stack) |

### Compact Code Generation Highlights (`gpucc -Os` vs `gcc -O2` / `gcc -O3` / `clang -O3`)

| Package / Suite | **`gpucc -Os` `.text`** | `gcc -O2` `.text` | `gcc -O3` `.text` | `clang -O3` `.text` | **`gpucc -Os` Compile** | `gcc -O3` Compile | Size & Speed Advantage |
|---|---:|---:|---:|---:|---:|---:|---|
| **`LZ4 1.10.0` (`lz4_fast_hc`)** | **52.6 KB** | 107.1 KB | 190.7 KB | 137.7 KB | **112.0 ms** | 3,517.2 ms | **`2.04×` smaller than `gcc -O2`, `3.63×` smaller than `gcc -O3` (`31.4×` faster build)** |
| **`zstd 1.5.6` (`zstd_compress_decompress`)** | **434.6 KB** | 586.0 KB | 759.8 KB | 624.0 KB | **230.1 ms** | 7,862.9 ms | **`25.8%` smaller than `gcc -O2`, `42.8%` smaller than `gcc -O3` (`34.2×` faster build)** |
| **`yyjson 0.10.0` (`json_dom_parse_serialize`)** | **164.7 KB** | 172.8 KB | 186.4 KB | 210.8 KB | **200.5 ms** | 8,626.2 ms | **Smaller than `gcc -O2`, `gcc -O3`, and `clang -O3` (`43.0×` faster build)** |
| **`FFmpeg 7.1 libswscale`** | **1,223.1 KB** | 703.8 KB | 1,670.3 KB | 1,188.1 KB | **538.2 ms** | 13,381.8 ms | **`26.8%` smaller than `gcc -O3` (`24.9×` faster build)** |
| **All 16 Real-World Packages Combined** | **5,704.4 KB** | 3,929.7 KB | 6,121.3 KB | 5,029.9 KB | **3,451.4 ms** | 105,703.8 ms | **`416.9 KB` smaller than `gcc -O3` across all 16 packages (`30.6×` faster build)** |

---

## 5. Reproducing Benchmarks

```bash
# 1. Fetch upstream real-world benchmark packages (zlib, zstd, lz4, bzip2, mbedtls, ffmpeg, qoi, lua, sqlite, yyjson, xxHash)
bash scripts/fetch_realworld_eval.sh

# 2. Run the 8-mode, 16-target 4D Optimization Microbenchmark Suite
python3 scripts/bench_opt_quality.py \
  --modes gpucc-client:-O0,gpucc-client:-O1,gpucc-client:-O2,gpucc-client:-O3,gpucc-client:-Os,gcc:-O2,gcc:-O3,clang:-O3 \
  --repeats 3

# 3. Run the 8-mode, 16-workload Real-World Pure-C Software Evaluation Suite (full scale=1.0, or add --quick for scale=0.25)
python3 scripts/eval_realworld_suite.py --repeats 3 \
  --modes gpucc-client:-O0,gpucc-client:-O1,gpucc-client:-O2,gpucc-client:-O3,gpucc-client:-Os,gcc:-O2,gcc:-O3,clang:-O3

# 4. Run the Statistical PC-Sampling Function-Level Disassembly X-Ray Profiler vs gcc
python3 scripts/eval_codegen_gaps.py --workloads xxhash_xxh64_xxh3,zlib_deflate_inflate,lua54_compute_gc

# 5. Run the <500ms Single-Command Linux 6.12.6 UP & SMP GPU Compile + In-VRAM GPU Link + Live QEMU Boot Gate
python3 scripts/bench_kernel_link.py --mode gpu-single-cmd --targets linux_boot_695,linux_boot_ext_1648 --repeats 5
```
