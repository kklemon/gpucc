# Benchmarks

All measurements below were collected on an uncontended reference system with **100% 64-bit golden digest / live QEMU boot verification**:
- **GPU**: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 24 GiB GDDR6X, Driver 595.112.13, CUDA 13.2)
- **CPU**: AMD EPYC 7H12 (`x86_64`, native `SSE4.2`, `AVX2`, `FMA3`, `BMI1`/`BMI2`, `POPCNT`), Ubuntu 24.04
- **Reference Compilers**: `gcc 13.3.0`, `clang 18.1.3`

Warm-daemon timings use the zero-CUDA thin client (`build/gpucc-client`) over a local Unix domain socket (wall times include client process spawn, IPC, GPU compilation, and ELF64 executable linking). Architectural details of the `-O2`/`-O3` passes are documented in [docs/optimizations.md](optimizations.md).

---

## 1. Three-Round Optimization & `-O3` Compiler Speed Progression

Across Rounds 1–3, `gpucc -O3` simultaneously improved compiled binary speed and reduced `-O3` compilation+linking latency:

| Metric | Pre-Blitz Baseline (`92ca710`) | Round 1 (`f1c00d9`) | Round 2 (`8aba82e`) | Final Round 3 (`6774f2d`) | `gcc -O2` | `gcc -O3` | `clang -O3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **16-Microbench `-O3` Run GM** | 31.57 ms | 26.89 ms | ~21.5 ms | **19.85 ms** (`4.13×` vs `-O0`) | 16.31 ms | 15.67 ms | 14.80 ms |
| **16-Microbench Parity vs `gcc -O2`** | 49.0% | 61.3% | ~76.0% | **82.2%** (`0.822×`) | 100.0% | 104.1% | 110.2% |
| **16-Microbench `-O3` Compile GM / Tot** | 40.47 / 685.4 ms | 27.07 / 447.5 ms | 20.90 / 348.1 ms | **16.15 / 263.9 ms** | 90.78 / 1,472 ms | 103.32 / 1,699 ms | 99.12 / 1,595 ms |
| **16-Real-World `-O3` Kernel Min GM** | 130.13 ms | 90.93 ms | 79.70 ms | **78.53 ms** (`2.48×` vs `-O0`) | 33.53 ms | 32.37 ms | 29.79 ms |
| **16-Real-World Parity vs `gcc -O2`** | 25.9% | 36.4% | 42.7% | **42.9%** (up to **104.4%**) | 100.0% | 102.8% | 107.7% |
| **16-Real-World `-O3` `.text` Total** | 8,429.8 KB | 7,940 KB | 7,610 KB | **7,419.8 KB** (`-Os`: **6,290.5 KB**) | 3,929.7 KB | 6,121.3 KB | 5,029.9 KB |
| **16-Real-World `-O3` Compile Total** | 5,710.4 ms | 3,100.0 ms | 2,862.0 ms | **2,414.1 ms** (**44.2× faster than `gcc -O3`**) | 77,053.7 ms | 106,654.2 ms | 71,885.5 ms |

---

## 2. Compilation + GPU Linking Speed & Per-Stage Breakdown

### Warm-Daemon `-O3` Compile + Link Speedups

| Workload (`gpucc-client -O3`) | TUs / Live Funcs | Code Emitted | Baseline `-O3` (`92ca710`) | **Final `-O3` (`6774f2d`)** | vs Baseline `-O3` | `gcc -O3` | Speedup vs `gcc -O3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`05_chacha20_stream.c`** | 1 / 6 | 4.3 KB | 123.66 ms (`OptRA` 94.73 ms) | **16.93 ms** (`OptRA` **11.14 ms**, `ra` **0.57 ms**) | **7.30×** (`OptRA` **8.50×**) | 111.33 ms | **6.58×** |
| **`zstd 1.5.6`** (`lib/*.c` + harness) | 33 / 1,852 | 577.5 KB | 375.10 ms | **77.60 ms** (`GPU` **75.22 ms**, `OptRA` **47.74 ms**) | **4.83×** | 7,860.4 ms | **101.3×** |
| **`SQLite 3.47`** (`sqlite3.c` + OLAP) | 2 / 2,489 | 1,475.9 KB | 703.41 ms (`OptRA` 591.63 ms) | **137.14 ms** (`OptRA` **66.09 ms**, `ra` **6.88 ms**) | **5.13×** (`OptRA` **8.95×**, `ra` **70.9×**) | 31,420.6 ms | **229.1×** |
| **All 16 Real-World Packages (`-O3`)** | 16 builds | 7,419.8 KB | 5,710.4 ms | **2,414.1 ms** | **2.37×** | 106,654.2 ms | **44.2×** |

### Per-Stage GPU Pipeline Timings (`--profile`, Warm Daemon)

| Target & Tier | TUs | Tokens | Live Funcs | VFS+H2D | PP | Lex+Idx | Decl+Sort | ParseIR | OptRA | Lower+ELF | Link | GPU Total | **Wall Total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ChaCha20 (`-O3`)** | 1 | 8.0K | 6 | 0.03 ms | 0.64 ms | 0.24 ms | 1.86 ms | 2.13 ms | 11.14 ms | 0.17 ms | 0.43 ms | 16.17 ms | **16.93 ms** |
| **zstd 1.5.6 (`-O3`, Multi-PCH)** | 33 | 498.5K | 1,852 | 0.29 ms | 2.12 ms | 0.49 ms | 8.56 ms | 15.63 ms | 47.74 ms | 0.68 ms | 1.43 ms | 75.22 ms | **77.60 ms** |
| **SQLite 3.47 (`-O3`)** | 2 | 649.8K | 2,489 | 0.13 ms | 12.10 ms | 0.46 ms | 30.47 ms | 22.13 ms | 66.09 ms | 3.38 ms | 1.97 ms | 134.62 ms | **137.14 ms** |
| **Linux 6.12.6 UP (`--gpu-ld` + `bzImage`)** | 680 | 53.26M | 52,383 | 4.84 ms | 16.66 ms | 13.14 ms | 100.31 ms | 87.31 ms | 7.27 ms | 5.50 ms | 22.80 ms | 230.19 ms | **278.36 ms** |
| **Linux 6.12.6 SMP (`--gpu-ld` + `bzImage`)** | 1,473 | 102.96M | 117,918 | 6.26 ms | 22.09 ms | 25.37 ms | 133.33 ms | 201.03 ms | 16.75 ms | 11.04 ms | 35.80 ms | 409.61 ms | **488.14 ms** |

Both Linux 6.12.6 kernel targets include **single-command C compilation + in-VRAM GPU ELF64 linking + GPU `kallsyms` + GPU `sorttable` + `bzImage` packaging** under the **`< 500 ms`** budget and boot cleanly in QEMU (`UP` and `-smp 2`; see [docs/linux-kernel.md](linux-kernel.md)).

---

## 3. 16-Target 4D Optimization Microbenchmark Suite (`scripts/bench_opt_quality.py`)

Measured across 16 deterministic compute microbenchmarks (`tests/opt_benchmarks/01_gemm_tile_i32.c` .. `16_sroa_vec3_physics.c`, 3 repeats per mode, `16/16` 64-bit checksums identical to `gcc -O2`):

### Overall Geometric-Mean Summary

| Compiler Mode | Pass | Compile GM | Compile Total | `.text` Total | Runtime GM | Speedup vs `gpucc -O0` | Parity vs `gcc -O2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gpucc-client:-O0` | 16/16 | 9.76 ms | 157.02 ms | 61,083 B | 81.89 ms | 1.000× | 0.199× |
| `gpucc-client:-O1` | 16/16 | 9.85 ms | 159.59 ms | 58,633 B | 73.08 ms | 1.121× | 0.223× |
| `gpucc-client:-O2` | 16/16 | 14.47 ms | 236.34 ms | 39,475 B | 27.30 ms | 3.000× | 0.598× |
| **`gpucc-client:-O3`** | **16/16** | **16.15 ms** | **263.88 ms** | **50,664 B** | **19.85 ms** | **4.125×** | **0.822× (82.2%)** |
| `gpucc-client:-Os` | 16/16 | 13.01 ms | 212.70 ms | **37,475 B** | 29.93 ms | 2.736× | 0.545× |
| `gcc:-O2` | 16/16 | 90.78 ms | 1,472.18 ms | 21,141 B | 16.31 ms | 5.020× | 1.000× |
| `gcc:-O3` | 16/16 | 103.32 ms | 1,698.61 ms | 27,767 B | 15.67 ms | 5.227× | 1.041× |
| `clang:-O3` | 16/16 | 99.12 ms | 1,595.25 ms | 23,602 B | 14.80 ms | 5.533× | 1.102× |

### Per-Benchmark Highlights Where `gpucc` Beats or Matches `gcc` / `clang`

| Microbenchmark | `gpucc -O0` | **`gpucc` Best/Med** | `gcc -O2` | `gcc -O3` | `clang -O3` | `gpucc` vs `gcc -O2` | Key GPU Passes Responsible |
|---|---:|---:|---:|---:|---:|---:|---|
| **`13_poly_horner_newton`** | 105.98 ms | **11.40 / 11.44 ms** (`-O3`) | 11.88 / 18.85 ms | 18.74 / 19.20 ms | 12.03 / 19.07 ms | **1.65× faster** | `2×`-unrolled 256-bit AVX2 FP64 DAG |
| **`02_gemm_fp64`** | 75.55 ms | **5.14 / 5.28 ms** (`-O3`) | 8.40 / 8.54 ms | 5.34 / 5.61 ms | 7.46 / 8.16 ms | **1.62× faster** | Mem-acc scalarization + `2×` AVX2 YMM |
| **`07_crc32_adler32`** | 50.67 ms | **24.76 / 25.41 ms** (`-O2`) | 23.68 / 31.68 ms | 29.01 / 30.38 ms | 21.74 / 29.38 ms | **1.25× faster** | Magic-mul `% 65521` + 13-GP RegAlloc |
| **`15_inline_call_chain`** | 75.84 ms | **9.52 / 11.19 ms** (`-O3`) | 11.98 / 12.79 ms | 8.80 / 12.91 ms | 7.14 / 7.22 ms | **1.14× faster** | Multi-round GPU inlining + SROA + GVN |
| **`04_introsort_u64`** | 57.07 ms | **24.99 / 25.54 ms** (`-Os`) | 27.70 / 28.31 ms | 27.49 / 28.98 ms | 21.69 / 28.61 ms | **1.11× faster** | Branchless `CMOVcc` + tail-call opt |
| **`03_stencil_2d_jacobi`** | 88.58 ms | **8.40 / 13.36 ms** (`-O3`) | 8.84 / 13.83 ms | 8.73 / 8.75 ms | 6.90 / 10.91 ms | **1.04×–1.38× faster** | Spill-promoted FP64+I32 AVX2 stencil |
| **`11_bitboard_nqueens`** | 58.93 ms | **30.91 / 37.77 ms** (`-Os`/`-O3`) | 34.55 / 35.13 ms | 27.23 / 34.61 ms | 27.76 / 35.29 ms | **0.93×–1.14×** | Bitboard `ctz`/`x&-x` + 13-GP RegAlloc |
| **`12_divmod_const_mix`** | 334.42 ms | **19.25 / 26.02 ms** (`-O3`) | 15.38 / 16.05 ms | 22.34 / 22.51 ms | 19.10 / 25.87 ms | **Beats `gcc -O3` min** | Fused BB `div+mod` quotient reuse |

---

## 4. 16-Workload Real-World Pure-C Software Suite (`scripts/eval_realworld_suite.py`)

Evaluates **16 production pure-C workloads across 11 unmodified upstream repositories and 5 domains** (`zlib 1.3.1`, `zstd 1.5.6`, `LZ4 1.10.0`, `bzip2 1.0.8`, `mbedTLS 2.28.9` [AES-256-GCM, ChaCha20-Poly1305, RSA-2048 Bignum, SHA-512/HMAC], `FFmpeg 7.1` [`libswscale`, `libavutil` FFT/DSP], `QOI` + 2D image filters, `Lua 5.4.7`, `SQLite 3.47` [OLTP B-Tree & OLAP 3-way JOIN/window], `yyjson 0.10.0`, and `xxHash 0.8.2`; 3 repeats, `16/16` exact 64-bit golden digests):

### Overall 16-Workload Geometric-Mean Summary

| Compiler Mode | Pass | Kernel Min GM | Kernel Med GM | Speedup vs `-O0` | Parity vs `gcc -O2` | `.text` Total | Total Compile Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gpucc-client:-O0` | 16/16 | 199.05 ms | 199.62 ms | 1.000× | 17.3% | 9,700.9 KB | 1,900.4 ms |
| `gpucc-client:-O1` | 16/16 | 181.09 ms | 182.06 ms | 1.096× | 19.0% | 9,289.1 KB | 1,586.1 ms |
| `gpucc-client:-O2` | 16/16 | 85.48 ms | 86.27 ms | 2.314× | 40.1% | 6,914.6 KB | 2,244.2 ms |
| **`gpucc-client:-O3`** | **16/16** | **78.53 ms** | **80.60 ms** | **2.477×** | **42.9%** | **7,419.8 KB** | **2,414.1 ms** |
| `gpucc-client:-Os` | 16/16 | 89.21 ms | 90.77 ms | 2.199× | 38.1% | **6,290.5 KB** | 2,013.9 ms |
| `gcc:-O2` | 16/16 | 33.53 ms | 34.58 ms | 5.773× | 100.0% | 3,929.7 KB | 77,053.7 ms |
| `gcc:-O3` | 16/16 | 32.37 ms | 33.65 ms | 5.933× | 102.8% | 6,121.3 KB | 106,654.2 ms |
| `clang:-O3` | 16/16 | 29.79 ms | 32.11 ms | 6.217× | 107.7% | 5,029.9 KB | 71,885.5 ms |

### Per-Domain Summary (`gpucc -O3` vs `gcc -O3`)

| Domain (Workloads) | `gpucc -O3` Kern GM | `gpucc -O3` Speedup vs `-O0` | Parity vs `gcc -O2` | `gpucc -O3` Compile | `gcc -O3` Compile | Compile Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **Parsing & Hashing** (`yyjson`, `xxHash`) | 41.63 ms | **8.03×** | **57.2%** (`xxHash`: **104.4%**) | **281.8 ms** | 9,312.3 ms | **33.0×** |
| **VMs & Databases** (`Lua 5.4`, `SQLite` OLTP & OLAP) | 108.97 ms | **1.58×** | **47.3%** (`SQLite`: **54.1%**) | **527.0 ms** | 64,321.7 ms | **122.1×** |
| **Data Compression** (`zlib`, `zstd`, `LZ4`, `bzip2`) | 84.44 ms (`-O2`) | **2.17×** | **46.5%** (`zlib`: **70.6%**) | **547.3 ms** | 13,665.3 ms | **25.0×** |
| **Media & DSP** (`FFmpeg swscale`, `FFmpeg avutil`, `QOI`) | 62.96 ms (`-O2`) | **2.23×** | **44.7%** (`avutil`: **58.4%**) | **605.9 ms** | 17,380.5 ms | **28.7×** |
| **Cryptography** (`mbedTLS` AES, ChaCha20, RSA, SHA-512) | 100.54 ms | **2.44×** | **31.6%** (`AES-GCM`: **50.9%**) | **452.1 ms** | 1,974.4 ms | **4.4×** |

**Notable Real-World Highlights**:
- **`xxHash 0.8.2` (`xxhash_xxh64_xxh3`)**: `gpucc -O3` reaches **`5,940.9 MB/s`** (`20.53 / 26.64 ms`, **`27.1×` faster than `gpucc -O0`**), beating `gcc -O2` (`5,690.5 MB/s`, `27.81 ms` -> **`104.4%` parity**) via zero-`LEA` `XXH_memcpy` lowering, multi-level `XXH3_scalarRound` inlining, and 256-bit AVX2 `VPMULUDQ`+`VPADDQ`+`VPERMPD` stripe vectorization.
- **Compact Code Generation on Complex Codebases**: On **`zstd 1.5.6`**, `gpucc -Os` (`478.4 KB`), `gpucc -O2` (`548.4 KB`), and `gpucc -O3` (`579.5 KB`) all emit **smaller `.text` sections than `gcc -O2` (`586.0 KB`), `gcc -O3` (`759.8 KB`), and `clang -O3` (`624.0 KB`)**; on **`LZ4 1.10.0`**, `gpucc -Os` (`58.5 KB`) and `gpucc -O3` (`87.9 KB`) are **smaller than `gcc -O2` (`107.1 KB`) and `gcc -O3` (`190.7 KB`)**.
- **Post-RA $O(1)$ Jump Tables in VMs & Bytecode Engines**: Collapsing all 83 VM opcodes of Lua 5.4's `luaV_execute` and 60+ switches in SQLite 3.47 into zero-relocation PIC `IR_JTABLE_JMP` tables drives `SQLite` OLTP/OLAP to **`54.1%` / `50.7%`** of `gcc -O2` while compiling **`>150×–229×` faster**.

---

## 5. Reproducing Benchmarks

```bash
# 1. Fetch upstream real-world benchmark packages (zlib, zstd, lz4, bzip2, mbedtls, ffmpeg, qoi, lua, sqlite, yyjson, xxHash)
bash scripts/fetch_realworld_eval.sh

# 2. Run the 8-mode, 16-target 4D Optimization Microbenchmark Suite
python3 scripts/bench_opt_quality.py \
  --modes gpucc-client:-O0,gpucc-client:-O1,gpucc-client:-O2,gpucc-client:-O3,gpucc-client:-Os,gcc:-O2,gcc:-O3,clang:-O3 \
  --repeats 3

# 3. Run the 8-mode, 16-workload Real-World Pure-C Software Evaluation Suite
python3 scripts/eval_realworld_suite.py --quick --repeats 3 \
  --modes gpucc-client:-O0,gpucc-client:-O1,gpucc-client:-O2,gpucc-client:-O3,gpucc-client:-Os,gcc:-O2,gcc:-O3,clang:-O3

# 4. Run the Statistical PC-Sampling Function-Level Disassembly X-Ray Profiler vs gcc
python3 scripts/eval_codegen_gaps.py --workloads xxhash_xxh64_xxh3,zlib_deflate_inflate,sqlite_oltp_btree

# 5. Run the <500ms Single-Command Linux 6.12.6 UP & SMP GPU Compile + In-VRAM GPU Link + Live QEMU Boot Gate
python3 scripts/bench_kernel_link.py --mode gpu-single-cmd --targets linux_boot_695,linux_boot_ext_1648 --repeats 5
```
