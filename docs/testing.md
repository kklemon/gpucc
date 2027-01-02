# Testing, Fuzzing & Conformance Verification

`gpucc` uses an 11-layer testing and performance-evaluation architecture natively covering **C99, C11, C17 (default `-std=gnu17`), C23, GPU-driven `.d` Depfiles & Drop-in `CC=gpucc-client` CMake/Ninja/Make Integration, 100% GPU-native ELF64 Linking (`-shared` `.so`, `-pie`, `-r`, static/dynamic, & Linux `vmlinux`), DWARF v4 (`-g`) Debugging & Source-Line Profiling, Multi-Optimization (`-O0`..`-O3`/`-Os`/`-Ofast`) Verification, and Real-World Code-Quality Profiling**:
1. Pure-host C++ unit tests compiled under ASan + UBSan (`test_host_modules`: CLI standard & `-O*`/`-f*` optimization flag matrix, optimizer-grade IR verifier covering ~228 scalar/SSE2/AVX2/FMA3/JTABLE opcodes and callee-saved clobber/register/branch invariants, C11 atomics & TLS opcodes, GNU `as` & in-process assembler AVX2/FMA3 byte-parity checks, ELF64 verifier, Mini-GAS `MiniPinnedVec` encoder, archive writer),
2. Stage-isolated IR/token/preprocessor/objdump FileCheck-lite snapshots (`14` snapshots),
3. Multi-standard ISO C99/C11/C17/C23 conformance, multi-opt matrix (`--opt-matrix`), & 5-mode equivalence (`1,823` total tests across `existing`, `snapshots`, `44` preprocessor tests, `219` `c-testsuite` tests, `64` dedicated C11/C17/C23 feature tests in `tests/c11_c23/`, and `1,479` curated UB-free GCC `gcc.c-torture/execute` tests),
4. Bidirectional System V AMD64 cross-compiler & mixed-optimization (`-O0` <-> `-O3`) ABI fuzzing (`36` curated static triplets = `72` base links / `288` multi-opt & mixed-opt links covering C99 + C11 `_Alignas(16)`/`_Alignas(32)`, nested anonymous structs/unions + bitfields, C23 fixed-underlying-type enums, and cross-TU `_Atomic` scalars/8B-structs/`bool`/`nullptr_t`, plus random `--std {c99,c11,c17,c2x}` generation),
5. Multi-standard, multi-optimization (`--opt-levels O0,O1,O2,O3,Os`) UB-free Csmith + Clang UBSan/ASan differential fuzzing + `-O0`-guarded `cvise` reducer (`--std {c99,c11,c17,c23,gnu99,gnu11,gnu17,gnu23}`),
6. Source-mapped `file:line:col` negative diagnostics (`159` negative C99/C11/C23 tests + `8` zero-false-positive valid guards + `159` multi-TU batch isolation pairs), `16`-strategy C99/C11/C23 adversarial malformed-input mutation fuzzing, CUDA `compute-sanitizer` kernel audits, and `5` real-world upstream benchmark test suites,
7. **GPU-Native ELF64 Linker Conformance (`-shared` `.so`, `-pie`, `-r`, Static/Dynamic & Linker Scripts) & `< 50 ms` Warm / `< 450 ms` Uncached Full-Kernel Compile+Link Verification** (`63` multi-file linker tests across relocations, symbols/archives, dynamic `libc`/`-lm`/`-pthread`/`-static`/`-nostdlib`, `15` `-shared`/`.gnu.hash`/visibility/soname/rpath/ctors/`--as-needed`/`-pie`/`-r` tests across `host_fast` and 82-SM `GPUCC_FORCE_GPU_USER_LD=1`, linker scripts, DWARF `.debug_*` concatenation/relocation/stripping, and negative linker diagnostics + end-to-end Linux 6.12.6 UP/SMP compile+link+QEMU boot benchmark harness in both cached and `GPUCC_NO_TU_CACHE=1` uncached modes),
8. **Compiler Optimization Torture, Multi-Opt Differential Equivalence, Strict White-Box IR/ASM Transformation Scorer & 4D Microbenchmark Suite** (`100` UB-free adversarial optimizer torture & transformation tests in `tests/opt/` run across `-O0,-O1,-O2,-O3,-Os,-Ofast`, mixed-TU `-O0` <-> `-O3` linking, `196` multi-TU GPU batch wave compiles, and strict white-box `--dump-ir`/`objdump` pass enforcement via `scripts/run_opt_tests.py --strict-target-transforms`, plus `16` self-verifying compute microbenchmarks in `tests/opt_benchmarks/` benchmarked via `scripts/bench_opt_quality.py`),
9. **16-Workload Real-World Pure-C Software Evaluation Suite & Statistical PC-Sampling Disassembly X-Ray Profiler** (`16` deterministic real-world workloads across `11` unmodified upstream packages and `5` domains in `tests/realworld_eval/` evaluated via `scripts/eval_realworld_suite.py`, paired with `LD_PRELOAD` function-level statistical PC sampling and side-by-side `gpucc` vs `gcc` disassembly gap attribution via `scripts/eval_codegen_gaps.py` and `scripts/prof_pc_sampler.c`),
10. **End-to-End DWARF v4 (`-g`) Conformance, `-fcompare-debug`, Headless `gdb`, `addr2line` & Source-Line Profiling Suite** (`61` automated tests in `tests/dwarf/` via `scripts/run_dwarf_tests.py` verifying `readelf --debug-dump`, bit-identical `.text` across `-O0..-O3,-Os`, `-g0`/`-g1`/`-gline-tables-only`/`.gtup` cache isolation/`-Wl,-S`/`-s`, multi-TU `addr2line -f -e`, interactive `gdb -batch` breakpoints/6-frame backtraces/locals/args/enums/`ptype`/`next`/`step`/`finish`, `objdump -d -S`, and `ITIMER_PROF` + `LD_PRELOAD` statistical source-line attribution),
11. **GPU Depfile (`.d`), GCC Driver Compatibility & End-to-End `CC=gpucc-client` CMake / Ninja / Make Integration Suite** (`32` automated depfile & driver tests in `tests/depfile/` via `scripts/run_depfile_driver_tests.py` covering `-MD`/`-MMD`/`-M`/`-MM`/`-MG`/`-MP`/`-MF`/`-MT`/`-MQ`, `#if` branch pruning, computed `#include`, `-isystem`/`-iquote`/`-idirafter`, `.gtup` cache-hit `.d` emission, 16-TU parallel `-c -MD` micro-batching, and `--version`/`-v`/`-dump*`/`-print-*`/`-E -dM`, plus `8` end-to-end CMake/Ninja/Make suites via `scripts/run_cmake_ninja_tests.py` building `tests/cmake_integration/multi_pkg/` and `5` unmodified upstream C repositories under `GPUCC_STRICT_GPU_LD=1`).

---

## Quickstart

```bash
# Build gpucc, gpucc-client, and test_host_modules
cmake -B build && cmake --build build -j$(nproc)

# Run the fast PR CTest suite (~30-45s: host modules, torture suites, regressions,
# 14 snapshots, 44 PP tests, 219 c-testsuite, 64 C11/C17/C23 conformance tests,
# 36 Cross-ABI cases / 72 links, and 159 file:line:col diagnostic gates)
ctest --test-dir build --output-on-failure

# Run the thorough suite (full 1,823-test conformance + Csmith + 5 upstream benchmarks + compute-sanitizer)
cmake --build build --target check-thorough
```

---

## Language Standards, Inspection, Verification & Anti-Deadlock Flags

`gpucc` and `gpucc-client` default to **`-std=gnu17`** (`__STDC_VERSION__ == 201710L`) and expose standard selection, stage-inspection, and safety flags for automated testing:

| Flag / Env Var | Description |
|---|---|
| `-std=c89` / `c99` / `c11` / `c17` / `c23` (`c2x`) | Strict ISO C standard mode (`CF_STRICT_C99` + corresponding `__STDC_VERSION__` & keyword set) |
| `-std=gnu89` / `gnu99` / `gnu11` / `gnu17` / `gnu23` | GNU-extended C standard mode (`-std=gnu17` is the default) |
| `-O0` / `-O` / `-O1` / `-Og` / `-O2` / `-O3` / `-Os` / `-Oz` / `-Ofast` | Optimization level selection (`-O0` skips IR peephole & register promotion; `-O1+` defines `__OPTIMIZE__`; `-Os`/`-Oz` defines `__OPTIMIZE_SIZE__`; `-O0`/`-fno-inline` defines `__NO_INLINE__`; `-Ofast`/`-ffast-math` defines `__FAST_MATH__`) |
| `-fwrapv`, `-fno-strict-aliasing`, `-fno-inline`, `-fno-unroll-loops`, `-fno-tree-vectorize`, `-fomit-frame-pointer` | Fine-grained codegen & optimizer control flags (with positive/negative last-flag-wins overrides) |
| `-g`, `-g2`, `-g3`, `-ggdb`, `-gdwarf-4`, `-gdwarf` | Emit full DWARF v4 debug sections (`.debug_info`, `.debug_abbrev`, `.debug_line`, `.debug_str`, `.debug_aranges`, `.debug_frame`) with zero `.text` divergence |
| `-g1`, `-gline-tables-only`, `-g0` | Emit minimal line-table/subprogram DWARF v4 (`-g1` / `-gline-tables-only`) or disable debug emission (`-g0`, last `-g*` flag wins) |
| `-Wl,-S`, `-Wl,--strip-debug`, `-s`, `-Wl,--strip-all` | Strip `.debug_*` sections while keeping `.symtab` (`-Wl,-S`) or strip both `.debug_*` and `.symtab`/`.strtab` (`-s`) in GPU and host linkers |
| `-pthread` | Define `_REENTRANT=1` during preprocessing and link `-pthread` (for C11 `_Atomic` / `_Thread_local` multi-threaded tests) |
| `-E`, `--dump-pp` | Run GPU preprocessor only and print preprocessed C source (`stdout` or `-o <file>`) |
| `--dump-tokens` | Dump GPU lexer token stream and structural brace-match invariants |
| `--dump-ir` | Dump post-regalloc 16-byte `IrOp` micro-ops per compiled function |
| `--verify-ir` | Validate `IrFuncMeta` arena bounds, all ~228 opcodes (x86-64, atomics, TLS, SSE2, 32-opcode integer/media + FP 256-bit AVX2/FMA3/VEX-SIB, and `IR_JTABLE_JMP`/`IR_JTABLE_TARGET`), GP/XMM/YMM register indices, `JCC`/`SETCC`/`CMOVCC` condition codes, strict `< ir_len` jump/label/table targets, 16-byte RSP alignment, `-mno-sse` VEX/SSE suppression, and System V AMD64 callee-saved clobber invariants (`RBX`/`R12`–`R15` vs `used_callee_mask`) |
| `--verify-elf` | Validate emitted ELF64 headers, section bounds, symbol table (including `STT_TLS` / `SHF_TLS`), and relocations (`R_X86_64_TPOFF32`, `R_X86_64_GOTTPOFF`) |
| `--verify` / `GPUCC_VERIFY=1` | Enable brace-match, `--verify-ir`, and `--verify-elf` structural checks |
| `-fsyntax-only` | Run preprocessor, lexer, decl, and semantic/type checks without emitting ELF or linking |
| `-pedantic-errors` | Enforce strict ISO C constraints (promoting GNU extensions to hard errors) |
| `-Werror` / `-Wno-error` | Promote compiler warnings to hard errors |
| `--timeout-ms <N>` / `GPUCC_TIMEOUT_MS` | Socket deadline for `gpucc-client` (default `30000` ms); auto-`SIGKILL`s wedged daemon PID and exits `124` |
| `GPUCC_NO_TU_CACHE=1` / `GPUCC_COLD_CACHE=1` | Bypass the post-Preprocessor GPU Merkle-SHA256 TU ELF cache (`NO_TU_CACHE`) or all persistent `/dev/shm` caches (`COLD_CACHE`) to force full uncached compilation |

---

## Test Harnesses (`scripts/`)

1. **Master Conformance, Preprocessor, Snapshots & 5-Mode Equivalence (`scripts/run_tests.py`, `scripts/run_conformance.py`)**
   ```bash
   # Run all 64 C11/C17/C23 conformance tests (honoring per-file // FLAGS: and // EXTRA_SOURCES:)
   python3 scripts/run_tests.py --compiler gpucc-client --suite c11-c23 --jobs 8 --verify

   # Run all 1,823 tests (including c11-c23) gated against the GNU-extension XFAIL manifest
   python3 scripts/run_tests.py --compiler gpucc-client --suite all --jobs 8 --verify \
       --xfail tests/xfail/gpucc_phase1.txt

   # Run existing suites across a multi-standard matrix (--std c99 / c11 / c17 / gnu23)
   python3 scripts/run_tests.py --compiler gpucc-client --suite c-testsuite --std c23 --jobs 8 --verify

   # 5-mode equivalence oracle (cold vs daemon vs Multi-PCH batch vs NO_PCH vs LEAN) on C11/C23 & C99
   python3 scripts/run_tests.py --compiler gpucc --suite c11-c23 --verify --check-equivalence
   python3 scripts/run_tests.py --compiler gpucc --suite c-testsuite --limit 80 --verify --check-equivalence
   ```
2. **Bidirectional System V AMD64 Cross-ABI Fuzzer (`scripts/fuzz_abi.py`, `tests/abi/`)**
   ```bash
   # Run all 36 curated static ABI triplets (72 directional links, including C11 _Alignas(16/32),
   # nested anonymous structs/unions + bitfields, C23 fixed-underlying-type enums, and _Atomic/bool/nullptr_t)
   python3 scripts/fuzz_abi.py --static-suite --compiler gpucc-client --jobs 8 --verify

   # Random bidirectional Cross-ABI fuzzing across C99, C11, or C23 (--std c99 / c11 / c17 / c2x)
   python3 scripts/fuzz_abi.py --seeds 200 --std c2x --compiler gpucc-client --jobs 16 --verify
   ```
3. **Multi-Standard Csmith Differential Fuzzer + 4-Gate `cvise` Reducer (`scripts/fuzz_csmith.py`)**
   ```bash
   # Differential fuzzing against Clang UBSan+ASan under C99, C11, C17, or C23
   python3 scripts/fuzz_csmith.py --profile c99-full --std c17 --seeds 150 --compiler gpucc-client --jobs 16 --verify
   python3 scripts/fuzz_csmith.py --profile c99-full --std c23 --seeds 150 --compiler gpucc-client --jobs 16 --verify
   python3 scripts/fuzz_csmith.py --compiler gpucc-client --std c23 --verify --reduce-file /path/to/failing_seed.c
   ```
4. **Upstream Real-World Functional Test Suites (`scripts/run_benchmark_tests.py`)**
   ```bash
   # Compiles & runs verification suites for zlib, Lua 5.4, SQLite 3.47, mbedTLS 2.28, and zstd 1.5
   python3 scripts/run_benchmark_tests.py --compiler gpucc-client --bench all --verify
   ```
5. **Source-Mapped `file:line:col` Diagnostics & Adversarial Malformed-Input Fuzzer (`scripts/run_diag_tests.py`, `scripts/fuzz_malformed.py`)**
   ```bash
   # Verify all 159 negative C99/C11/C23 diagnostic tests (exact file:line:col + error regex, 0 XFAILs)
   python3 scripts/run_diag_tests.py --compiler gpucc-client --level diagnostic --require-col --jobs 8

   # Verify all 8 positive zero-false-positive guards & 159 multi-TU batch isolation tests
   python3 scripts/run_diag_tests.py --compiler gpucc-client --check-valid-guards --jobs 8
   python3 scripts/run_diag_tests.py --compiler gpucc-client --batch-check --jobs 8

   # 16-strategy C99/C11/C23 adversarial malformed-input fuzzer (cycles C99/C11/C17/C23 + daemon canary)
   python3 scripts/fuzz_malformed.py --compiler gpucc-client --std auto --seeds 400 --batch-wave 8
   ```
6. **CUDA Kernel Sanitizer Runner (`scripts/run_compute_sanitizer.py`)**
   ```bash
   # Automatically sets GPUCC_CLEAN_EXIT=1 and runs standalone gpucc under NVIDIA compute-sanitizer
   python3 scripts/run_compute_sanitizer.py --tool memcheck --extra-gpucc-arg=--verify --check-exit-code yes tests/c99_torture.c
   python3 scripts/run_compute_sanitizer.py --tool initcheck --extra-gpucc-arg=--verify --check-exit-code yes tests/c99_torture.c
   python3 scripts/run_compute_sanitizer.py --tool racecheck --batch --extra-gpucc-arg=--verify --extra-gpucc-arg=-std=c11 \
       --check-exit-code yes tests/c11_c23/25_c11_atomic_basic_ops.c tests/c11_c23/33_c11_thread_local_basic.c
   ```

---

## Layer 7: GPU-Native ELF64 Linker & Full-Kernel Verification

Layer 7 validates both **ELF64 linker correctness** (`tests/linker/`, `scripts/run_linker_tests.py`) and **end-to-end `<500ms` full-kernel compile + GPU link + QEMU boot performance** (`scripts/bench_kernel_link.py`).

### 1. GPU Linker Conformance, Relocation, Linker-Script & Diagnostic Suite (`scripts/run_linker_tests.py`)

`tests/linker/` contains **63 self-contained multi-file linker test cases** (`56` portable cases on `gcc`/`clang` + `7` additional 82-SM `GPUCC_FORCE_GPU_USER_LD=1` GPU verification variants on `gpucc`/`gpucc-client`) organized into 7 categories, 100% golden-verified against `gcc` + GNU `ld` and `clang` + GNU `ld`:

| Category | Count | Coverage |
|---|---|---|
| `relocs/` | 9 | Cross-TU `R_X86_64_PC32`/`PLT32` (including `>512KB` large offsets), `R_X86_64_64` pointer tables & positive/negative addends, `R_X86_64_32`/`32S` (`-fno-pie` & `-mcmodel=kernel`), cross-compiler `GOTPCREL`/`GOTPCRELX`/`REX_GOTPCRELX` (`gcc -fPIC -fno-plt` + target `-c`), and `_Thread_local` `.tdata`/`.tbss` (single-thread & 4-thread `pthread_create`) |
| `symbols_archives/` | 10 | `STB_WEAK` function & variable overrides, weak undefined symbols resolving to `0`, `SHN_COMMON` tentative merge + alignment upgrade (`-fcommon`), `STB_LOCAL` static isolation, `__attribute__((alias(...)))`, GNU `ar` lazy extraction (`!<arch>`), thin archives (`ar cDPrsT`, `!<thin>`), `--whole-archive`/`--no-whole-archive` constructors, and circular `--start-group`/`--end-group` archives |
| `dynamic_libc/` | 6 | Dynamic `libc` (`printf`, `fprintf(stdout/stderr)` `R_X86_64_COPY`, `malloc`/`free`, `qsort` callback), `-lm`, `-pthread` + `<stdatomic.h>`, freestanding `-nostdlib` `_start` raw Linux `exit_group(42)` syscall, `-static` `libc.a` linking, and link-only `.o` mode (0 `.c` files) |
| `shared_pie_reloc/` | 15 | 100% GPU-native `-shared` (`ET_DYN` `.so`, `.gnu.hash`, exported `.dynsym`, `DT_SONAME`, `DT_RUNPATH`/`DT_RPATH` `$ORIGIN`, `STV_DEFAULT`/`STV_HIDDEN`/`STV_PROTECTED`, `#pragma GCC visibility`, `-fvisibility=hidden`, priority `.init_array`/`.fini_array` constructors/destructors, `dlopen`/`dlsym` + `-rdynamic`, `R_X86_64_RELATIVE` & ELF symbol interposition, 3-tier `.so` DAG + `--as-needed`/`--no-as-needed`, bidirectional `gcc` <-> `gpucc` `.so` ABI), `-pie` ASLR + `_Thread_local` executables, and `-r` (`ET_REL`) partial linking + `-fcommon` `SHN_COMMON` + DWARF preservation (`10` base + `5` 82-SM `GPUCC_FORCE_GPU_USER_LD=1` variants) |
| `scripts/` | 9 | Custom `.lds` (`ENTRY`, `SECTIONS`, `. = 0x400000`, `ALIGN`, boundary symbols), auto-synthesized `__start_<sec>`/`__stop_<sec>` across 3 TUs, `KEEP(*(SORT(___ksymtab+*)))`, `PROVIDE()`, `AT(...)` physical LMA != virtual VMA (`LOADADDR`/`ADDR`/`SIZEOF`/`ABSOLUTE` verified via `readelf -l`), `/DISCARD/` (verified via `readelf -S`), `_Alignas(64)`/`_Alignas(4096)` over-aligned sections, expression arithmetic/`DEFINED()`, and wildcard section ordering |
| `dwarf/` | 6 | Multi-TU DWARF v4 `.debug_*` concatenation, cross-CU relocation patching (`host_fast` & 82-SM `GPUCC_FORCE_GPU_USER_LD=1`), `gdb` backtraces, and `-Wl,-S` / `-s` stripping |
| `diagnostics/` | 8 | Negative linker error tests: undefined symbol, multiply-defined strong function/variable, linker script `ASSERT(0, ...)`, missing `-l` library, missing `.o` file, and truncated/corrupt `.o` & `.a` files (verifying clean non-zero exit with zero segfaults or CUDA crashes) |

Passing `--verify-elf` enforces structural ELF64 invariants on every output binary: valid ELF64/x86-64 headers, `PT_LOAD` page alignment (`p_offset % p_align == p_vaddr % p_align`), non-overlapping `PT_LOAD` ranges, `e_entry` inside an executable `PT_LOAD` segment, non-executable `PT_GNU_STACK`, and zero unexpected leftover static `SHT_RELA` sections.

```bash
# Golden reference verification (100% pass against gcc + GNU ld and clang + GNU ld)
python3 scripts/run_linker_tests.py --compiler gcc --verify-elf --jobs 8
python3 scripts/run_linker_tests.py --compiler clang --verify-elf --jobs 8

# Test gpucc / gpucc-client with GPU-native ELF64 linker (--gpu-ld)
python3 scripts/run_linker_tests.py --compiler gpucc-client --linker-flag=--gpu-ld --verify-elf --jobs 8

# Test host-ld fallback baseline, filter by category, or emit JSON report
python3 scripts/run_linker_tests.py --compiler gpucc-client --linker-flag=--host-ld --verify-elf \
    --category relocs,symbols_archives --json-out /tmp/linker_report.json
```

### 2. End-to-End `< 50 ms` Warm (`< 440 ms` Uncached) Linux 6.12.6 SMP Compile + GPU Link + QEMU Boot Benchmark (`scripts/bench_kernel_link.py`)

Benchmarks cold-start (`gpucc`) and warm-daemon (`gpucc-client`) end-to-end compile + link wall time (best & median of `N` repeats) across multi-TU user-space targets (`zlib`, `lua`, `sqlite`) and both Linux 6.12.6 kernels (`linux_boot_695` UP @ **`27.5 ms` cached / `267.7 ms` uncached** & `linux_boot_ext_1648` 1,473-C + 23-`.S` SMP @ **`48.8 ms` cached / `435.3 ms` uncached**), strictly inside an isolated `/tmp/gpucc_klink_bench_<pid>/` workspace (never mutating `/tmp/linux-boot*`). Validates `vmlinux` via `readelf -h -l` and boots the GPU-emitted RFC-1952 Gzip+CRC32 `bzImage` live in `qemu-system-x86_64 -smp 2` (asserting `GPUCC_VM_BOOT_OK`, `NET_PING_OK`, and absence of `Bad page map`).

```bash
# Dry-run: validate all paths, non-C .S object lists, linker scripts, initramfs, and QEMU commands
python3 scripts/bench_kernel_link.py --dry-run --mode all --targets all

# Single-command GPU compile + in-VRAM GPU link (<500ms budget PASS/FAIL gate) + live QEMU -smp 2 boot
python3 scripts/bench_kernel_link.py --mode gpu-single-cmd --targets linux_boot_ext_1648 \
    --repeats 3 --budget-ms 500 --json-out /tmp/kernel_gpu_link_bench.json

# Compare all three modes side-by-side: gpu-single-cmd vs gpu-compile-host-ld vs gcc-baseline
python3 scripts/bench_kernel_link.py --mode all --targets all --repeats 3 \
    --json-out /tmp/kernel_link_comparison.json
```

---

## Layer 8: Compiler Optimization Torture, Multi-Opt Equivalence & Code-Quality Benchmarking

Layer 8 guards against miscompilations across `-O0`, `-O1`, `-O2`, `-O3`, `-Os`, and `-Ofast` while quantitatively scoring every optimization pass on IR/disassembly transformations, `.text` size, runtime speedup, and GPU compilation throughput.

### 1. Adversarial Optimizer Torture & White-Box Transformation Suite (`tests/opt/`, `scripts/run_opt_tests.py`)

`tests/opt/` contains **100 self-contained, UB-free C99/C11/C23 test programs** (golden-verified across `gcc -O0..-Os`, `clang -O0..-O3`, and `clang -fsanitize=undefined,address`, with zero inline `asm` so GPU IR optimization passes never bail out early):

| Category | Count | Optimizer Failure Modes Targeted |
|---|---|---|
| `aliasing_memory/` | 15 | Dynamic must/may-alias pointers, `char*` legal byte aliasing, `union` punning, address-escaped locals mutated in loops, `restrict` vs overlapping shifts, sub-word store-to-load forwarding width mismatches, adjacent bitfield RMW hazards, self/chained struct copies |
| `cfg_loops/` | 17 | Zero-trip LICM `NULL`/div-by-zero fault traps, conditional store capture, unsigned wrap & `INT_MAX` boundary induction, countdowns, coupled IVs, unroll remainder sweeps (`0..65`), loop-carried RAW/WAR/WAW, multi-exit LCSSA live-outs, `continue` latches, irreducible `goto` & Duff's device, 18-opcode bytecode VM switch-in-loop |
| `arith_folding_gvn/` | 18 | Signed power-of-2 div/mod on negative dividends, 32/64-bit magic-multiplier constant div/mod, short-circuit guarded div-by-zero traps, constant-multiply strength reduction, narrow int promotion cascades, `_Bool` canonicalization, 32/64-bit rotates, variable `%cl` shifts with live `%rcx`, diamond GVN/CSE & kills, overflow/bit builtins, signed overflow reassociation traps |
| `floating_point/` | 11 | IEEE-754 `+0.0` vs `-0.0`, `NaN` ordered vs unordered comparison inversions (`!(x < y)` vs `x >= y`), strict non-associativity, `(double)(float)x` truncation, `uint64_t >= 2^63` <-> FP conversions, Kahan summation, subnormals |
| `dse_volatile_atomics_setjmp/` | 13 | `volatile` load/store ordering & 0-trip loop preservation, DSE aliasing reads between stores, partial struct/array overwrites, escaped local DSE traps, 2-thread C11 `_Atomic` acquire/release & `seq_cst` barriers, `setjmp`/`longjmp` local preservation |
| `regalloc_abi_inlining/` | 13 | 28-live-GP & 20-live-XMM spiller torture across `idiv`/`%cl`/calls, 4-level callee-saved `RBX`/`R12`–`R15` integrity, `static inline` shared `static` locals, `&param` mutation & shadowing, mutual/direct recursion cutoffs, tail-call local-stack-escape traps, cyclic tail-call arg permutation, cross-TU System V struct & variadic GP/XMM ABI |
| `transforms/` | 13 | White-box IR & x86-64 disassembly pass targets (`OPT-BASELINE-O1-*` enforced in CI + `OPT-TARGET-O2/O3-*` quantitative pass scorecard for constant folding, DCE, strength reduction, magic-mul const div, CSE/GVN, DSE, LICM, inlining, tail-call elimination, SROA) |

```bash
# Run all 100 optimizer tests across all 6 opt levels + mixed -O0<->-O3 linking + GPU batch wave + strict white-box O2/O3 transform enforcement
python3 scripts/run_opt_tests.py --opt-levels=-O0,-O1,-O2,-O3,-Os,-Ofast \
    --mixed-opt --batch-check --strict-target-transforms

# Sweep existing conformance, Cross-ABI, and Csmith suites across multiple optimization levels
python3 scripts/run_tests.py --compiler gpucc-client --suite c-testsuite --opt-matrix O0,O1,O2,O3,Os --jobs 8 --verify
python3 scripts/fuzz_abi.py --static-suite --opt-levels O0,O2,O3 --mixed-opt --compiler gpucc-client --jobs 8 --verify
python3 scripts/fuzz_csmith.py --seeds 100 --opt-levels=-O0,-O2,-O3 --compiler gpucc-client --jobs 16 --verify
```

### 2. 4-Dimensional Generated-Code Quality & Compile-Speed Microbenchmarks (`tests/opt_benchmarks/`, `scripts/bench_opt_quality.py`)

`tests/opt_benchmarks/` provides **16 deterministic, self-verifying compute microbenchmarks** (`01_gemm_tile_i32` .. `16_sroa_vec3_physics`) measuring checksum parity, GPU compile speed (`ms`), `.text` bytes / live IR ops, and x86-64 execution runtime (`ms`) vs `gcc` and `clang`:

```bash
# Fast smoke verification (<2s across all 16 microbenchmarks)
python3 scripts/bench_opt_quality.py --quick --suite micro --modes gpucc-client:-O0,gpucc-client:-O3,gcc:-O2 --verify

# Full 8-mode, 3-repeat microbenchmark quality & compile-speed evaluation
python3 scripts/bench_opt_quality.py \
    --modes gpucc-client:-O0,gpucc-client:-O1,gpucc-client:-O2,gpucc-client:-O3,gpucc-client:-Os,gcc:-O2,gcc:-O3,clang:-O3 \
    --repeats 3
```

---

## Layer 9: Real-World Pure-C Evaluation Suite & Statistical PC-Sampling Gap Profiler

Layer 9 benchmarks end-to-end optimization quality and compilation throughput on **16 real-world workloads across 11 unmodified upstream C repositories and 5 domains** (`zlib 1.3.1`, `zstd 1.5.6`, `LZ4 1.10.0`, `bzip2 1.0.8`, `mbedTLS 2.28.9` [AES-GCM, ChaCha20-Poly1305, RSA-2048, SHA-512], `FFmpeg 7.1` [`libswscale`, `libavutil`], `QOI` + 2D filters, `Lua 5.4.7`, `SQLite 3.47` [OLTP & OLAP], `yyjson 0.10.0`, and `xxHash 0.8.2`), and attributes runtime gaps down to individual hot functions and x86-64 instruction mixes:

```bash
# Fetch & verify SHA-256 / pins for all 11 upstream benchmark packages
bash scripts/fetch_realworld_eval.sh

# Run all 16 real-world workloads across gpucc (-O0..-O3/-Os), gcc (-O2/-O3), and clang (-O3) (full scale=1.0, or add --quick for scale=0.25)
python3 scripts/eval_realworld_suite.py --repeats 3 \
    --modes gpucc-client:-O0,gpucc-client:-O1,gpucc-client:-O2,gpucc-client:-O3,gpucc-client:-Os,gcc:-O2,gcc:-O3,clang:-O3

# Profile hot functions via LD_PRELOAD ITIMER_PROF statistical PC sampling & compare disassembly vs gcc
python3 scripts/eval_codegen_gaps.py --workloads xxhash_xxh64_xxh3,zlib_deflate_inflate,lua54_compute_gc
```

See [docs/optimizations.md](optimizations.md) and [docs/benchmarks.md](benchmarks.md) for detailed optimization pass documentation and measured results.

---

## Layer 10: DWARF v4 (`-g`) Debug Info, Headless `gdb`, `addr2line` & Source-Line Profiling Suite

`tests/dwarf/` and `scripts/run_dwarf_tests.py` (`dwarf_debug_info` CTest target) validate end-to-end DWARF v4 emission across the GPU compiler, `.gtup` persistent TU ELF cache, Mini-GAS/Full-GAS hybrid merger, and GPU ELF64 linkers (`--gpu-ld` on both `host_fast` and 82-SM `GPUCC_FORCE_GPU_USER_LD=1`):

| Category | Count | Verification Scope |
|---|---:|---|
| `structural/` | 16 | `readelf --debug-dump=info,abbrev,line,decodedline,frames,aranges,str` across single-TU `.o` & multi-TU executables (`-O0..-Os`, `-g1`, `-ggdb`, `-gdwarf-4`) with zero `readelf` warnings/errors |
| `compare_debug/` | 15 | Strict `-fcompare-debug` bit-identical `.text` machine-code invariance with vs. without `-g` across `O0`, `O1`, `O2`, `O3`, and `Os` |
| `flags_strip_cache/` | 9 | `-g0`, `-g -g0` last-flag-wins, `-g1` / `-gline-tables-only` size & `addr2line` check, `.gtup` Merkle-SHA256 cache key isolation across non-`-g` / `-g` / `-g1`, `-Wl,-S`, `--strip-debug`, `-s`, `--strip-all` |
| `addr2line/` | 7 | 11 multi-TU function/callsite probes (including header `static inline`, `#line` overrides, and file-scope `static` collisions) across `-O0..-Os` and `GPUCC_FORCE_GPU_USER_LD=1` |
| `gdb/` | 6 | Headless `gdb -batch`: function & `file:line` breakpoints, 6-frame multi-TU `bt` across `-O0/-O1/-O2`, `info args`/`info locals`/`print` on scalars, structs, pointers, nested aggregates, unions, bitfields, symbolic `enum` constants, globals & statics, and `next`/`step`/`finish` execution |
| `types/` | 1 | All 11 DWARF type tags (`base`, `pointer`, `const`, `typedef`, `array`, `structure`, `union`, `enumeration`, `subroutine`, `member` bitfields, `enumerator`) + live `gdb ptype` & `sizeof` checks |
| `profiling/` | 7 | `ITIMER_PROF` `SA_SIGINFO` `REG_RIP` + `LD_PRELOAD` statistical PC-sampling source-line attribution (`100%` exact loop lines at `-O0/-O2/-O3`) and `objdump -d -S` C source interleaving |

```bash
# Run all 61 DWARF v4 tests across -O0,-O1,-O2,-O3,-Os via gpucc-client (~3.1s)
python3 scripts/run_dwarf_tests.py --compiler gpucc-client --opt-levels O0,O1,O2,O3,Os --jobs 8 --verify --verbose

# Golden reference verification against gcc and clang
python3 scripts/run_dwarf_tests.py --compiler gcc --opt-levels O0,O1,O2,O3,Os --jobs 8
python3 scripts/run_dwarf_tests.py --compiler clang --opt-levels O0,O1,O2,O3,Os --jobs 8
```

---

## Layer 11: GPU Depfile (`.d`), GCC Driver Compatibility & `CC=gpucc-client` CMake / Ninja / Make Integration

Layer 11 validates drop-in `CC=gpucc-client` build-system compatibility across two complementary test suites (`depfile_driver_compat` and `cmake_ninja_integration` CTest targets):

### 1. GPU Depfile (`.d`) & GCC Driver Introspection Suite (`tests/depfile/`, `scripts/run_depfile_driver_tests.py`)

**32 automated tests** (`10` `depfile_flags`, `8` `include_closure`, `4` `cache_and_batch`, `10` `driver_compat`) golden-verified 32/32 against `gcc` and `clang`:
- **Make/Ninja `.d` dependency generation**: `-MD`, `-MMD`, `-M`, `-MM`, `-MG`, `-MP` phony header rules, `-MF` (separate & joined), multiple `-MT` verbatim targets, `-MQ` Make-escaped targets (`$`, `#`, spaces), and Ninja `gcc`-style depfile parsing.
- **Exact GPU `#include` closure accuracy**: Inactive `#if 0` / `#ifdef` branch pruning, nested transitive chains, `#pragma once` / `#ifndef` guard deduplication, macro-computed `#include HEADER_PATH`, `-include` forced headers, `-isystem` / `-iquote` / `-idirafter` system-vs-user classification, and spaces/`$`/`#` path escaping.
- **Cache & parallel micro-batching**: `.gtup` Merkle-SHA256 TU cache-hit `.d` emission, Multi-PCH header dependency inheritance, and 16-way concurrent `-c -MD -MF <out>.d -MT <out>.o` daemon micro-batching with zero cross-TU bleed.
- **GCC driver probes**: `--version`, `-v` (`Target: x86_64-linux-gnu` / `gcc version` for CMake compiler detection), `-dumpversion`, `-dumpmachine`, `-print-search-dirs`, `-print-file-name=crti.o`, `-print-prog-name=ld`, `-E -dM` macro dumps (`__PIC__`, `__PIE__`, `__OPTIMIZE__`, `__STDC_VERSION__`), ordered `-D`/`-U`, and `-x c` / `-x none`.

```bash
python3 scripts/run_depfile_driver_tests.py --compiler gpucc-client --jobs 8 --verify --verbose
```

### 2. End-to-End `CC=gpucc-client` CMake + Ninja + Make Suite (`tests/cmake_integration/`, `scripts/run_cmake_ninja_tests.py`)

**8 end-to-end build-system integration tests** executed with `GPUCC_STRICT_GPU_LD=1` (guaranteeing 100% GPU-native `-shared` `.so`, `.a`, and executable linking with zero host-`ld` fallback):
- **`synthetic/` (2 suites)**: Builds `tests/cmake_integration/multi_pkg/` (static `libcore_static.a` + shared `libmath_shared.so` with `SOVERSION` + runtime `dlopen` `plugin_mod.so` + `app_main` + `ctest`) under both `cmake -G Ninja` and `cmake -G "Unix Makefiles"`.
- **`incremental/` (1 suite)**: Verifies Ninja `.ninja_deps` ingestion (0 rebuilds on second `ninja` run, selective 1-TU + `.so` rebuild when touching a transitive header, and zero-error `-MP` deleted-header refactoring).
- **`realworld/` (5 upstream C repositories)**: Configures, builds (`-G Ninja`), verifies `ET_DYN` `.so` artifacts via `readelf`, and executes functional tests for unmodified **`xxHash 0.8.2`**, **`LZ4 1.10.0`**, **`yyjson 0.10.0`**, **`zlib 1.3.1`**, and **`mbedTLS 2.28.9`** (115-TU 3-tier `libmbedcrypto.so` -> `libmbedx509.so` -> `libmbedtls.so` DAG + `generic_sum` SHA-256 verification).

```bash
python3 scripts/run_cmake_ninja_tests.py --compiler gpucc-client --suite all --jobs 16 --verbose
```
