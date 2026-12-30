# Experimental Apple Silicon backend

This is a cross compiler. It runs on macOS and emits **Linux x86-64 ELF relocatable objects**. Link and execute them on Linux x86-64. The CUDA build stays independent.

## Quick start

Use Xcode with the Metal toolchain on an Apple GPU with 32-lane SIMD groups. If `xcrun metal --version` reports a missing toolchain, run `xcodebuild -downloadComponent MetalToolchain`.

```sh
make -j4 metal
make test-metal
echo 'int answer(void) { return 42; }' > build/answer.c
build/metal/gpucc --metal --check -c build/answer.c -o build/answer.o
file build/answer.o
```

The same make targets on Linux build and test the CPU path only. No CUDA SDK is needed. The Metal library is embedded in the macOS executable.

* Use `--metal` (default on macOS) or `--cpu`. The CPU path uses one scalar lexer per translation unit. `-j N` caps the number of host workers.
* Use `.i` files for preprocessed C with comments removed and lines spliced, as produced by normal `-E` or `-E -P`. Preserve the file extension. Avoid `-C` and `-CC`.
* For `.c`, the driver invokes Clang for preprocessing only, targeting Linux x86-64. It suppresses GCC/Clang feature probes for unsupported extensions. Use `-I` and `-D` for local headers and defines. macOS doesn't ship Linux system headers. For glibc projects, preprocess on Linux.
* With multiple files, use distinct basenames. Objects go to the current directory. `-o` works on a single input. Keep batches below 1 GiB of source. The worst-case token buffers use considerably more memory than the input.
* `--check` compares each TU's token count, kinds, offsets, lengths, flags and meaningful values against the scalar lexer on the first pass. It catches backend discrepancies, including splits across tile boundaries. It cannot detect bugs common to both backends.
* `--lex-only` stops before delimiter indexing. `--bench N` warms up once, then measures N passes over resident preprocessed input without writing objects. `--copies N` can replicate inputs for a synthetic benchmark.

For example, to run the C99 suite through the Mac, first generate this file in the repository root on Linux.

```sh
gcc -E -P -std=gnu99 -U__GNUC__ -U__has_extension -Iinclude tests/c99_torture.c > c99.i
```

Compile on macOS with `build/metal/gpucc --check c99.i -o c99.o`. On Linux, run `cc -no-pie c99.o -lm -o c99 && ./c99`. The undefines keep glibc binary128 declarations and unsupported atomic builtins out of the preprocessed input.

## What runs where

The Metal kernels compute quote and line-marker state over 32-byte tiles. A hierarchical SIMD scan propagates state across long lines. Each tile tokenizes from its first safe boundary through the next occupied tile's boundary. The scanner and keyword classifier come from `gpu_lexer.cuh`. A second prefix scan assigns output slots. The final kernel compacts tokens and computes identifier hashes in shared Metal buffers.

Host workers decode numeric and character literals using the original parsers, including the double-precision float parser. They match delimiters, run the Arch A declaration pass and direct x86 emitter, then assemble ELF sections, symbols and relocations. Each worker exclusively owns a translation unit and its compiler scratch.

This path omits the CUDA preprocessor, Arch D IR/optimizer, assembler, custom ELF sections, symbol aliases, daemon and linker. The flags `-mcmodel=kernel -mno-sse -funsigned-char` pass through to the shared emitter. The kernel measurements below cover **lexing only**. Building a whole kernel still needs a compiler that handles kernel assembly and section annotations.

## Measuring performance

```sh
python3 scripts/bench_metal.py path/to/preprocessed/files --jobs 32
python3 scripts/bench_metal.py path/to/sqlite/inputs --objects --samples 21
```

The script groups real `.i` inputs into batches of about 128 MiB, runs the two backends on the same files and sums batch medians. The driver reports GPU command time, lexer time including host literal handling, and total time through the selected stage. Setup includes input, preprocessing, allocations and pipeline creation. Wall time also covers the first pass, any verification, benchmark repetitions and object writes.

### M3 Ultra measurements

One 80-GPU-core, 32-CPU-core M3 Ultra with 512 GB of unified memory, macOS 26.6.1. All comparisons use the same compiler, with the lexer backend changed.

A Linux 6.12.6 x86-64 SMP build with GCC 14 and `KCFLAGS=-save-temps=obj` supplied 981 preprocessed C translation units with matching objects. The 18 batches contained 2,370,416,322 source bytes and 505,690,446 tokens including TU terminators. All matched the CPU lexer. Each row sums medians of 11 warm passes per batch.

| Host worker limit | Metal lexer | CPU lexer | Metal throughput | CPU throughput | CPU / Metal time |
|---|---:|---:|---:|---:|---:|
| 24 | 253.1 ms | 390.6 ms | 9.37 GB/s | 6.07 GB/s | 1.54× |
| 32 | 252.7 ms | 344.9 ms | 9.38 GB/s | 6.87 GB/s | 1.36× |

With 32 workers the GPU commands took 196.7 ms in aggregate. Starting a fresh process for each of the 18 batches, including file reads and allocation, took 3.22 s for Metal and 3.12 s for CPU (median of three full traversals). Setup dominates that usage.

The following measurements include code generation and ELF construction. Each warm entry is the median of five runs of 21 measured passes. One-shot entries are median wall times reported by five fresh processes including reading `.i` files, setup and writing objects. The worker limit was 24, capped at the number of input files. These timings exclude external preprocessing and linking.

| Project | Files | Warm Metal | Warm CPU | One-shot Metal | One-shot CPU |
|---|---:|---:|---:|---:|---:|
| zlib 1.3.1 | 15 | 1.10 ms | 0.76 ms | 33.8 ms | 12.4 ms |
| Lua 5.4.7 | 33 | 1.73 ms | 1.67 ms | 46.2 ms | 26.5 ms |
| SQLite 3.47.2 | 2 | 12.94 ms | 20.12 ms | 41.4 ms | 28.1 ms |

For these projects use the file lists and project defines in `scripts/bench.py`, with the GCC preprocessing command above. SQLite used `sqlite3.c` and `shell.c`, Lua excluded `luac.c`, and zlib used all 15 top-level C files. The Mac objects were linked and smoke-tested on Linux. The CPU path is useful for small inputs and one-shot invocations.
