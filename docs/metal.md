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

For repeated builds, use the client. The first request launches its sibling `gpucc` in the background.

```sh
build/metal/gpucc-client --check build/answer.c -o build/answer.o
build/metal/gpucc-client build/answer.c -o build/answer.o
build/metal/gpucc-client --daemon-stop
```

The daemon keeps its workers, compiler scratch, Metal pipelines and shared buffers alive. It rereads inputs on every request. Larger batches can grow the buffers, which retain their capacity until shutdown. Stop the daemon before switching builds or changing the preprocessor environment. It uses the server's environment and each client's working directory. Requests run serially, with parallel workers inside each batch.

The default socket is `/tmp/gpucc_metal_<uid>.sock`. Only the same user can connect. Set `GPUCC_DAEMON_SOCK` to a private absolute path to isolate a build. To run in the foreground for diagnostics, use `build/metal/gpucc --daemon` with that same environment variable. If a crash leaves a stale socket, check that the daemon has exited before removing the socket.

## Compiler options

* `--metal` is the macOS default. `--host-codegen` retains Metal lexing and indexing and uses the direct CPU emitter. `--cpu` uses the scalar lexer, host indexing and direct emitter. Use `-j N` to limit the number of CPU workers.
* Use `.i` files for preprocessed C with comments removed and lines spliced, as produced by normal `-E` or `-E -P`. Preserve the file extension. Avoid `-C` and `-CC`.
* For `.c`, the driver invokes Clang for preprocessing only, targeting Linux x86-64. It suppresses GCC/Clang feature probes for unsupported extensions. Use `-I` and `-D` for local headers and defines. macOS doesn't ship Linux system headers. For glibc projects, preprocess on Linux.
* With multiple files, use distinct basenames. Objects go to the current directory. `-o` works on a single input. Keep batches below 1 GiB of source. The worst-case token buffers use considerably more memory than the input.
* `--lex-only` stops before matching delimiters. `--index-only` includes matching parentheses, brackets and braces. The default produces ELF objects.
* `--check` compares token counts, kinds, offsets, lengths, flags, meaningful values and any delimiter links against the scalar reference on the first pass. With Metal lowering it also checks every ELF byte against the direct emitter. Shared bugs can pass both checks.
* `--bench N` runs one warmup and N measured passes over resident input, without writing objects. `--copies N` replicates inputs for synthetic benchmarks only.

For example, to run the C99 suite through the Mac, first generate this file in the repository root on Linux.

```sh
gcc -E -P -std=gnu99 -U__GNUC__ -U__has_extension -Iinclude tests/c99_torture.c > c99.i
```

Compile on macOS with `build/metal/gpucc --check c99.i -o c99.o`. On Linux, run `cc -no-pie c99.o -lm -o c99 && ./c99`. The undefines keep glibc binary128 declarations and unsupported atomic builtins out of the preprocessed input.

## What runs where

The Metal kernels compute quote and line-marker state over 32-byte tiles. A hierarchical SIMD scan propagates state across long lines. Each tile tokenizes from its first safe boundary through the next occupied tile's boundary. The scanner and keyword classifier come from `gpu_lexer.cuh`. A second prefix scan assigns output slots. The final kernel compacts tokens and computes identifier hashes in shared Metal buffers.

Metal matches delimiters in 64-token blocks. Each merge combines up to eight adjacent spans and pairs outstanding opens and closes without crossing translation unit boundaries. Host workers handle literal conversion, including double-precision parsing, and run the shared declaration pass and Arch A instruction selection.

For GPU code generation the host records typed IR for all functions. The GPU runs the shared x86-64 encoder over individual instructions. Two exclusive prefix sums assign byte and relocation offsets. A final kernel compacts the output, fixes jump displacements and adjusts relocation records. The host aligns functions, handles data and symbols, and writes the ELF files.

The Metal path does not include the CUDA preprocessor, Arch D optimizer, assembler, custom ELF sections, symbol aliases or linker. The flags `-mcmodel=kernel -mno-sse -funsigned-char` pass through to the shared emitter. A complete Linux kernel build still requires support for assembly and section annotations.

## Measuring performance

```sh
# Resident input, sum of per-batch medians
python3 scripts/bench_metal.py path/to/linux-inputs --index --jobs 32 --samples 11
python3 scripts/bench_metal.py path/to/sqlite-inputs --objects --jobs 24 --samples 21

# Whole traversals including file I/O, process launches and IPC
python3 scripts/bench_metal.py path/to/linux-inputs --index --jobs 32 --requests 5
python3 scripts/bench_metal.py path/to/sqlite-inputs --objects --jobs 24 --requests 11
```

The script groups real `.i` inputs into batches of about 128 MiB. Without a stage option it measures lexing. With `--requests` it starts a private daemon, warms both backends and checks the Metal results before timing. It alternates the traversal order and stops the daemon on exit. Standalone runs start one compiler process per batch. Daemon runs start one client process per batch. Both read files and, with `--objects`, write them. These measurements exclude preprocessing and linking.

The driver reports `front_ms` through literal conversion and the selected indexing stage, `total_ms` through the last requested stage, and `gpu_ms` for GPU commands including `lower_ms` for x86 lowering. These are separate medians. `setup_ms` covers preparation and input reads. `wall_ms` covers the whole request inside the compiler including any verification, repetitions and writes. `metal_allocs` counts explicit Metal buffer allocations in the request. `gpu_functions` counts functions lowered on Metal.

### M3 Ultra measurements

One M3 Ultra with 80 GPU cores, 32 CPU cores and 512 GB of unified memory, running macOS 26.6.1. All times are milliseconds. CPU means gpucc's host backend on the same Mac.

The Linux 6.12.6 x86-64 SMP build used GCC 14 and `KCFLAGS=-save-temps=obj`. I collected the 981 preprocessed C files that had corresponding sources and objects. Across 18 batches, all 505,690,446 tokens (including file terminators) and delimiter links matched the CPU reference. The 2,370,416,322-byte kernel workload **ends at indexing**. The application workloads go through object generation.

| End-to-end workload | Files | Metal standalone | Metal daemon | Metal daemon with host codegen | CPU standalone | CPU daemon |
|---|---:|---:|---:|---:|---:|---:|
| Linux indexing | 981 | 2859.87 | 407.39 | — | 3041.71 | 486.16 |
| Lua 5.4.7 | 33 | 63.97 | 9.27 | 8.11 | 34.71 | 7.44 |
| zlib 1.3.1 | 15 | 47.78 | 6.72 | 5.29 | 19.11 | 4.37 |
| SQLite 3.47.2 | 2 | 51.08 | 17.22 | 16.12 | 31.62 | 24.15 |

Each entry is the median of five whole traversals for Linux or eleven for each application. The worker limit was 32 for Linux and 24 for applications, capped at the number of files per batch. The warmed daemon allocated zero new Metal buffers in every timed traversal. For Linux, keeping Metal alive gave a 7.02× speedup over starting it for every batch. With both daemons warm, Metal was 1.19× faster than CPU.

| Resident inputs | Metal | Metal with host codegen | CPU |
|---|---:|---:|---:|
| Linux indexing | 269.57 | — | 389.01 |
| Lua | 2.11 | 1.65 | 1.80 |
| zlib | 1.73 | 1.11 | 0.95 |
| SQLite | 12.88 | 12.51 | 20.71 |

The resident table sums per-batch medians of 11 measured passes for Linux or 21 for applications. To repeat inside one daemon, pass `--compiler build/metal/gpucc-client` to the resident benchmark. To isolate the direct emitter, use `build/metal/gpucc-client --host-codegen --bench 21 -j 24 path/to/project/*.i`. Stop the daemon when finished.

The GPU generated code for all 4,351 functions in these applications and the ELF objects matched the direct emitter byte for byte. With the Metal front end held fixed, the direct CPU emitter was faster for all three applications. It avoids recording and staging IR and submitting an extra GPU command. The fastest measured path for SQLite used the Metal front end and CPU code generation. Lua and zlib favored the CPU daemon end to end.

For the application inputs, use the GCC preprocessing flags above with the following files and defines.

| Project | Sources | Additional flags |
|---|---|---|
| Lua | All `src/*.c` except `luac.c` | `-DLUA_USE_POSIX` |
| zlib | All 15 top-level C files | `-DHAVE_UNISTD_H -D_LARGEFILE64_SOURCE=1` |
| SQLite | `sqlite3.c` and `shell.c` | `-D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION` |

On Linux x86-64 the Mac-generated C99 suite passed 39/39, and the Lua, zlib and SQLite smoke tests passed. A two-vCPU QEMU boot used gpucc objects for `lib/union_find.c`, `lib/zstd/common/debug.c` and the userspace init program. GCC built the remaining kernel, including a boot-time check that exercised the gpucc union-find functions. Both that check and userspace init ran successfully.
