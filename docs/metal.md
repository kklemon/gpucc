# Experimental Apple Silicon backend

The macOS driver defaults to **Linux x86-64 ELF relocatable objects**. Link and execute those on Linux x86-64. An optional [ARM64 Darwin target](#native-arm64-objects) emits native Mach-O for a subset of C99 and GNU C. The [ARM64 Linux target](metal-arm64-linux.md) adds direct ELF output and an optional LLVM bridge for mixed Linux 6.12.6 kernel builds. The CUDA build stays independent.

## Quick start

Use Xcode with the Metal toolchain on an Apple GPU with 32-lane SIMD groups. If `xcrun metal --version` reports a missing toolchain, run `xcodebuild -downloadComponent MetalToolchain`.

```sh
make -j4 metal
make test-metal
echo 'int answer(void) { return 42; }' > build/answer.c
build/metal/gpucc --metal --check -c build/answer.c -o build/answer.o
file build/answer.o
```

The same make targets on Linux build and test the CPU path only. No CUDA SDK is needed. The Metal library is embedded in the macOS executable. Keep the generated `gpucc-include` directory beside it for [C99 generic math](#c99-and-sdk-compatibility).

For repeated builds, use the client. The first request launches its sibling `gpucc` in the background.

```sh
build/metal/gpucc-client --check build/answer.c -o build/answer.o
build/metal/gpucc-client build/answer.c -o build/answer.o
build/metal/gpucc-client --daemon-stop
```

The daemon keeps its workers, compiler scratch, Metal pipelines and shared buffers alive. It rereads inputs on every request. Larger batches can grow the buffers, which retain their capacity until shutdown. Stop the daemon before switching builds or changing the preprocessor environment. It uses the server's environment and each client's working directory. Requests run serially, with parallel workers inside each batch.

The default socket is `/tmp/gpucc_metal_<uid>.sock`. Only the same user can connect. Set `GPUCC_DAEMON_SOCK` to a private absolute path to isolate a build. To run in the foreground for diagnostics, use `build/metal/gpucc --daemon` with that same environment variable. If a crash leaves a stale socket, check that the daemon has exited before removing the socket.

## Compiler options

* `--metal` is the macOS default. `--host-codegen` retains Metal lexing and indexing and uses the host emitter. `--cpu` uses the scalar lexer, host indexing and the host emitter. Use `-j N` to limit the number of CPU workers.
* On Apple Silicon, `--target=arm64-darwin --arm-auto` enables [adaptive scheduling](#adaptive-arm64-scheduling). It keeps small requests on the CPU and learns which route is fastest for repeated large builds in the daemon. Use the default `--metal` [to measure full GPU parser coverage](#application-coverage).
* Use `.i` files for preprocessed C with comments removed and lines spliced, as produced by normal `-E` or `-E -P`. Preserve the file extension. Avoid `-C` and `-CC`.
* For `.c`, the driver defaults to Clang for preprocessing, targeting Linux x86-64. It suppresses feature probes for unsupported compiler builtins and SIMD intrinsics. Up to eight preprocessors run concurrently, bounded by `-j`. Use `-I` and `-D` for local headers and defines. macOS doesn't ship Linux system headers. For glibc projects, supply a Linux header tree or preprocess on Linux.
* Use `--native-pp` to preprocess raw C in process and reuse parsed headers in the daemon. Supply Linux include paths explicitly. See [Native preprocessing](#native-preprocessing) for coverage.
* Use `--kernel-manifest FILE` for a [configured Linux tree](#native-kernel-build). It selects native preprocessing, kernel code generation and directory-qualified object names. Set `--kernel-token-mib N` to adjust the daemon’s [header token cache](#reusing-header-tokens). For warm builds, the daemon can also retain [preprocessing plans](#reusing-preprocessing-plans) and [kernel compiler state](#reusing-kernel-compiler-state).
* With multiple explicit inputs, use distinct basenames. Objects go to the current directory. `-o` works on a single input. Keep batches below 1 GiB of source. The worst-case token buffers use considerably more memory than the input.
* `--emit-archive FILE.a` writes an [indexed static library](#indexed-archive-output) in place of loose objects for either target.
* `--pipeline-mib N` splits a large object build into batches within one request. See [Pipelined batches](#pipelined-batches) for memory and timing details.
* `--lex-only` stops before matching delimiters. `--index-only` includes matching parentheses, brackets and braces. The default produces ELF objects.
* `--check` compares token counts, kinds, offsets, lengths, flags, meaningful values and any delimiter links against the scalar reference on the first pass. With Metal lowering it also checks every ELF byte against host code generation. The first verified Metal pass reports `gpu_integer_ops` for the selected integer casts and binary expressions that survived folding. Shared bugs can pass both checks.
* `--bench N` runs one warmup and N measured passes over resident input, without writing objects. `--copies N` replicates inputs for synthetic benchmarks only.

For example, to run the C99 suite through the Mac, first generate this file in the repository root on Linux.

```sh
gcc -E -P -std=gnu99 -U__GNUC__ -U__has_extension -Iinclude tests/c99_torture.c > c99.i
```

Compile on macOS with `build/metal/gpucc --check c99.i -o c99.o`. On Linux, run `cc -no-pie c99.o -lm -o c99 && ./c99`. The undefines keep glibc binary128 declarations and unsupported atomic builtins out of the preprocessed input.

## Native ARM64 objects

Use `--target=arm64-darwin` on Apple Silicon to build a small native executable. gpucc parses and encodes the C functions. Clang handles the default preprocessing and invokes the macOS system linker.

```sh
mkdir -p build/arm
cd build/arm
echo 'int square(int x) { return x*x; }' > square.c
cat > main.c <<'EOF'
extern int square(int);
int sum(int n) {
    int s = 0;
    for (int i = 0; i <= n; ++i) {
        if (i == 2) continue;
        s += square(i);
    }
    return s;
}
int main(void) { return sum(4) != 26; }
EOF
../metal/gpucc --target=arm64-darwin --check square.c main.c -o example
./example
cd ../..
```

### Building and linking on macOS

For the Darwin target on macOS a named output such as `-o example` requests a linked executable. Use `--link` to default to `a.out`. With no output name or link request the driver keeps the usual loose-object behavior. Use `-c` to force object output regardless of the name, or use a name ending in `.o`. Linux can cross-compile Darwin objects and archives. Linking requires macOS.

Link requests accept C and assembly sources, objects, archives, dynamic libraries and SDK stubs. Use `-L`, `-l`, `-framework`, `-F`, `-pthread` and `-Wl,-dead_strip` for libraries and frameworks. For example, `gpucc --target=arm64-darwin main.c libmedia.a -framework CoreVideo -o demo`. Individual source files may share a basename when linking. The driver creates a private staging directory in the destination directory, passes only object files and link inputs to the linker driver, checks the executable header, and renames the result after a successful link. A failed build leaves an existing executable intact.

`link_ms` measures the Clang linker driver and system linker. `link_inputs` counts existing file inputs to the link, excluded from source, function and token counters. An object-only link uses zero Metal submissions. The Lua test builds each executable from 33 C sources in one request. Metal parsed all 1,136 functions in the interpreter and 1,143 in the bytecode compiler. The FFmpeg round trip builds its driver and links seven archives and three macOS frameworks in one request.

### Application coverage

Use `tests/metal_arm64_workloads.py` on Apple Silicon with one or more **trusted local source trees**. It runs the application tests with both preprocessors, checks the emitted code against Clang and reports the GPU work in the primary build of each application. Use `--pp native` or `--pp clang` to run one mode. The compiler and all dependencies must already be installed. The script does not download source.

```sh
python3 tests/metal_arm64_workloads.py build/metal/gpucc \
    --zlib /path/to/zlib-1.3.1 --lua /path/to/lua-5.4.7 \
    --sqlite /path/to/sqlite-amalgamation-3470200 \
    --zstd /path/to/zstd-1.5.6 --mbedtls /path/to/mbedtls-2.28.9 \
    --png /path/to/libpng-1.6.57 --jpeg /path/to/libjpeg-turbo-3.1.1 \
    --ffmpeg /path/to/ffmpeg-7.1 --report build/arm64-coverage.json
```

The JPEG check needs CMake. For FFmpeg, first follow [the AArch64 build with ffmpeg and ffprobe](#ffmpeg-and-ffprobe-executables). Each requested application must pass its execution checks. For every primary build the script requires matching GPU and total counts for function definitions, definition tokens and file-scope declaration shapes, plus one GPU-serialized object per C input. It writes the counts and object byte totals to JSON only after the selected tests pass. Several applications also run separate hybrid checks that deliberately assign some functions to the CPU. These checks, secondary compiles, standalone test harnesses and reference builds are excluded from primary counts.

GPU function coverage describes parsing and instruction generation for emitted C definitions. Declaration coverage describes finding their boundaries and kinds. Type resolution, layout, constant expression evaluation, packaging archives, disk writes and linking still involve host work. The [Mach-O writer](#mach-o-serialization) reports complete object counts and bytes separately. The two token counts overlap and should be read separately. Standalone assembly sources appear in `external_assembly_files`.

At `4ff2c3c` the M3 Ultra (macOS 26.6.1, Apple Clang 21.0.0) passed all eight applications in both modes. Metal parsed every emitted C definition in the primary builds, with 2,651,595 of 2,651,595 declaration shapes from native preprocessing and 2,651,577 of 2,651,577 from Clang. Metal wrote all 2,356 C objects in each mode, totaling 80,888,632 bytes with native preprocessing and 80,950,544 bytes with Clang. The FFmpeg build also used 51 standalone assembly files. Both preprocessors now emit 23 fewer local functions in zstd than at `c466e12`. A comparison of the Mach-O symbols found 10 fewer copies of `ZSTD_hashPtrSalted`, seven of `ZSTD_hashPtr` and six of `ZSTD_wildcopy`. The exported function names, C input counts and declaration counts are unchanged.

| Primary build | C inputs | GPU functions | Definition tokens, native | Definition tokens, Clang |
| --- | ---: | ---: | ---: | ---: |
| zlib | 15 | 194 | 57,116 | 57,601 |
| Lua | 34 | 1,171 | 217,226 | 217,759 |
| SQLite | 2 | 3,120 | 704,568 | 710,402 |
| zstd with NEON | 32 | 5,554 | 449,255 | 449,936 |
| Mbed TLS | 96 | 2,954 | 491,712 | 497,357 |
| libpng | 23 | 987 | 268,864 | 270,323 |
| libjpeg-turbo | 219 | 3,251 | 1,016,898 | 1,030,980 |
| FFmpeg | 1,935 | 151,822 | 14,319,308 | 14,357,476 |
| **Total per mode** | **2,356** | **169,053** | **17,524,947** | **17,591,834** |

The table counts a source again when its compilation flags change, including different JPEG sample widths. Keep source paths identical when comparing object bytes. Building the same SQLite sources in a second directory added 824 bytes to the native-preprocessor objects. Repeating the build from the original path reproduced the previous sizes. The Lua and SQLite counts include the command-line tools. The zlib and Mbed TLS counts cover the libraries. libpng includes five test programs. The JPEG and FFmpeg counts include their tools. JPEG uses the upstream checksums for separate multiply and add operations, matching the code generated by gpucc. See the [timing comparison](#arm64-measurements) for the cost of running the entire statement parser on Metal.

### C99 and SDK compatibility

Use `-std=c99` to select the ISO C99 preprocessor dialect, including `__STRICT_ANSI__`. The default remains `-std=gnu99`. This switch controls which declarations the headers expose. The parser still accepts some GNU extensions. When relocating the macOS executable, copy its sibling `gpucc-include` directory too. It contains gpucc's `tgmath.h`, which uses unevaluated generic selections to dispatch to real and complex system math functions. Project `-I` directories take priority. Darwin arm64 maps long double to the double representation in this backend. A separately preprocessed `.i` that already contains Clang’s overloaded math helpers requires preprocessing the original source again with the gpucc header.

```sh
python3 tests/metal_arm64_compat.py build/metal/gpucc
build/metal/gpucc --target=arm64-darwin -std=c99 --native-pp --check tests/c99_torture.c -lm -o build/metal/c99
build/metal/c99
```

On the M3 Ultra both preprocessing paths passed all 39 project C99 checks. The compatibility suite compiles one translation unit per header and checks the GPU object against the scalar writer. It covered all 24 C99 headers in C99 mode and 42 further system and framework headers in GNU17 mode. These header tests exercise inclusion and emitted helpers. They do not exercise every declaration.

Thirteen executable fixtures also matched independent Apple Clang builds per mode. They cover scoped typedefs and callbacks, multidimensional array designators, runtime matrix dimensions, complex arithmetic, libc and variadic calls, generic real and complex math, CoreFoundation strings, CoreGraphics geometry, Mach time, stat, pthreads, dispatch semaphores, Accelerate vector addition and dot products, CoreVideo clock queries, CoreMedia time arithmetic and log object creation and type queries. The generic math sweep compares 224 result sizes and values at six decimal places across all 60 macros against Apple’s header. The matrix case checks 2,247 shapes, including the saved row stride after a bound changes. Linux runs the three freestanding compiler fixtures as cross-compilation tests.

For an independent execution check, use the pinned [c-testsuite](https://github.com/c-testsuite/c-testsuite/tree/5c7275656d751de0e68b2d340a95b5681858ed07) inputs on Apple Silicon. This separate test compiles and runs third-party C programs. Use a trusted checkout.

```sh
git clone --no-checkout https://github.com/c-testsuite/c-testsuite.git build/c-testsuite
git -C build/c-testsuite checkout 5c7275656d751de0e68b2d340a95b5681858ed07 -- tests/single-exec
python3 tests/metal_arm64_corpus.py build/metal/gpucc build/c-testsuite --report build/corpus.json
```

The runner verifies the content digest of all 220 sources, tags and expected outputs before execution. It runs Apple Clang first, then a checked Metal compilation with each preprocessor. Apple Clang links each object independently. Each program must exit successfully and reproduce the expected bytes. A reference failure fails the run and is reported separately. Use repeated `--case 00019` options to isolate cases or `--pp native` to select one path. The suite includes GNU extensions. Its 174 C89, 43 C99 and one untagged case use `-std=c99`, and the two C11 cases use `-std=gnu11`. These tests measure compatibility with these particular inputs, without certifying full standards conformance.

Apple Clang passed all 220 programs on the M3 Ultra. At `8c7efd8`, the Metal path passed 203 with native preprocessing and 206 with Clang preprocessing. At `4ff2c3c`, both passed 218, including all 43 cases tagged C99 and both tagged C11. Each mode emitted 218 GPU-written Mach-O objects and parsed all 464 functions in the passing cases. The compiler accepts ignored Darwin attributes on function pointer casts (00210). It also supports direct jumps between items in the same GNU statement expression (00213). It rejects jumps across an expression boundary, where spills or arguments could still be pending. Two inputs still failed at compile time. They exercise GNU empty records with extended aggregate initialization (00216) and qualified C11 generic selections (00219). The runner exits nonzero for these failures. The suite also caught a missing stack slot for a hidden return pointer when a function returned a large struct and needed no other local storage.

The parser accepts old-style definitions with a separate declaration list for scalar, pointer and adjusted one-dimensional array parameters. It applies default argument promotions at the ABI boundary. An unprototyped call uses the ordinary register banks on Darwin. The mixed Clang/gpucc test exercises reordered declarations, narrow integer and float promotions, both register banks, stack arguments and callbacks.

Local matrices and adjusted matrix parameters support a runtime column count calculated from earlier integer parameters or local variables using side-effect-free arithmetic. Each variable-length typedef in a declaration saves its own size. The 2,247-shape test changes the bound after the declaration and verifies indexing, pointer arithmetic and both forms of `sizeof`. More than one runtime inner dimension, calls and side effects in inner bounds, and saved pointer stride slots beyond the first 32 KiB of the frame remain unsupported.

Use `-Fdir` to add a framework root for Darwin compilation and linking. The native preprocessor searches the enclosing framework hierarchy for subframeworks, including in `__has_include` probes. A child found under one umbrella is never reused by name under another. On this SDK, Apple Clang rejected `Metal/Metal.h` as C because its imports require Objective-C. The C11 headers `threads.h` and `uchar.h` were absent. These three headers are outside the 66 C inclusion tests.

The log fixture compares the bytes produced by `__builtin_os_log_format_buffer_size` and `__builtin_os_log_format` with Clang without emitting a log message. Support covers literal formats with escaped percent signs and up to five integer fields (`d i o u x X`, optional `l`, `ll` or `z` and public or private annotations). String, object and floating conversions and the full SDK logging macros remain unsupported. The compiler also lacks general Clang overload resolution, Objective-C and Blocks. Transparent union arguments support pointer members with a common 8-byte representation.

### Mach-O serialization

On macOS the Darwin target uses Metal by default to write the Mach-O header, load commands, sections, nlist entries, names, relocations and payloads. One submission per batch clears padding and dispatches tiles across the files. The shader reads both instruction buffers directly. Initial data, file-scope assembler fragments and functions assigned to CPU workers arrive through a separate byte pool. The host resolves symbols and layout, assigns file offsets and symbol partitions, validates relocation sites, and publishes the finished images to disk, an archive or the linker. Standalone assembly still uses Clang's assembler.

Use `--host-macho` to run the scalar writer with the Metal parser. `--host-codegen` and `--cpu` also use that writer. In the normal Metal path `--check` generates a scalar image from the same layout plan and compares every byte before publication, in addition to the independent instruction and relocation checks. `gpu_macho_objects` and `gpu_macho_bytes` count complete GPU-serialized C objects. `macho_ms` includes planning, serialization, synchronization and returning the bytes to the driver. `write_ms` measures publication.

### Supported C subset

* The native path uses Darwin LP64. It accepts signed and unsigned integer types through `long long`, `_Bool`, `_Float16`, `float`, `double`, Darwin `long double`, pointers, file-scope scalar typedefs, fixed-size arrays, local variable-length arrays and `void` functions. It supports casts, `sizeof`, pointer arithmetic, indexing and character constants.
* Explicit `auto` and `register` local declarations use ordinary automatic storage. The GNU spellings `_Float32`, `_Float64`, `_Float32x` and `_Float64x` follow gpucc's aliases for `float`, `double`, `double` and `long double`, respectively. The corresponding literal suffixes follow the same mapping. Darwin gives `long double` 64 bits, so the last alias has no extra precision. Apple Clang lacks those keywords on this target. A Clang caller using the corresponding ABI types checks scalar arguments, homogeneous aggregates and results over 16,385 inputs.
* Darwin literals include ordinary and `u8` UTF-8 strings, `u` UTF-16, `U` UTF-32 and signed 32-bit `L` wide strings. Concatenation selects the encoding before conversion. Array bounds, pointer offsets and terminators count code units. Universal character names encode Unicode scalars and numeric escapes encode individual units. Character constants support wide prefixes and ordinary multicharacter codes up to four bytes. With both preprocessors on the M3 Ultra, all six test functions (328 definition tokens) ran through Metal and matched Apple Clang across 512 scalars, embedded zeros, surrogate pairs, nested arrays and exact fits. A separate SDK program exercised `wcslen`, `wcscpy`, `swprintf`, `towupper` and `wcscmp` with 49/49 functions parsed on Metal.
* Signed and unsigned `__int128` values, including GNU `mode(TI)` typedefs, use pairs of 64-bit integer registers, including pairs beginning at odd register numbers, or 16-byte-aligned stack storage. Metal generates add, subtract, multiply, bitwise operations, shifts, comparisons and a restoring division loop for quotient and remainder. Conversion to and from `float` and `double` uses the Darwin compiler runtime. Static initializers and assertions evaluate integer constant expressions at up to 128 bits. Results use fixed-frame temporaries. Checked addition, subtraction and multiplication support mixed signedness across 8- to 128-bit destinations. The wide path computes four words and tests whether narrowing discards significant bits. A Clang caller checked the stored value and overflow flag for 312 functions on 4,096 pairs of inputs each.
* C99 `float _Complex`, `double _Complex` and Darwin `long double _Complex` use a pair of floating components. The parser handles imaginary floating literals, the SDK's `I` and `CMPLX` macros, GNU real and imaginary component access, conjugation, arithmetic, equality, truth tests, scalar conversions and constant initializers. The emitter uses paired floating registers for arguments and returns, and the Darwin compiler runtime for complex products and division. Integer complex extensions remain unsupported.
* Functions can have internal or external linkage. Direct calls can reference an earlier definition, the current function or a prototype. Mixed integer and FP arguments use independent register banks. The caller packs overflow parameters at their natural alignment and passes unnamed arguments on the stack in eight-byte slots. Variadic functions can use the `__builtin_va_*` operations on a local `__builtin_va_list`. Function and function pointer typedefs support indirect calls, callback parameters and tables of function addresses.
* Naturally aligned integer and pointer atomics include GNU loads, stores, exchange, compare-and-swap, test-and-set, clear, fences and fetch operations (add, subtract, AND, OR, XOR, NAND). Use constant memory orders and a literal weak flag. The parser also accepts the corresponding legacy `__sync` operations. C11 `_Atomic` integers and pointers support the Darwin `<stdatomic.h>` load, store, init, fetch, exchange and compare-exchange macros with literal or enum orders. Implicit reads and assignments use acquire loads and release stores. Increment, decrement, add, subtract and bitwise compound assignments use sequentially consistent atomic operations. C11 pointer arithmetic scales by element size, including pointers to records. GNU atomic pointer operations use byte offsets. Atomic record values, atomic function pointers and multiplication assignments remain unsupported. The compact type encoding allows eight pointer levels on ordinary records, seven on atomic integers and up to four scalar pointer levels inside `_Atomic`. Apple Silicon LSE instructions handle read-modify-write operations. NAND uses an exclusive load/store retry loop.
* C11, GNU and legacy atomic operations on signed and unsigned 128-bit integers require 16-byte alignment. The Apple Silicon path uses paired transfers with barriers for ordered access, and CASP for compare-exchange and retry loops. The compiler recognizes constant native widths in `atomic_is_lock_free` and calls Darwin's runtime for variable widths. On the M3 Ultra, both preprocessors put all 21 functions (612 definition tokens) on Metal. A Clang harness compared 4,096 input sets and ran eight threads performing 400,000 mixed Clang/gpucc updates, checking the two counter halves and testing for torn reads. Two more functions exercise the SDK macros and compare runtime widths 0 through 32.
* GNU statement expressions support nested local scopes, scalar and record declarations, `__auto_type`, `__typeof__`, conditionals, `for`, `do` and `while` loops, braced `switch` statements, `break` and `continue` within the expression. They use the existing parser stacks. A Clang comparison covers eight functions on 2,049 inputs each, including discarded side effects, an unevaluated call, a record result, and nested calls with stack arguments. Declarations in this form have one declarator. A loop header can contain another statement expression. The parser rejects control transfers out of the expression.
* Expressions include arithmetic, bitwise operations, shifts, comparisons, short-circuit logic, conditional expressions, prefix and postfix increment and decrement, assignments, compound assignments, 32-bit and 64-bit rotates, the three `__builtin_bswap` widths and `__func__`. The statement parser also handles `_Generic`, `__auto_type`, constant and type queries, `__builtin_choose_expr`, bit counts, memory builtins and checked integer add, subtract and multiply. Use `-funsigned-char` to make plain char unsigned.
* Builtins include floating-point absolute value and infinity, dynamic stack allocation, cache prefetch, frame and return addresses at depth zero, return-address extraction and terminating trap or unreachable statements. Dynamic allocations retain 16-byte stack alignment. GNU `__typeof__` accepts local scalar and record expressions without evaluating them. Type queries include constant and single variable array dimensions, `_Alignof` and GNU expression alignment. File and block scopes support `_Static_assert` with integer constant expressions and `_Alignas` on objects. Fixed locals and variable-length arrays of scalars or records support power-of-two alignment up to 1 MiB through C11 `_Alignas`, GNU `aligned` attributes and typedefs.
* Statements include scoped declarations, function calls, `if`/`else`, `for`, `while`, `do`/`while`, `break`, `continue`, labels and `goto`, `switch` statements with braced, labeled or `do` bodies and constant integer or character cases, GNU case ranges, block-scope extern objects, static locals and explicit returns. GNU computed goto supports function-local static tables of label addresses. Direct jumps can leave nested variable-length array scopes and restore the stack. The parser rejects jumps into a VLA scope and functions combining computed goto with VLAs. A Clang comparison covers 511 array lengths and 12,000 repeated forward and backward jumps with 4,096-element arrays, including aligned 12-byte records. Reaching the end of `int main` returns zero. Other non-void functions must return on every reachable path. A constant true loop without a break can terminate control flow.
* Named structs and unions can contain scalars, fixed arrays, nested records, anonymous struct and union members, flexible trailing arrays, function pointers and integer bitfields. Record layout honors `#pragma pack`, trailing GNU `packed` tags, aligned fields and forward tag declarations. A single typedef can name a record, pointers to that record and fixed arrays of the same record. The parser supports grouped function typedefs, arrays of pointers to fixed rows, member access, chained field designators, sparse local arrays and scalar, one-dimensional array and record compound literals. Matrix parameters and arrays of pointers to rows preserve their inner dimensions. Pointers to incomplete rows allow access through the dereferenced array. Darwin block fields have pointer layout only. Calling a block is unsupported. Small values travel in integer registers. Homogeneous floating-point aggregates use up to four FP registers. Large non-homogeneous records use caller-owned copies and an indirect return address in `x8`. If the remaining registers cannot hold an entire record, the caller places it on the stack. Variadic record parameters use stack slots rounded to eight bytes or a pointer to a caller-owned copy. The parser supports up to 1,024 layouts per translation unit, each with up to 384 fields and a maximum size of 128 MiB. Local multidimensional arrays accept both flat and nested initializers. Chained assignments spill addresses and compound operands across calls and dynamic stack allocation. A Clang caller checks pointer arithmetic and member access on 16,777,224-byte records.
* File-scope objects support extern declarations, static and thread-local storage, integer enumerators, scalar and aggregate initializers, multidimensional arrays and relocatable addresses of earlier objects and functions. An object initializer can refer to the object itself. The Mach-O writer emits text, constants, data, zero-fill storage, local and public symbols, imports, and branch, page, GOT and pointer relocations. It supports regular custom sections (a single name or `segment,section`), aligned objects and functions, weak definitions, hidden visibility (including nested GCC visibility scopes), retained symbols and function aliases. File-scope array compound literals and addressed scalar and record literals use distinct anonymous objects and can contain relocations. Static initializers can use mixed floating-point and integer constant expressions, nested field designators, addresses of nested members, array ranges and sizes of previously defined objects.
* Zero-argument `void` functions accept GNU `constructor` and `destructor` attributes with optional integer priorities from 0 through 65,535. The writer emits a Darwin `__DATA,__mod_init_func` table ordered by priority within the translation unit. For shutdown it generates local ARM64 stubs in `__TEXT,__StaticInit` that register each destructor with `__cxa_atexit` and the image's `__dso_handle`. The stubs are linker support code and do not count as parsed C functions. Eleven functions (149 definition tokens) ran through Metal with each preprocessor. The startup, `atexit`, shutdown and library unload traces matched Apple Clang for dead-stripped executables, archive members and dynamically loaded libraries.
* Both `_Thread_local` and `__thread` use Darwin thread-local variable descriptors. The writer emits initialized and zero-fill templates, descriptor and bootstrap relocations, and TLV page references. Block-scope thread locals require static storage. Tests link the same objects directly and through an archive and check thread isolation against Clang on twelve worker threads and the initial thread.
* Vector typedefs accept `neon_vector_type(lanes)`, `ext_vector_type(lanes)` or `vector_size(bytes)` attributes on 8-byte and 16-byte vectors. Operators include arithmetic, integer bitwise operations and shifts, scalar broadcasts, signed comparison masks and equal-size vector casts. The emitter uses Advanced SIMD where possible and scalar lane loops for integer division, remainder and 64-bit multiplication. Darwin calls use SIMD registers for vectors and homogeneous groups of up to four vectors.
* Add `-Isrc/metal/include` for the opt-in `arm_neon.h` subset. The compiler resolves ACLE signatures on first use. This saved 867,785 declarations per FFmpeg CLI build compared with expanding prototypes in every module. The header covers 64-bit and 128-bit vectors of signed and unsigned 8/16/32/64-bit integers and 16/32/64-bit floating point. Operations include one- to four-vector loads and stores, lane access, duplication, bitwise selection, low and high halves, concatenation, reinterpretation, comparisons, arithmetic, halving, saturation, immediate shifts, widening and narrowing, shift insertion and extraction. The emitter distinguishes consecutive vector lists from interleaved loads and stores. It also handles table lookups, ZIP, UZP, TRN, integer reductions, variable shifts, saturating narrow shifts and widening multiply-accumulate with vector, scalar or indexed operands. Shift immediates and lane indices must be constant. The host folds compound constant expressions. Metal checks the range for the chosen vector shape. Vector temporaries share frame space across full expressions, while compound literals retain their enclosing block lifetime. The full Apple header remains unsupported.
* `tests/metal_arm64_neon.py` exercises the 22 vector shapes against Clang with Apple's independent header. On the M3 Ultra each preprocessor gave 22/22 functions and 43,580 definition tokens on Metal. Across 512 input sets, all 18,923,520 bytes of output buffers matched, including untouched space around lane stores. A separate signed halfword comparison covers 4,096 inputs.
* Metal streams GNU inline assembly templates one line at a time with a 384-byte line limit and up to 24 operands, including at most 16 distinct registers. Operands may reference local integers, pointers, scalar members reached through a pointer, global arrays, memory or immediate expressions including `__builtin_offsetof`. Templates can use named and numbered operands, matching input constraints, early clobber outputs, `%w`, `%x`, `%c`, and `memory` and `cc` clobbers. Fixed scratch registers `x0` through `x7` require a clobber and a write before their first read. Supported instructions include carry and borrow chains, high products, bitwise operations, shifts, rotates, bit reversal, CRC32, loads and stores with immediate, register and positive post-index offsets, byte and halfword memory operations, conditional selection and inversion, numeric local labels with conditional branches, barriers and reads of the virtual counter and frequency. Separate instructions with newlines. Darwin treats a semicolon as a line comment. Unrecognized instructions or constraints fail compilation.
* ARM64 GNU `asm goto` accepts named and numbered C labels. Conditional, zero-test and bit-test branches write back outputs on taken and fallthrough paths. The emitter shares ordinary C jump fixups and stack restoration across variable-length array scopes. Flag outputs such as `=@cceq` and `=@cccs` use `cset` after flag-setting instructions. The eight functions in `tests/arm64_asm_torture.c` cover all 14 integer conditions, arithmetic flags, numeric and named labels, read/write operands, backward branches and jumps out of 16 KiB dynamic scopes. With both preprocessors, Metal parsed all eight functions (610 definition tokens). Apple Clang cross-checks passed on 65,536 input pairs plus countdown loops and 4,096 successive dynamic allocations.
* File-scope assembly uses Clang's integrated assembler once per translation unit. The host merges the resulting Mach-O sections, symbols and relocations with the generated C code. Use Darwin names including the leading underscore for C symbols. The merger accepts regular sections and `__DATA,__bss`, branch, page, GOT and absolute pointer relocations. Other section types and relocation kinds are unsupported. `asm_external_tus` counts these invocations. Assembly labels are excluded from `gpu_parsed`.
* A Darwin object or archive request can mix `.c`, `.i`, `.s` and `.S` inputs, for example `gpucc --target=arm64-darwin --check --emit-archive libmedia.a dispatch.c filter.S copy.s`. Standalone assembly uses Clang's integrated assembler. Uppercase `.S` uses Clang preprocessing with `-I` and `-D` even with `--native-pp`. The driver checks the ARM64 Mach-O header, preserves archive member order and waits for every input to build before publishing. `units` and `asm_external_tus` include these inputs. `asm_inputs` and `asm_ms` report the standalone count and elapsed time. C bytes, tokens, functions and declaration counters exclude assembly. An assembly-only request makes no Metal submissions. The independent checks in `--check` cover C.
* Use `.c` with Clang preprocessing for macOS 11 or directive-free `.i` files from `-E -P`. Add `--native-pp` for [in-process Darwin preprocessing](#in-process-preprocessing-on-darwin). Kernel mode targets Linux only. For an indexed Darwin library, use `--emit-archive libname.a`. Scalar declarations from SDK headers can be used, including checked formatting calls. The parser leaves unsupported type declarations unresolved. General aggregate declarations, arbitrary declarators and the full SDK remain outside the native subset. The driver has no Clang code generation fallback.

### Execution and limits

The Metal declaration pass runs in the same submission as lexing and delimiter matching. It parses candidate declaration starts in parallel, skipping matched lists, tags and initializers. It finds body boundaries and distinguishes typedefs, tagged declarations, initialized objects, prototypes and grouped function pointer objects. Adjacent tokens cannot both be valid starts, so one word per token pair fits in the lexer's tile scratch. The host follows the file-scope chain, processes attributes and pragmas, resolves symbols, record layouts and call signatures, decodes static initializers, evaluates constant queries and case constants and converts floating literals to IEEE bit patterns. Metal parses function bodies and emits integer and floating-point instructions. The GPU needs no double-precision arithmetic to encode CPU FP64 instructions. Short single-return integer expressions and simple tail calls use the compact kernel. Other functions use a statement parser with explicit operator and control stacks. The [type and expression passes](#hierarchical-expressions-and-parallel-type-resolution) share the same submission as the function kernels after lexing and indexing. The Metal writer serializes the objects using the [Darwin load command layout](https://github.com/apple-oss-distributions/xnu/blob/main/EXTERNAL_HEADERS/mach-o/loader.h).

| Limit | Compact | Statement |
| --- | ---: | ---: |
| Input tokens per function | 48 | 131,072 |
| Instructions per function | 96 | 32 + 3 per input token + 3 per thread-local reference + 8 per binding for functions with calls, with extra space for 128-bit arithmetic |
| Named scalar parameters | 8 | 32 |
| Call and data relocation sites | 1 tail call | Sized per function |

When 128-bit integer or complex arithmetic is enabled, the statement parser reserves 64 words plus 10 per token and 3 per thread-local reference. In either mode, the instruction limit is 262,143 words for conditional branch reach. Both kernels keep up to eight expression values in registers. The statement parser can spill left operands of nested arithmetic and subscript expressions to the stack. The compact path allows 24 pending operators and the statement path allows 48. The statement parser stages up to 128 arguments across nested calls, allows 256 simultaneously scoped parameters and locals, and supports 48 nested blocks or control statements including the function body. A function can use 128 labels and 512 simultaneous switch endpoints. Each nontrivial GNU case range uses two slots. Metal compares the unsigned difference from the lower bound against the inclusive span. Four functions (295 definition tokens) matched Clang on 114,688 inputs, including nested switches and signed and unsigned limits. A translation unit can use 512 callback signatures. The fixed frame is limited to 1 MiB. Large frames touch each intervening 16 KiB stack page. A Clang cross-link test checks a 720,000-byte local array, staged arguments and a call with an incoming stack parameter. For over-aligned storage, the emitter rounds the base down before probing and keeps incoming stack arguments relative to the original frame pointer. A Clang caller varies the stack position 127 times, checks a 64 KiB-aligned fixed array and two dynamic arrays, and verifies the indirect result. A batch may contain up to 1,048,576 definitions, including at most 131,072 statement functions.

`gpu_parsed` counts functions processed on Metal. `arm_flow` counts functions routed to the statement parser on either backend. `--host-codegen` runs both parsers on CPU workers after Metal tokenization. `--cpu` also moves tokenization to the CPU and works on Linux. `--check` compares Metal tokens, names, instruction words and relocation sites against the scalar paths. On Apple Silicon, `make test-metal` additionally links and executes the objects against independently compiled Clang references.

The `arm_declarations` counter includes file-scope declarations and function definitions consumed from that chain, excluding empty statements, pragmas, standalone assertions and file-scope assembly. `gpu_declarations` counts shapes taken from Metal, including in hybrid mode. `gpu_declaration_tokens` measures their spans up to the opening function brace or through the terminating semicolon. These spans include skipped parameter lists and record bodies. Function signatures overlap `definition_tokens`. Do not sum the two counts. With `--check` the host independently skips storage modifiers and recomputes every consumed shape.

At `d3abb03` the unmodified `tests/c99_torture.c` built and passed all 39 checks on the M3 Ultra. Metal parsed all 20 emitted functions including the SDK helpers. The suite also links gpucc objects with Clang callers and callees to check ABI details independently. A second fixture checks 1,025 inputs with both argument register banks exhausted. It covers nested homogeneous arrays and unions, callbacks that return large structs, and typed and variadic records crossing the Clang boundary in both directions.

A C11 test links the generated code to a Clang driver and checks ordinary atomic integer expressions, SDK macros, and eight threads each performing 25,000 updates. The M3 Ultra passed with both preprocessors. Another Clang driver checks 127 signed pointer displacements, compare-exchange and nested pointer types. Eight threads reserve 65,536 distinct 12-byte records through the SDK’s atomic fetch-add macro.

The vector operator test runs 22 Metal-parsed functions covering 8-byte and 16-byte vectors of signed and unsigned integers, half, float and double. For 512 input sets per function it compares every byte, including masks and signed zeros, with separately compiled Clang functions using `-O1 -fwrapv -ffp-contract=off`. All 258,560 vector results matched on the M3 Ultra.

The complex arithmetic test runs 23 preprocessed functions and five functions using the Darwin SDK, including callbacks, a fifth complex argument passed on the stack, and variadic calls. It compares 4,097 inputs against Clang built with FP contraction disabled. Another 49 input pairs cover signed zeros, infinities and NaNs in construction, conjugation, truth tests and equality.

The eight-function `_Float16` test checks all 65,536 half-precision bit patterns against Apple Clang, including widening, comparisons, and finite round trips. It also checks arithmetic, homogeneous aggregates, stacked arguments, and Darwin's double promotion of variadic half arguments in both call directions. The GPU emits scalar half instructions directly. Use ordinary floating constants with conversion to `_Float16`.

A separate 29-function cross-link test covers 8,192 pairs of 128-bit values including the limits of each signedness, all valid shift counts, narrow operands, high products, conversions, register exhaustion and variadic calls. The Metal and CPU objects matched byte for byte and the results matched independent Apple Clang expressions.

At `0b52af4` the unmodified `tests/kernel_features_test.c` also passed on the M3 Ultra with `-funsigned-char`. Metal parsed all six functions. The object matched the CPU path byte for byte and had no relocation against the unreachable assertion. A separate link verified that a strong definition replaced a weak function. In the overflow test, Clang independently checked both the stored value and overflow flag for 96 combinations of signedness, operation and result type on 2,217 pairs of operands.

To compare zlib 1.3.1 against Clang on an Apple Silicon machine, run the optional test with a local source tree.

```sh
python3 tests/metal_arm64_zlib.py build/metal/gpucc /path/to/zlib-1.3.1
```

At `d3abb03` the unmodified 15 source files compiled in a single batch with `-DZ_HAVE_UNISTD_H`. Metal parsed all 194 emitted functions, including SDK helpers. The 15 Mach-O objects matched the CPU parser byte for byte. The test builds a second copy with Clang and `Z_PREFIX` to compare the implementations in a single executable. Neither depends on the system zlib at link time.

* Adler-32 matched at 12,669 lengths and CRC-32 matched on 10,752 inputs with different lengths and alignments.
* The two builds produced identical compressed streams on 121 input and level combinations. Decompression recovered every input. A gzip write, read and seek test also verified the decoded bytes with Python.
* The original `test/example.c` compiled with all 14 functions parsed on Metal. Its output matched the Clang-compiled driver, including the large stream, synchronization and dictionary tests.

To compare the portable C build of zstd 1.5.6 against Clang on Apple Silicon, run the following command with a local release tree. Omit `--native-pp` to use Clang preprocessing.

```sh
python3 tests/metal_arm64_zstd.py build/metal/gpucc /path/to/zstd-1.5.6 --native-pp
```

All 32 non-legacy modules use `ZSTD_DISABLE_ASM`, `ZSTD_NO_INTRINSICS` and `XXH_NAMESPACE=ZSTD_`. On the M3 Ultra, Metal parsed all 5,553 emitted functions (448,634 definition tokens with native preprocessing and 449,315 with Clang). Both full Metal and a 256-token split produced identical objects to their CPU baselines. The test links separate executables against the generated objects and Clang's `-O1` build. They produced byte-identical output and decoded each other's frames on 216 cases spanning one-shot, dictionary and streaming APIs, six levels, three input patterns and twelve lengths from zero to 262,149 bytes.

Add `--neon` to enable zstd's NEON implementation. This leaves `ZSTD_DISABLE_ASM` in place, removes `ZSTD_NO_INTRINSICS` and supplies the gpucc header only to gpucc. The independent Clang build uses the system NEON header. Metal parsed all 5,554 emitted functions (449,255 definition tokens with native preprocessing and 449,936 with Clang). Both modes passed the same frame comparisons and cross-decoding checks. A smaller test in `tests/metal_arm64.py` exercises the 15 intrinsics, vector subscripting, Clang calls in both directions, register exhaustion and variadic vectors on 1,024 inputs.

To build the ARM NEON configuration of [libpng 1.6.57](https://github.com/pnggroup/libpng/tree/v1.6.57) on Apple Silicon, use the unmodified source tree with its test images. Omit `--native-pp` for Clang preprocessing.

```sh
python3 tests/metal_arm64_png.py build/metal/gpucc /path/to/libpng-1.6.57 --native-pp
```

The test uses the upstream prebuilt configuration, enables `PNG_ARM_NEON_OPT=2`, checks for the ARM filters and palette routines in the archives and links the system zlib. The Clang reference uses Apple's NEON header. Full Metal and the 256-token hybrid split each matched the CPU parser object for object.

| Inputs | GPU functions | GPU declarations | Native definition tokens | Clang definition tokens |
| --- | ---: | ---: | ---: | ---: |
| 18 library modules | 540/540 | 23,505 | 188,665 | 189,305 |
| 5 test programs | 447/447 | 5,459 | 80,199 | 81,018 |

With each preprocessor all four Clang and gpucc program/library combinations matched the Clang reports. `pngtest` reproduced the 8,831-byte input exactly. The checks include `pnggetset`, full `pngvalid`, progressive interlace reading, `pngimage` on 105 inputs and `pngstest` on all 104 images under `contrib/testpngs`. The native preprocessor uses the worker's 8 MiB output buffer for expanded conditionals, including the chunk-name checks in `png.c`.

To test [libjpeg-turbo 3.1.1](https://github.com/libjpeg-turbo/libjpeg-turbo/tree/3.1.1), install CMake and pass a trusted release tree. The script creates a temporary static Clang build with NEON required, groups CMake's C inputs by include paths and defines, and relinks both libraries and nine tools. It uses the stock Apple header for the Clang build. Omit `--native-pp` to repeat with Clang preprocessing.

```sh
python3 tests/metal_arm64_jpeg.py build/metal/gpucc /path/to/libjpeg-turbo-3.1.1 --native-pp
```

The M3 Ultra compiled all 219 distinct inputs from 227 CMake compile commands, including the 8-, 12- and 16-bit configurations. Metal parsed 3,251/3,251 functions and 163,981/163,981 declaration shapes. The build includes 15 SIMD sources. The definition token counts were 1,016,898 with native preprocessing and 1,030,980 with Clang preprocessing. The build exercises register parameters, typedefs for pointers to rows, checked string concatenation and NEON transforms. The parser accepts a bare `#pragma unroll` as a hint and leaves the loop intact.

All 331 upstream CTest cases passed with each preprocessor and all four combinations of Clang and gpucc tools and libraries. The reference uses `-ffp-contract=off` and the project's `no-fp-contract` checksums for both sample widths because gpucc emits separate floating multiply and add instructions. With the default Apple Clang contraction setting, the gpucc library passed 330/331 checks. The mismatch was `djpeg12-static-3x2-float-prog-cmp`.

To run Mbed TLS 2.28.9's original self-test against a separate Clang build, use a local release tree. Omit `--native-pp` for Clang preprocessing.

```sh
python3 tests/metal_arm64_mbedtls.py build/metal/gpucc /path/to/mbedtls-2.28.9 --native-pp
```

All 96 library modules and the original `programs/test/selftest.c` build from source. On the M3 Ultra the GPU parsed all 2,954 library functions (491,712 definition tokens with native preprocessing and 497,357 with Clang) and all 16 driver functions. Inline assembly stayed on Metal. Full Metal and a 256-token split produced byte-identical library objects to the CPU parser in both modes. The test links the Clang and gpucc drivers against both libraries. All four combinations passed the 27 suites and printed byte-identical reports.

To test the portable `libavutil`, `libswscale` and `libswresample` libraries from FFmpeg 7.1, use a fresh local release tree. The test reads FFmpeg's chosen archive members and builds the corresponding source files. Run it once per preprocessing mode.

```sh
ff=/path/to/ffmpeg-7.1
(
  cd "$ff" &&
  ./configure --disable-asm --disable-inline-asm --disable-x86asm \
    --disable-doc --disable-programs --disable-network --disable-autodetect \
    --disable-zlib --disable-bzlib --disable-lzma --cc=clang \
    --extra-cflags="-mmacosx-version-min=11.0" &&
  make -j8 libavutil/libavutil.a libswscale/libswscale.a libswresample/libswresample.a
)
python3 tests/metal_arm64_ffmpeg.py build/metal/gpucc "$ff" --native-pp
python3 tests/metal_arm64_ffmpeg.py build/metal/gpucc "$ff"
```

On the M3 Ultra, Metal parsed all 5,029 emitted functions in 87 utility modules and 16 scaling modules. Those two libraries contained 905,089 definition tokens with native preprocessing and 906,339 with Clang. Full Metal and the 256-token split each produced byte-identical objects to the corresponding CPU build. The test uses `-Wl,-dead_strip` to omit unused inline functions referencing codec symbols.

* A Clang driver compared the four combinations of Clang and gpucc libraries. All 769,605 visible pixel bytes matched across 120 conversions, spanning five filters, four size pairs and six format pairs. Padding bytes were excluded.
* Fifteen original utility test programs were compiled with both compilers and linked against both library builds. All four combinations passed with matching output after removing the changing log context address in `eval`.
* The least-squares test uses `-ffp-contract=off` on Clang's `lls.c` to match the separate multiply and add instructions from gpucc. All 300 lines matched. With contraction enabled, six lines differed for the first two samples, including signed zero coefficients and a NaN versus zero when taking a square root.
* All nine audio resampling modules and the original `libswresample/tests/swresample.c` driver built on Metal. The GPU parsed all 527 library functions and all 50 driver functions. The reports matched byte for byte for 128 audio tests across all eight combinations of gpucc and Clang drivers, resamplers and utility libraries.

To measure compile coverage across the entire configured tree, use the following commands with the same trusted FFmpeg source. The script reads `make -nB V=1 all` for C inputs, include paths and defines, runs gpucc with GNU17 preprocessing and verifies that both full Metal and a 256-token split produce the same Mach-O objects as the CPU parser. It returns 1 after writing a report if any input failed. On full success, `--archive-dir` creates a new directory and uses Darwin `ar` to package the verified objects by library. Use separate output directories for each build.

```sh
make -C "$ff" -j8 all
python3 scripts/check_metal_ffmpeg.py build/metal/gpucc "$ff" --report build/ffmpeg-clang.json --archive-dir build/ffmpeg-clang
python3 scripts/check_metal_ffmpeg.py build/metal/gpucc "$ff" --native-pp --report build/ffmpeg-native.json --archive-dir build/ffmpeg-native
python3 tests/metal_arm64_ffmpeg_roundtrip.py build/metal/gpucc "$ff" build/ffmpeg-clang
python3 tests/metal_arm64_ffmpeg_roundtrip.py build/metal/gpucc "$ff" build/ffmpeg-native --native-pp
```

On the M3 Ultra both modes compiled all 1,881 configured C files. Metal parsed all 155,711 emitted functions, including header helpers. There were no external assembly inputs in this configuration. Its file count differs from the Linux benchmark.

| Preprocessing | GPU definition tokens | Functions on GPU with 256-token split | Definition tokens on GPU with split |
| --- | ---: | ---: | ---: |
| Native | 14,605,613 | 146,663 | 7,730,425 |
| Clang | 14,643,045 | 146,605 | 7,710,528 |

Both full Metal and hybrid builds used the GPU declaration pass for all 2,198,155 file-scope declarations with native preprocessing (39,196,784 tokens in their spans), and all 2,198,147 with Clang preprocessing (46,753,350 tokens in their spans). Counts include repeated header declarations.

The round-trip test links the seven FFmpeg libraries with `-Wl,-dead_strip`. It generates 16 YUV420P frames at 128 × 80, applies a horizontal flip with libavfilter, encodes FFV1 into Matroska, then demuxes and decodes the video. Each run checks every visible sample against the input formula after filtering and decoding, verifies packet timestamps and compares the entire file with the Clang reference. All four caller/library combinations produced identical 96,101-byte files under both preprocessing modes. Metal parsed all 43 functions in the test driver. This exercises a single-threaded codec path. It does not establish runtime correctness for every compiled codec, filter or format.

To time a single archive build without preprocessing, generate a fresh directory of Clang inputs once. This benchmark includes the client process, IPC, file reads, lexing, compilation, and writing the indexed archive. It excludes linking and cold startup. Add `--arm-gpu-limit 256` to the benchmark command to measure the split.

```sh
python3 scripts/check_metal_ffmpeg.py build/metal/gpucc "$ff" --preprocess-only build/ffmpeg-i
python3 scripts/bench_metal.py build/ffmpeg-i --compiler build/metal/gpucc --objects --target=arm64-darwin --pipeline --archive --mib 64 --jobs 32 --requests 5 --steady
```

On the M3 Ultra the 306,388,213-byte input contained 60,480,987 tokens across five batches. The table shows warm medians in milliseconds. The CPU and host parser columns are from the same run as full Metal.

| Parser and lexer | Fixed field arrays | Packed layouts and shared inputs |
| --- | ---: | ---: |
| Metal parser and lexer | 1,296.317 | 1,300.041 |
| Metal lexer, 256-token split | 313.708 | 285.139 |
| Metal lexer, CPU parser | 250.506 | 238.935 |
| CPU only | 279.831 | 264.804 |

The compiler stores record fields consecutively and stages inputs directly into shared Metal buffers. Layout payload fell from 976,320,216 to 20,103,892 bytes. The indexed archive remained byte-identical. Full GPU time barely changed. Long individual functions dominate that path.

For ARM64 objects, `arm_collect_ms` measures declaration collection and job planning, `arm_stage_ms` buffer preparation, `arm_emit_ms` parsing and instruction generation including synchronization, and `macho_ms` object assembly. `arm_fields` counts stored entries including row descriptors and a zero sentinel per unit. `arm_record_bytes` measures header and field payload before allocator rounding.

With a separate clean FFmpeg 7.1 tree, leave ARM assembly and NEON enabled. Use `--arm-asm` for the assembly-enabled configuration. It selects gpucc's opt-in NEON header only for the gpucc builds and routes separate assembly sources through the driver. Each assembly object is compared byte for byte with a direct Clang invocation. Clang reference builds use Apple's SDK.

```sh
ff=/path/to/another/ffmpeg-7.1
(
  cd "$ff" &&
  export MACOSX_DEPLOYMENT_TARGET=11.0 &&
  ./configure --disable-doc --disable-programs --disable-network --disable-autodetect \
    --disable-zlib --disable-bzlib --disable-lzma --cc=clang \
    --extra-cflags="-mmacosx-version-min=11.0" &&
  make -j16 all
)
python3 scripts/check_metal_ffmpeg.py build/metal/gpucc "$ff" --arm-asm --native-pp --archive-dir build/ffmpeg-arm
python3 tests/metal_arm64_ffmpeg_roundtrip.py build/metal/gpucc "$ff" build/ffmpeg-arm --native-pp
python3 tests/metal_arm64_ffmpeg_arm.py build/metal/gpucc "$ff" build/ffmpeg-arm --native-pp
```

Repeat without `--native-pp` in a new output directory for Clang preprocessing. With the original NEON header, both builds compiled all 1,919 C files on the M3 Ultra. Metal parsed all 150,311 emitted C functions. Both full and hybrid output matched the CPU parser byte for byte. The 51 standalone `.S` files use Clang's assembler. Inline assembly in C is handled by gpucc.

| Preprocessing | GPU declarations | GPU definition tokens | GPU functions at 256 tokens | GPU definition tokens at 256 |
| --- | ---: | ---: | ---: | ---: |
| Native | 2,249,196 | 14,124,265 | 141,225 | 7,232,003 |
| Clang | 2,249,187 | 14,161,368 | 141,167 | 7,211,777 |

The same video round trip matched on all four caller and library combinations with each preprocessor. The ARM-specific test compiles FFmpeg's original inline CABAC and H.263 NEON routines twice, once with gpucc and once with Clang. It compares 262,144 decoded bits and their complete decoder state transitions, 1,984 coefficient blocks and timer reads. It also checks 20 forward and inverse FFTs against the analytic result for a unit impulse. All checks passed with each library and preprocessor.

#### FFmpeg and ffprobe executables

In a fresh FFmpeg 7.1 tree use the same ARM-enabled configuration above, omitting `--disable-programs`. Keep networking and automatic dependency detection disabled. The sweep saves the command-line programs' objects separately from the seven archives because each program defines its own `main`.

```sh
python3 scripts/check_metal_ffmpeg.py build/metal/gpucc "$ff" --arm-asm --native-pp --archive-dir build/ffmpeg-cli
python3 tests/metal_arm64_fftools.py build/metal/gpucc "$ff" build/ffmpeg-cli
```

The M3 Ultra compiled all 1,935 C files including 16 in `fftools`. Metal parsed all 151,822 emitted functions with each preprocessor. All C objects matched the CPU parser in both full and hybrid modes. Another 51 standalone assembly objects matched direct Clang assembly. These are excluded from parser counts.

| Preprocessing | GPU declarations | GPU definition tokens | GPU functions at 256 tokens | GPU definition tokens at 256 |
| --- | ---: | ---: | ---: | ---: |
| Native | 2,336,994 | 14,319,308 | 142,546 | 7,310,797 |
| Clang | 2,336,985 | 14,357,476 | 142,487 | 7,290,639 |

For each preprocessor, the test ran the Clang reference and all three other combinations of Clang and gpucc program objects and libraries. It compared `ffmpeg -buildconf`, `ffprobe` JSON, seven Matroska outputs and their decoded bytes. Each video contains 24 frames of 160×96 YUV420P. Horizontal and vertical flips followed by FFV1 encoding produced 324,463 bytes in every run. The 552,960 decoded bytes matched a separate calculation of the transformed pixels. Ut Video, MPEG-2 and MPEG-4 matched the Clang encode and decode results. FLAC, ALAC and WavPack each reproduced the full 192,000 bytes of original stereo audio.

The MPEG-4 test caught an incorrect `__builtin_object_size` result for pointers to fixed-width rows. A row supplies the stride for `sizeof` and indexing but does not establish the allocation size. A separate test checks all four modes against Clang, including an unevaluated increment and the SDK's checked `memset` across two consecutive rows. Braced local string initializers are tested with a deduced size, adjacent tokens, embedded zeros, exact fits and nested arrays.

To compare the Lua 5.4.7 interpreter and bytecode compiler against Clang on Apple Silicon, use a local release tree.

```sh
python3 tests/metal_arm64_lua.py build/metal/gpucc /path/to/lua-5.4.7
```

At `6e67fb2` Metal parsed all 1,171 functions across 34 unchanged Lua files. The 34 Mach-O objects matched the CPU parser byte for byte. The test links the interpreter and bytecode compiler independently for each toolchain. Both versions of `luac` produced identical bytecode with and without debug information, and both versions of `lua` ran each output successfully. The test covers coroutines, closures, arithmetic, exceptions, UTF-8, sorting, file I/O and garbage collection. It also reruns the fixture with the switch interpreter in place of the default GNU computed goto interpreter.

To compare the SQLite 3.47.2 engine and shell against Clang, use a local amalgamation directory containing `sqlite3.c`, `sqlite3.h`, `sqlite3ext.h` and `shell.c`.

```sh
python3 tests/metal_arm64_sqlite.py build/metal/gpucc /path/to/sqlite-amalgamation-3470200
```

At `da944fe` Metal parsed all 3,120 functions in the original engine and shell, including header helpers. The two Mach-O objects matched the CPU parser byte for byte. All four combinations of gpucc and Clang objects produced identical output on a 10,000-row workload with callbacks, regular expressions and multiple output formats. CSV import and cross-reading the resulting databases also passed.

A second fixture inserts 30,000 rows and exercises write-ahead logging, savepoints, joins, generated columns, window functions, JSON, indexed queries, floating-point conversions and `VACUUM`. The two complete builds produced identical output and byte-identical 1,327,104-byte databases. Both integrity checks passed. This fixture covers a subset of the SQLite API.

### In-process preprocessing on Darwin

Use `--target=arm64-darwin --native-pp` with raw C. Select the header dialect with `-std=c99`, `-std=gnu99` (default), `-std=gnu11` or `-std=gnu17`. Once per dialect per process, gpucc queries Clang with empty input for Darwin's predefined macros and, on macOS, its system include directories. The daemon reuses those settings. Project sources and headers go through gpucc's [native preprocessor](#native-preprocessing). On Linux, provide target headers with `-I`. On macOS the native search also maps framework includes such as `<CoreFoundation/CoreFoundation.h>` to the corresponding framework’s public Headers directory. Feature probes such as `__has_builtin` conservatively report zero, so headers may select different implementations. Without `--native-pp`, Clang preprocesses each source.

Append `--native-pp` to the zlib, Lua or SQLite test commands above to exercise this path. Both preprocessing modes passed the runtime comparisons against independent Clang builds, including Lua bytecode and SQLite database contents. The C99 and kernel feature tests also passed with both modes.

The following M3 Ultra measurements include client requests and fresh object writes. Each entry is the median in milliseconds for seven consecutive warm daemon requests with 32 workers, after a checked build and untimed warmup. Each request reads the complete original sources. The last two columns use native preprocessing. The host parser column uses Metal for preprocessing and lexing. Cold pipeline startup and SDK discovery are excluded.

| Workload | Functions parsed on Metal | Clang preprocessing + Metal | Native preprocessing + Metal | Host parser | CPU only |
| --- | ---: | ---: | ---: | ---: | ---: |
| zlib 1.3.1, 15 files | 194/194 | 116.748 | 48.831 | 11.297 | 10.520 |
| Lua 5.4.7, 34 files | 1,171/1,171 | 291.558 | 162.868 | 14.675 | 14.678 |
| SQLite 3.47.2, 2 files | 3,120/3,120 | 219.163 | 156.524 | 45.444 | 53.930 |

The Metal runs fused preprocessing and lexing. They submitted 3,878, 2,947 and 13,222 candidate identifiers respectively for GPU macro lookup. These are candidates, including possible Bloom filter false positives. The host still handles directives, include resolution and complex macros. The GPU statement parser remains expensive on long functions.

```sh
python3 scripts/bench_metal.py /path/to/sqlite-amalgamation-3470200 \
    --objects --sources --target=arm64-darwin --native-pp --jobs 32 --requests 7 --steady
```

### Whole-stream grammar and name resolution

Full Metal builds and explicit `--arm-gpu-limit` builds run three kernels and a prefix scan after delimiter matching in the lexer command buffer. The adaptive scheduler enables them for its `wide` route. The [structural index](../src/metal/arm64_syntax.hpp) uses three 32-bit fields per token. A record holds an enclosing brace or translation unit, a tagged statement or declaration end, and a link whose meaning depends on token kind. Host and device share the index.

1. `arm_scope_tiles` reduces each 32-token tile to a file count, brace depth change and farthest closing brace. A hierarchical scan supplies the two starting counts for each tile. A SIMD prefix sum then gives each token its file and depth. The search for an enclosing brace skips tiles that cannot enclose the token. Every opening brace must still reach that token, since its closing brace may be in a skipped tile.
2. `arm_grammar` runs one lane per token. It connects possible declarations, control headers and statements to their ends by jumping over matched siblings. Operators point to possible right operand boundaries based on precedence. The host uses these spans to skip siblings and reject short expression splits before checking the full interval. Simple parameter declarations can belong to a later function body. Candidate declarations enter hash chains keyed by scope and identifier hash.
3. `arm_bind_names` walks outward through those scopes. Each use selects the latest earlier declaration with the same spelling in the nearest matching scope, independent of insertion order. The typed parser checks the suggested token against its most recent live local in a 32-slot hash index. A matching token avoids another string comparison. If the suggested token differs, the parser compares the spelling in that slot. Collisions and expired slots fall back to a checked search of the live locals.

These passes describe candidate relationships. C scope can begin inside a declarator or a `for` header, and braces can enclose an initializer. Typedef names, shadowing, casts and operator roles still require the typed parser. File-scope symbol processing, record layout and signatures remain on the host. The owner of a function still verifies speculative intervals and parses the residual statements. A very long flat scope or a long chain of equal names can still require many probes. `--check` independently walks scopes in source order, checks translation-unit boundaries, spelling and visibility of links, then compares emitted code and objects.

`gpu_grammar_tokens` counts indexed tokens. `gpu_decl_spans`, `gpu_stmt_spans`, `gpu_expr_spans` and `gpu_name_candidates` count possible edges, including unused ones. They can overlap. `gpu_name_hits` counts live local lookups confirmed by a declaration link. `gpu_index_hits` counts other successful indexed spelling checks. Lookups can repeat. Use `gpu_parsed` and `gpu_parse_tokens` for actual function coverage.

### Instruction selection and parser storage

The Metal parsers write a [one-word intermediate representation](../src/metal/arm64_ir.hpp) for scalar constants, integer operations, moves, comparisons, scaled accesses, unconditional branches, calls, returns and common frame operations. Each slot maps to exactly one instruction. Relocations and branch distances therefore keep their offsets when a fragment moves. After the owner resolves branches and fragments have been copied, `arm_lower` assigns one SIMD group to each definition and selects instructions independently in place. No extra host round trip is required. `arm_ir_ops` counts symbolic slots. `arm_ir_literals` counts target words passed through, including specialized addressing, floating point, vector, atomic and inline assembly paths. Some peepholes still inspect encodings. The IR is target-specific and the scalar CPU reference retains direct emission.

The statement parser stores five arrays in a shared arena. At their limits, locals, pending arguments, control records, labels and switch endpoints occupied 14,592 bytes in the source layout per lane. The host now bounds each array from the token kinds in its function and packs the limits into one word. Every active parser gets a disjoint, aligned slice of shared device memory, including 64 bytes for local lookup. A slice is sized for the largest job assigned to that lane in any pass. Successive waves of up to 65,536 jobs reuse the slices. This preserves the parser limits and bounds checks. Small operator and expression stacks remain private.

`arm_scratch_bytes` is the largest arena request across the build's batches, before allocator rounding. It excludes the syntax index (12 bytes per token of capacity), tile scans, hash heads, instructions and other retained daemon buffers. Moving arrays out of the private parser does not establish a reduction in total resident memory or hardware spills.

### Parallel parsing within a function

See [hierarchical expressions and type resolution](#hierarchical-expressions-and-parallel-type-resolution) for the nested tree path and [measurements](#measuring-nested-expressions) for both CPU controls.

At `25a03db` the Darwin statement parser can distribute one function across many Metal lanes. The critical path used to include every statement of the longest function in the batch. A balanced batch and a batch with one long function could have the same number of tokens and markedly different build times.

The design draws on [Barenghi et al., Parallel Parsing of Operator Precedence Grammars](https://pradella.faculty.polimi.it/papers/floydpar.pdf) for local parsing and composition. C also needs lexical scope and type information. The compiler uses [WG14 N1256](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1256.pdf) sections 6.2.1, 6.5 and 6.8 for scope, expression grouping and full-expression boundaries. The GPU parser preserves the serial parser's instruction order, including assignments whose inputs depend on preceding results.

#### How the split works

1. The host uses Metal's delimiter links to propose intervals while staging the existing type and call bindings. It considers definitions over 256 tokens and at least a quarter of the length of the largest GPU statement job. A file's longest GPU statement job also qualifies at 1,024 tokens, even in a batch with a much longer function in another file. The existing braced-arm path handles large switches, computed gotos and `else if` chains. New candidates include adjacent statements, unbraced switch arms and long return expressions. For statement lists and return chains the planner looks for at least four intervals that cover half the definition even after excluding the largest interval. It selects at most one group per function.
2. The first GPU dispatch parses ordinary functions and speculative intervals together. Each worker replays a common prefix to reconstruct the visible locals, then uses the same typed statement and expression parser as a whole function. It emits private instructions and relocation sites. Lists must end in the original scope with no unresolved local control. Nested loops and conditionals stay with their statements. Workers log exits to enclosing loops and labels for replay.
3. In long scalar return expressions, cuts come before the lowest-precedence left-associative binary operators. A continuation expects the running result in register x8 with the declared return type. The shader validates the actual type, register, temporary state and continuity at the cuts. It preserves the original grouping, including floating-point subtraction. A later conversion can invalidate an entire group. The owning lane then parses the complete return expression. Top-level short-circuit, conditional, comma and assignment operators stay on the ordinary path.
4. A SIMD prefix sum computes offsets for groups of 32 adjacent, self-contained fragments. Groups with calls, relocation sites, incoming labels or external jumps use the ordered merge. The enclosing lane checks scope and capacity, resolves branch targets and reserves contiguous destinations. A final dispatch copies eligible groups directly into disjoint word ranges. The packing and copy dispatches run only if at least one function has 32 or more scheduled list or expression fragments. All passes share one command buffer.

A failed speculative parse leaves its interval for the owning GPU lane. VLAs, escaping declarations and unsupported control-flow boundaries can limit the split. The temporary instruction and relocation buffers are capped at 64 MiB and 32 MiB per batch. The host still resolves declarations, stages types and selects candidates. One large indivisible statement, a long prefix or an exceptionally deep expression can still dominate a batch.

`gpu_parallel_blocks` and `gpu_parallel_tokens` count only work accepted by the owner. These tokens already contribute to `gpu_parse_tokens`. The new `gpu_statement_lists` and `gpu_expression_parts` counters distinguish the two new paths. `gpu_scattered_blocks` counts fragments copied by the final parallel pass and overlaps the other counters. Prefix replay and rejected attempts never inflate coverage.

`--check` compares instructions, relocation sites and Mach-O bytes to the serial CPU implementation. `tests/metal_arm64_parallel.py` exercises 154 functions with each preprocessor and compares 1,024 input pairs per function with independent Apple Clang C99 code. It includes dependent updates, switch fallthrough, nested control, labels, calls, generated operator combinations, type changes, VLA fallback and rejection tests. Grids of 2,048 to 65,537 definitions exercise partial SIMD groups, width changes and reuse of the shared arena across waves. A separate test in `tests/metal_arm64.py` splits 223 of 224 arms, reparses a VLA arm on Metal and compares 30,720 input pairs for each of two functions.

For an independent cross-architecture comparison, run the first command on Apple Silicon. Copy the resulting `reference.c` and `gpucc.bin` to a little-endian LP64 Linux host and run the remaining commands there. The harness writes one 64-bit word per result, retaining the binary representation of doubles. GCC 15.2 and Clang 21.1.8 on Linux x86-64 each matched all 1,261,568 bytes from the M3 Ultra. These fixtures exercise defined unsigned arithmetic and use separate FP operations.

```sh
python3 tests/metal_arm64_parallel.py build/metal/gpucc --export build/portable
# In the copied directory on Linux
for cc in gcc clang; do
    "$cc" -std=c99 -O2 -ffp-contract=off -pedantic-errors reference.c -o "$cc-ref"
    "./$cc-ref" > "$cc.bin"
    cmp gpucc.bin "$cc.bin"
done
```

#### Fixed-token experiment

Run the following on Apple Silicon with the two standalone compilers from `1c91c9c` and `25a03db`, respectively. Keep each adjacent client and header directory. The comparison script on the newer checkout uses private daemons, 32 CPU workers and 11 warm requests per compiler in alternating order.

```sh
python3 tests/metal_arm64_compare.py --skew --report build/skew.json "$before" "$after"
```

Every batch contains 32 files, 32,768 functions, 65,536 dependent updates of the form `x=x*5u+y;` and 983,040 definition tokens. In the balanced case each function has two updates. Moving updates from other functions into one function changes the longest serial dependency chain. Both compilers parsed every function on Metal. Each request wrote new objects identical to the baseline CPU objects. The table gives medians in milliseconds on the M3 Ultra. Parse and emit includes synchronization. Wall time also covers preprocessing, lexing, staging and writing the objects.

| Longest function, updates | Accepted fragments | Parallel copies | Parse + emit before | After | Wall before | After |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 0 | 0.716 | 0.710 | 6.322 | 6.354 |
| 32 | 17 | 0 | 2.349 | 0.885 | 8.096 | 6.627 |
| 128 | 65 | 64 | 7.366 | 0.728 | 13.151 | 6.316 |
| 512 | 257 | 256 | 27.673 | 0.745 | 33.640 | 6.375 |
| 2,048 | 513 | 512 | 109.112 | 0.891 | 115.318 | 7.399 |

The largest imbalance gave a 122× improvement in the parse and emit stage and a 15.6× improvement in wall time over the previous Metal implementation. The balanced control showed little change. This deliberately isolates one source of load imbalance. Real applications showed smaller gains.

#### Earlier braced-arm measurements

The original braced-arm experiment measured median daemon `wall_ms` across 11 warm requests per version on the M3 Ultra with `--native-pp -j 32`, alternating version order each round. Each timing includes object writes and excludes client startup. All three workloads matched CPU objects. The baseline was `a122415`.

| Workload | One lane per function | Automatic splitting | GPU functions | Parallel arms | Parallel tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| zlib 1.3.1 | 58.508 ms | 58.450 ms | 194/194 | 0 | 0 |
| Lua 5.4.7 | 211.931 ms | 78.594 ms | 1,171/1,171 | 83 | 42,671 |
| SQLite 3.47.2 | 196.133 ms | 195.371 ms | 3,120/3,120 | 0 | 0 |

The Lua GPU lowering median fell from 197.099 to 63.737 ms. SQLite has several long functions. Splitting 288 arms across the batch increased its median to 228.843 ms in a separate seven-run trial, which motivated the earlier scheduling rule. The ordinary and parallel Metal kernels are compiled separately. On first use after a shader change, pipeline preparation and emission took 6.7–6.9 seconds per variant. Repeating the standalone Lua VM file compile after pipeline caching took 195 ms end to end.

### Hierarchical expressions and parallel type resolution

Revision `3ec5e26` adds two Metal passes to the ARM64 target. Both share the parser's command buffer. The CPU parser keeps its ordinary type lookup and operator stack, so `--check` can compare instruction words, relocation sites and objects independently.

#### Type specifiers

For GPU statement definitions over 256 tokens, `arm_type_names` evaluates potential type specifiers in tiles of 256 tokens. Each lane uses the existing C grammar and the lexical bindings for that function. The result stores the type and consumed width. The parser can then recognize a cast or declaration without scanning the same sequence again. An identifier can name a local that shadows a typedef. The parser still performs its normal local lookup and spelling check. Alignment queries, special typedefs and candidates crossing the end of a fragment retain the ordinary lookup. The host still collects file-scope tags and aliases, constructs record layouts and supplies bindings.

`gpu_type_candidates` counts cached starting positions, including overlapping and unused possibilities. It is not a count of declarations. The table costs four bytes per batch token when active. Scheduling short definitions too added work in a 32,768-function test, so a batch with only short functions skips the pass.

#### Arithmetic trees

A long expression may have just one operator outside parentheses. A late conversion can also invalidate a prediction based on the return type. [The tree kernel](../src/metal/arm64_tree.metal) handles those cases without predicting a single accumulator type.

1. The host checks the token classes and delimiters for an arithmetic operand. A GPU worker parses the prefix up to the first operand and publishes the visible locals, their stack slots, the instruction offset and both parser stack heights. One group of 256 lanes uses prefix sums to number leaves and compute parenthesis depth. Each lane resolves operands and direct scalar casts.
2. A binary operator's priority combines its C precedence and nesting depth. Its left boundary is the nearest strictly lower priority, and its right boundary is the nearest lower or equal priority. The different tie rules implement left associativity. This is a variant of the [all nearest smaller values problem](https://research.ibm.com/publications/optimal-doubly-logarithmic-parallel-algorithms-based-on-finding-all-nearest-smaller-values).
3. A segment tree over 16-operand tiles stores the minimum priority and common arithmetic type of each range. Each operator searches for its two boundaries in parallel and obtains the types of **both** subtrees. A lone operand keeps its unpromoted type. Each binary operation performs its own conversions. For example, in `x + y + 1ull` with unsigned 32-bit operands, the first addition still wraps at 32 bits. The type rules follow [WG14 N1256](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1256.pdf) sections 6.3.1.1, 6.3.1.8 and 6.5.
4. The left boundary links give the suspended operator count. A leaf with zero-based index `i` and `d` pending operators occupies postorder slot `2*i - d`. An operator closing after leaf `j` with `d` outer operators occupies slot `2*j - d`. Lanes emit the original loads, conversions, spills and operations to disjoint slots. A prefix sum packs them in serial instruction order. Postorder indices use relative depths. Registers and spills use the absolute depth, which includes any pending lvalue or argument. The owner verifies the offset and stack heights, accepts one scalar result, and resumes at the original delimiter.

The tree pass accepts 64 through 4,096 operands in one dominant interval covering about half or more of a selected function. It can supply an arithmetic result to a return, an assignment (including compound assignments), a local initializer, a test or a call argument. The enclosing parser retains the store, branch, short circuit, conversion or ABI operation. For example, in `if (x < a+b+c+…)` an addition chain can be computed on its own. In `if (a|b|…|c == x)`, equality binds more tightly than bitwise OR. Cutting before the equality would change the answer, so the planner rejects that interval.

The leaves can be scalar locals, parameters, integer or floating literals and direct scalar casts of leaves. The kernel supports parentheses, arithmetic, and bitwise AND, XOR and OR. Calls, pointers, stores, shifts, comparisons, short circuits, general casts and conditional operators inside the interval prevent tree evaluation. The ordinary GPU lane reparses a failed tree in full. Scratch costs 136 bytes per operand plus the local table and shares the batch's 64 MiB limit. The parser still limits the operator stack to 48 entries, including surrounding operators. A VLA scope, a deep stack or an unsupported local can prevent acceptance.

`gpu_expression_trees` counts accepted intervals. `gpu_parallel_tokens` counts only the arithmetic interval for a tree, excluding the return keyword and final delimiter. `gpu_typed_operators` counts their binary operations. Each tree adds one block to `gpu_parallel_blocks`. `gpu_expression_parts` continues to count only the earlier chain fragments. The [type test](../tests/metal_arm64_types.cpp) compares 196 ordered scalar pairs to the C compiler using its `__typeof__` extension and checks that all 2,744 type triples can be grouped either way. The tests passed with Apple Clang, Linux GCC and Linux Clang. Grouping type summaries leaves the order of arithmetic unchanged, including floating-point operations.

#### Scheduling mixed functions

C functions in one SIMD group can follow different paths through the grammar. A lane working on a switch may wait for another lane to finish a call or a declaration. On the M3 Ultra, explicitly mapping fewer independent jobs to each 32-lane group helped more than reducing the threadgroup size. The flow kernels keep 256 physical threads per threadgroup. Batches with a tree for each flow job and unsplit batches of equal-length definitions use all 32 lanes. Other batches use one active lane per group through 2,048 jobs, two through 4,096 and four through 8,192. Beyond that, if the longest function is at most 96 tokens the width is eight through 16,384 jobs and 16 thereafter. For longer mixed jobs, it stays at four through 24,576 and drops to one thereafter. The count includes speculative blocks in the first phase. A partial last group ends at its final active lane. The mapping preserves function order, bindings and object offsets.

In a four-round width sweep of the largest FFmpeg C batch (872 files, 82,021 statement functions), median parse and emission time fell from 333.6 ms at four lanes to 295.4 ms at two and 266.3 ms at one. On 32,769 equal-length functions, one lane took 7.82 ms compared with 1.89 ms for 16. The width policy uses length as an estimate of divergence. Equal lengths can still hide very different paths.

Earlier experiments informed the small-batch thresholds. On the M3 Ultra, three-round trials with 32, 8, 4, 2 and 1 active lanes gave 36.4, 24.1, 21.7, 14.6 and 13.2 ms for zlib parsing and emission. SQLite favored two lanes at 56.6 ms over one at 60.0 ms. Sorting by size and explicitly staging a queue added work without a consistent benefit. A lower global threshold for splitting functions helped Lua and hurt SQLite. Considering the longest function in each file lets Lua split `PrintCode` even when `luaV_execute` dominates the batch.

### Concurrent CPU and GPU parsing

By default, Metal parses every emitted function definition. `--arm-gpu-limit N` (48 through 131,072 tokens) lets CPU workers parse definitions longer than N while the GPU runs the compact and remaining statement jobs. Each side writes to separate storage. The object writer consumes both in source order. The threshold counts signature and body tokens, excluding other file-scope declarations. `gpu_parse_tokens` and `definition_tokens` report that coverage alongside `gpu_parsed` and `functions`. The CPU and host-codegen modes always report zero GPU parsing. `--check` independently repeats the GPU jobs on the host.

The table shows median compiler `wall_ms` for seven warm requests on the M3 Ultra with `--native-pp -j 32`, reversing the order each round. This timer includes object writes and excludes client startup. Across the three workloads, limits of 64, 128, 256, 512, 1,024, 2,048 and 4,096 tokens all produced byte-identical objects to CPU compilation. The two coverage columns use the 256-token limit.

| Workload | Full GPU parser | Limit 256 | Host parser | GPU functions | GPU definition tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| zlib | 46.138 ms | 14.845 ms | 8.425 ms | 150/194 | 11,143/57,116 |
| Lua | 156.381 ms | 20.704 ms | 16.396 ms | 993/1,171 | 94,185/217,226 |
| SQLite | 155.171 ms | 46.493 ms | 46.109 ms | 2,528/3,120 | 223,446/704,568 |

These earlier measurements predate parallel parsing within a function. Lua illustrates the effect of a single long job. At a limit of 4,096 tokens Metal parsed 1,170 of 1,171 functions (173,845 of 217,226 tokens) and the median fell to 36.855 ms. With one GPU lane per definition, the 43,381-token function accounts for a disproportionate share of full-GPU runtime. To see per-request coverage, add `--arm-gpu-limit 256` to the benchmark command above.

### Adaptive ARM64 scheduling

On macOS, add `--arm-auto` to a Darwin build to use the following policy. The default Metal mode still parses every emitted C definition on the GPU. For a fixed split use `--arm-gpu-limit N` instead. Set `sql` to the directory containing `sqlite3.c`, `shell.c` and `sqlite3.h` for this example.

```sh
build/metal/gpucc-client --target=arm64-darwin --native-pp --arm-auto -j 32 \
    -I"$sql" "$sql/shell.c" "$sql/sqlite3.c" -o build/sqlite3
build/sqlite3 :memory: 'select sqlite_version()'
build/metal/gpucc-client --daemon-stop
```

* A request with fewer than 128 C inputs runs on the CPU if every input is smaller than 512 KiB. Otherwise a one-shot invocation, `--check`, explicit pipeline or `--bench` uses the fixed mixed policy. These requests do not train the scheduler.
* On repeated eligible daemon requests, the [scheduler](../src/metal/arm64_schedule.hpp) compares three routes. `mixed` parses compact functions on Metal and sends statement functions up to 96 definition tokens to Metal for at most eight inputs, or 48 tokens for larger batches. CPU workers handle longer definitions concurrently. `front` uses Metal preprocessing and tokenization where available and CPU code generation. `cpu` runs the entire C build on the CPU. All adaptive routes use the host Mach-O writer.
* A fourth route, `wide`, raises the statement limit to 384 tokens and enables the whole-stream index. It enters the comparison when there are at most 16 available workers, at least 64 definitions, a mean length of at least 32 tokens and a longest definition over 96 tokens.
* In mixed and wide native C requests with at least 256 inputs, the CPU builds the last eighth while Metal expands and lexes the rest. Each batch owns a separate slot. Preprocessed inputs, explicit pipelines and repeated passes disable this overlap. A failed suffix drains the pending command and prevents publication of either batch.
* After at least 500 ms idle, large native builds can prepare retained buffers and statement pipelines while CPU workers read headers. The daemon submits no work between builds.

The daemon tries each route three times on real builds, then selects the lowest median of the most recent three samples per route. Every 16th request refreshes a rotating route. The key includes the working directory, ordered input list, preprocessor, flags and worker limit. The table holds up to 256 entries and clears on overflow. A change by a factor greater than 4/3 in definition count, total definition tokens or longest definition resets learning. The first few requests pay for exploration. Each request rebuilds the inputs. Failed builds supply no timing sample. Timing history ends with the daemon.

`arm_auto` records whether the option was requested. `arm_policy` names the route, or `fixed` outside automatic mode. `arm_samples` reports the history length since reset. `arm_schedule_ms` measures the C build through object construction, excluding standalone assembly, publication and linking. It is zero for requests outside training. The benchmark's `coverage` records the untimed checked build. See `adaptive` for each timed round's route, timing and actual coverage.

All ARM64 paths, including `--cpu`, limit native header expansion to 16 workers to reduce contention. CPU workers take one statement function per task. A single large input can now use up to `-j` workers for that phase. File-level tasks still use at most one worker per input.

`arm_workers` reports the maximum worker count available for host body parsing, bounded by the number of tasks. `arm_cpu_units` counts units with entirely host code generation, including those using `--host-codegen`. `arm_tail_ms` measures time spent building the CPU suffix, including overlap. Do not add it to `wall_ms`. See [the matched builds](#matched-sqlite-and-ffmpeg-builds) for function and token coverage.

### ARM64 measurements

#### Matched SQLite and FFmpeg builds

We measured gpucc `4ff2c3c` on an M3 Ultra with 32 CPU cores and 80 GPU cores, macOS 26.6.1 and Apple Clang 21.0.0. Each mode had a separate daemon, a checked warmup and 24 timed builds in rotating, reversed order. The [benchmark](../scripts/bench_metal_arm64.py) used native preprocessing and fresh files. Every object, archive and executable was compared byte for byte with the reference CPU output. The warmups also ran each program with `-version`.

The table reports median milliseconds. **C** sums compiler `wall_ms` for the C batches, including preprocessing and object writes. **Linked** measures one continuous interval from the first client launch through the last link. It includes IPC, assembly and archives. Cleanup, validation and execution are outside the timers. The automatic results include all exploration and refresh rounds. The two CPU rows use the same source and flags as the hybrid and GPU builds.

| Mode | SQLite C | SQLite linked | FFmpeg C | FFmpeg linked |
| --- | ---: | ---: | ---: | ---: |
| CPU, 32 workers | 55.67 | 92.24 | 536.38 | 1,267.30 |
| CPU, 8 (SQLite) or 28 (FFmpeg) | 55.91 | 92.63 | 539.20 | 1,263.24 |
| Metal front end, CPU codegen | **46.57** | **83.62** | 531.77 | **1,260.29** |
| `--arm-auto` | 47.02 | 83.95 | **530.79** | 1,276.75 |
| Metal parser, CPU writer | 104.09 | 140.98 | 1,351.66 | 2,071.01 |
| Full Metal | 104.95 | 141.55 | 1,352.02 | 2,072.03 |

**SQLite 3.47.2** compiled the shell and amalgamation together. After three trials each of mixed, front and CPU, the scheduler chose the Metal front end with CPU code generation except for a mixed refresh on request 16. The automatic policy beat the faster linked CPU configuration in 22 of 24 rounds, saving 9.0% by median time. Forcing the front end with `--host-codegen` won 24 of 24. That mode used no GPU body parser.

**FFmpeg 7.1** used 14 C batches and 1,935 sources plus 51 assembly inputs, seven archives and two executable links. Three batches (872, 472 and 372 sources) trained separate schedules. The last round used mixed parsing for the 872- and 372-file batches, the Metal front end for the 472-file batch and CPU compilation for the rest. Metal parsed 56,768 of 151,822 functions and 1,628,716 of 14,319,308 definition tokens in that round.

The automatic route reduced median C compilation time by 1.0% against the faster CPU configuration and won 16 of 24 rounds. Through linking it was 1.1% slower than the faster CPU configuration and won 12 of 24. Even the best linked hybrid median, with `--host-codegen`, was just 0.23% ahead and won only half the rounds. There is no clear linked FFmpeg speedup. The scheduler times the C stages. Assembly, archiving and linking took separate medians of 400, 108 and 167 ms in automatic mode.

**Full Metal coverage** includes all tokens in the grammar pass, all emitted C definitions in the GPU parsers and all C objects in the Metal writer. The measured arena sizes exclude the separate token index and other buffers. Symbolic IR accounted for 77.4% of SQLite slots and 78.1% of FFmpeg slots. An early implementation reserved 492,103,248 bytes for the largest FFmpeg batch. Counting possible stack pushes and bounding anonymous temporaries in short definitions reduced that to 241,140,648 bytes. These are explicit allocations in two versions of the new parser.

| Full Metal, native | SQLite | FFmpeg |
| --- | ---: | ---: |
| Tokens indexed | 823,888 | 54,447,886 |
| Declaration spans | 24,116 | 3,934,161 |
| Other statement spans | 61,783 | 1,354,044 |
| Right operand spans | 82,216 | 4,336,837 |
| Linked identifier uses | 135,415 | 4,700,676 |
| Confirmed local lookups | 69,327 | 1,437,636 |
| Other indexed local lookups | 2,926 | 181,923 |
| Symbolic IR slots | 474,148 | 9,870,827 |
| Literal instruction slots | 138,296 | 2,775,620 |
| Largest arena request, bytes | 24,812,768 | 241,140,648 |

These measurements compare tested configurations on one machine. The fastest CPU worker count can vary, full Metal still involves host orchestration, and an adaptive build can switch routes between batches. For a fixed comparison, use the explicit modes.

##### Earlier comparison before feedback scheduling

We measured gpucc `0900ba5` on an M3 Ultra with 32 CPU cores and 80 GPU cores (macOS 26.6.1, Apple Clang 21.0.0). The [benchmark](../scripts/bench_metal_arm64.py) used native preprocessing, fresh output files, separate warm daemons, and 24 timed builds per mode. All modes used identical sources, C dialects, include paths, definitions and output names. Each pair of rounds reversed order, then rotated the starting mode. An untimed `--check` build preceded each series. Every object, archive and linked executable in every round matched the CPU reference byte for byte. Each warmup also ran the programs with `-version`.

The table gives medians in milliseconds. **C** is the sum of compiler `wall_ms` across C batches, including source reads, preprocessing and object writes. **Linked** uses one continuous clock from the first client launch through the final link. It also includes IPC, separate assembly, archiving and linking where applicable. Configuration, source inventory, daemon startup, cleanup, validation and program execution are outside the timers.

| Mode | SQLite C | SQLite linked | FFmpeg C | FFmpeg linked |
| --- | ---: | ---: | ---: | ---: |
| CPU, 32 workers | 55.47 | 91.67 | 542.46 | 1,269.23 |
| CPU, 8 (SQLite) or 28 (FFmpeg) | 55.86 | 92.26 | 541.94 | 1,272.38 |
| Metal front end, CPU codegen | **46.31** | **83.30** | 547.97 | 1,271.92 |
| `--arm-auto` | 47.72 | 84.54 | **531.52** | **1,256.56** |
| Metal parser, CPU writer | 102.40 | 139.18 | 1,435.00 | 2,161.44 |
| Full Metal | 102.93 | 140.20 | 1,452.75 | 2,174.39 |

**SQLite** was fastest with `--host-codegen`. This hybrid beat the faster CPU configuration in all 24 linked rounds, reducing median time by 9.1%. `--arm-auto` reduced it by 7.8% and won 22 rounds. In both losses, Metal wait time exceeded 29 ms, compared with a median of 3.28 ms.

**FFmpeg** was fastest with `--arm-auto`. Its C compilation time fell by 1.9% against the 28-worker CPU run (23/24 rounds faster). The linked median fell by 12.67 ms or 1.0% against the 32-worker CPU run (17/24 faster). The ranges overlap, so the gain is small enough to disappear on individual builds. With the Metal front end and CPU code generation alone, the linked median was slightly slower than CPU. Both hybrid modes beat both full GPU parser modes in all 24 linked rounds for each application.

* SQLite 3.47.2 compiled the shell and amalgamation in one request. FFmpeg 7.1 compiled 1,935 C sources in 14 requests grouped by flags and unique object basenames. The linked run also assembled 51 `.S` files through the Clang assembler, built seven archives in parallel with `ar`, and linked both `ffprobe` and `ffmpeg` via Clang. Those three steps took a median of 399, 106 and 167 ms respectively with `--arm-auto`.
* `--arm-auto` used the GPU for 1,647/3,120 SQLite functions (82,737/704,568 definition tokens) and 76,611/151,822 FFmpeg functions (2,159,280/14,319,308 tokens). Those shares are 52.8% and 50.5% of functions but only 11.7% and 15.1% of tokens. Metal handled all 8,891 SQLite declaration shapes and 1,849,899/2,336,994 FFmpeg shapes. The CPU handled 433 complete FFmpeg inputs and serialized all hybrid Mach-O objects. A separate untimed check used Clang preprocessing with the same C batches. All 1,935 adaptive FFmpeg objects matched their CPU references, with 90,453 GPU functions and 2,603,049 GPU definition tokens. Clang preprocessing disables the CPU suffix overlap.
* `--host-codegen` uses Metal for the front end and the CPU for all function bodies. Both full-parser modes covered all definition tokens and declaration shapes on Metal. Full Metal wrote every C object on the GPU, while `--host-macho` used the CPU writer. Even full Metal uses CPU work for preprocessing, type resolution, layout and orchestration. There is no host-free build.
* An exploratory CPU sweep tried 4, 8, 12, 16, 20, 24 and 32 workers on SQLite and 20, 24, 28 and 32 on FFmpeg. The linked comparison retained 32 workers and the best alternative for each workload. The reported savings use the faster CPU median in that comparison. These are warm results for this compiler and machine. They cannot establish a lower bound on CPU or GPU time.

##### Reproducing both application builds

Set `sql` to the SQLite 3.47.2 amalgamation directory and `ff` to a trusted FFmpeg 7.1 tree configured and built as in [FFmpeg and ffprobe executables](#ffmpeg-and-ffprobe-executables). The script reads the configuration with `make -nB`. Drop `--link` to measure just the C objects. Each JSON report contains individual samples, medians, batch sizes and coverage counts.

```sh
make -j8 metal
python3 scripts/bench_metal_arm64.py build/metal/gpucc --sqlite "$sql" \
    -j 32 --extra-cpu 8 --requests 24 --host --host-writer --link --report build/sqlite-linked.json
python3 scripts/bench_metal_arm64.py build/metal/gpucc --ffmpeg "$ff" \
    -j 32 --extra-cpu 28 --requests 24 --host --host-writer --link --report build/ffmpeg-linked.json
```

#### Linux comparison

On x86-64 Linux, the scalar reference built with GCC and Clang passed the backend, ARM64, parallel parser, C compatibility, NEON and daemon suites. The GCC AddressSanitizer run passed the same six suites. Both Linux compilers reproduced all 1,261,568 bytes from the 154-function Apple Silicon execution test. The Metal build also regenerated the 978-input Linux kernel archive byte for byte.

An independent object comparison used 32,769 functions with parameters `x` and `X` that collide in the local index and a nested shadow of `x`. Metal on macOS and both Linux builds produced identical 5,363,328-byte Darwin objects. Metal indexed all 1,245,223 tokens and confirmed 98,307 lookups through declaration links. On Linux with `--cpu -j 16`, 16 alternating fresh-output trials gave a median compiler wall time of 90.37 ms at `e07a12c` and 91.35 ms at `4ff2c3c`. The GPU path runs only on macOS.

```sh
python3 - <<'PY' > build/grid.i
for i in range(32769):
    print("unsigned f%d(unsigned x, unsigned X){unsigned y=x*3u+%du; {unsigned x=X+7u; y^=x;} return x+y;}" % (i, i+1))
PY
build/metal/gpucc --target=arm64-darwin --cpu -j 16 build/grid.i -o build/linux.o
# On Apple Silicon with the same grid.i
build/metal/gpucc --target=arm64-darwin --metal --check build/grid.i -o build/m3.o
# Copy both objects into the same directory
cmp build/linux.o build/m3.o
```

#### Mixed functions and embedded arithmetic

These are warm medians in milliseconds on an M3 Ultra (80 GPU cores, 32 CPU cores) comparing `d5b1b59` and `883f27c`. The comparison uses one daemon per mode, native preprocessing and 32 workers. The two full Metal builds trade places every round for 20 rounds. CPU measurements use the newer binary with `--cpu`. Each run compiles the same sources, emits the same number of functions and definition tokens, and matches the serial baseline's object bytes. A separate untimed `--check` request verifies instructions and relocations. Parse + emit includes synchronization. Compiler wall time includes preprocessing and object writes. Daemon startup, verification and byte comparisons are outside the timers.

| Application | GPU functions | Tokens in accepted intervals | Parse + emit before | After | CPU | Wall before | After | CPU | Metal wall reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zlib 1.3.1 | 194 | 12,697 | 36.551 | 13.254 | 0.308 | 46.229 | 22.959 | 8.936 | 50.3% |
| Lua 5.4.7 | 1,171 | 46,961 | 38.406 | 13.828 | 1.298 | 51.216 | 26.707 | 13.475 | 47.9% |
| SQLite 3.47.2 | 3,120 | 93,501 | 95.381 | 57.838 | 9.244 | 139.388 | 101.987 | 61.377 | 26.8% |

All three applications ran the entire definition parser on Metal in both GPU builds. None contained an eligible arithmetic tree. Scheduling accounted for the improvements. Lua accepted 191 fragments, up from 83. Its parallel token count grew from 42,671 to 46,961. The CPU remained faster on all three builds.

| One 512-term expression | Parse + emit before | After | CPU | Wall before | After | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compound assignment | 28.270 | 0.799 | 0.093 | 29.669 | 1.773 | 0.265 |
| Local initializer | 28.197 | 0.831 | 0.096 | 29.450 | 1.809 | 0.271 |
| Left side of a comparison | 28.011 | 0.772 | 0.096 | 29.145 | 1.764 | 0.276 |
| Second call argument | 28.183 | 0.816 | 0.095 | 29.492 | 1.789 | 0.272 |

| 192 functions in 32 files | Parse + emit before | After | CPU | Host per function | Wall before | After | CPU | Host per function |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compound assignment | 31.284 | 0.984 | 1.718 | 0.825 | 36.541 | 5.906 | 5.538 | 5.742 |
| Local initializer | 32.474 | 1.006 | 1.818 | 0.828 | 37.803 | 6.040 | 5.832 | 5.923 |
| Left side of a comparison | 32.046 | 0.960 | 1.748 | 0.836 | 37.261 | 6.188 | 5.678 | 5.903 |
| Second call argument | 31.854 | 0.956 | 1.758 | 0.824 | 37.146 | 5.992 | 5.527 | 5.845 |

Each new shape sums 512 terms from `(x*1u+y)` to `(x*512u+y)` and has 1,535 binary operators inside the arithmetic operand. The test requires one accepted tree per function and the exact operator count. The CPU path at `883f27c` scheduled up to 16 functions at a time. The last column in each group uses Metal with `--arm-gpu-limit 256`, which assigns each long function to a host worker individually. The test verifies that this mode parsed zero functions on the GPU. The GPU beat the default CPU parse and emit median on these four batches. The per-function host schedule was faster than the GPU on each, and CPU builds had the lowest wall time.

There are tradeoffs. Across the six previously supported return shapes the single-function parse and emit median rose by 0.002 to 0.285 ms. Median full build times improved on all six singles, but moved in both directions at 192 copies. In the fixed-token test below, median wall time changed by −5.0% to +5.3% across the five distributions. The most imbalanced case took 8.164 ms after the change and 7.752 ms before. These small differences varied across runs. A separate 12-round test of a shortcut for complete returns sped up two of the six single-function shapes and slowed down the other four, so the implementation keeps a single handoff inside expression parsing. The three real applications and all four new expression contexts improved in every paired round.

To reproduce, keep each binary next to its own client and headers. Set `before` and `after` to the compiler paths, `z` to the zlib root, `lua` to Lua's `src` and `sql` to the SQLite amalgamation directory. Run in Bash from the newer checkout with the current comparison script.

```bash
compare_gpucc_parsers() { python3 tests/metal_arm64_compare.py --requests 20 --report "build/$1.json" "${@:2}"; }
compare_gpucc_parsers zlib -DZ_HAVE_UNISTD_H -I"$z" "$before" "$after" "$z"/{adler32,compress,crc32,deflate,gzclose,gzlib,gzread,gzwrite,infback,inffast,inflate,inftrees,trees,uncompr,zutil}.c
compare_gpucc_parsers lua -I"$lua" "$before" "$after" "$lua"/l*.c
compare_gpucc_parsers sqlite -I"$sql" "$before" "$after" "$sql"/{sqlite3,shell}.c
compare_gpucc_parsers trees --trees "$before" "$after"
compare_gpucc_parsers bulk --trees --copies 192 "$before" "$after"
compare_gpucc_parsers skew --skew "$before" "$after"
```

#### Measuring nested expressions

Use separate builds of `4efeabc` and `3ec5e26` for `before` and `after`. Run the comparison script from `3ec5e26` on Apple Silicon. Keep the client and include directory beside each build.

```sh
python3 tests/metal_arm64_compare.py --trees --report build/trees.json "$before" "$after"
python3 tests/metal_arm64_compare.py --trees --copies 192 --report build/bulk.json "$before" "$after"
```

Each row uses a generated return with 512 terms. The M3 Ultra ran 11 warm rounds in alternating order with native preprocessing and 32 workers. The runner checks every object against the old CPU build, requires full function and definition-token coverage for both GPU versions, and checks the new tree and operator counts. All times below are medians in milliseconds. The parse and emit timer includes synchronization. Wall time includes preprocessing and object writes, excluding client startup and linking.

| One function | Metal parse + emit before | After | Speedup | CPU parse + emit | Metal wall before | After | CPU wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat sum | 1.523 | 0.737 | 2.1× | 0.094 | 2.662 | 2.216 | 0.263 |
| Sum inside `x + (…)` | 27.944 | 0.709 | 39.4× | 0.092 | 28.954 | 1.807 | 0.257 |
| Balanced tree | 30.429 | 0.767 | 39.7× | 0.110 | 31.536 | 1.928 | 0.314 |
| Wide literal midway | 27.326 | 0.628 | 43.5× | 0.098 | 28.345 | 1.780 | 0.267 |
| Nested double sum | 28.713 | 0.646 | 44.4× | 0.099 | 29.798 | 1.889 | 0.282 |
| Widening cast midway | 27.372 | 0.632 | 43.3× | 0.095 | 28.340 | 1.749 | 0.265 |

The second experiment compiles 192 copies across 32 files. The `--cpu` path at the time scheduled up to 16 functions per worker task. The additional control uses `--arm-gpu-limit 256`, which assigns one function per host task and retains the Metal front end. The runner verifies zero GPU-parsed functions in both controls.

| 192 functions | Metal parse + emit before | After | CPU | Host, one per task | Metal wall after | CPU wall | Host wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat sum | 1.686 | 0.852 | 1.784 | 0.823 | 5.993 | 5.541 | 6.129 |
| Nested sum | 31.232 | 0.873 | 1.741 | 0.818 | 5.897 | 5.564 | 5.776 |
| Balanced tree | 36.271 | 0.933 | 2.027 | 0.977 | 6.467 | 6.102 | 6.587 |
| Wide literal midway | 31.213 | 0.814 | 1.764 | 0.836 | 5.977 | 5.544 | 5.894 |
| Nested double sum | 32.091 | 0.846 | 1.820 | 0.853 | 5.901 | 5.471 | 5.931 |
| Widening cast midway | 31.319 | 0.821 | 1.845 | 0.835 | 5.841 | 5.468 | 5.757 |

Metal beat the default CPU parse and emit timer in all 11 paired rounds of every bulk shape. With one function per host task the medians were within 7% of Metal in either direction. The CPU won on total wall time for every shape at both sizes.

The same application commands as below produced the following results. No timed application had a qualifying return tree. The type pass ran on all three projects. Wall time changed by less than 1% each way. SQLite's parse and emit time rose in all 11 rounds. The fixed-token assignment control still showed a small cost on some shapes. With 2,048 updates in one function, parse and emit rose from 1.025 to 1.053 ms and wall time from 6.610 to 6.791 ms.

| Project | Cached type candidates | Metal parse + emit before | After | Wall before | After |
| --- | ---: | ---: | ---: | ---: | ---: |
| zlib | 1,491 | 37.032 | 36.492 | 46.613 | 46.300 |
| Lua | 5,129 | 38.356 | 38.434 | 51.501 | 51.555 |
| SQLite | 17,163 | 93.689 | 94.414 | 138.271 | 139.259 |

#### Parallel statements and expressions

Comparing `1c91c9c` with `25a03db` using the same procedure as the fixed-token experiment, the M3 Ultra compiled original C sources with `--native-pp`. Both versions parsed all definitions and wrote all Mach-O objects on Metal. The runner checked identical object bytes, function counts, token counts and declaration coverage on every request. It records each version's split separately. Both `arm_emit_ms` and `wall_ms` improved in all 11 paired rounds per project.

| Project | GPU functions | GPU tokens | Accepted fragments | Tokens in fragments | Parse + emit before, ms | After, ms | Wall before, ms | After, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zlib 1.3.1 | 194 | 57,116 | 56 | 12,697 | 47.968 | 36.980 | 57.786 | 46.722 |
| Lua 5.4.7 | 1,171 | 217,226 | 83 | 42,671 | 65.350 | 38.395 | 78.139 | 50.958 |
| SQLite 3.47.2 | 3,120 | 704,568 | 938 | 93,501 | 148.047 | 93.797 | 191.943 | 137.686 |

The baseline split only Lua, using the same 83 arms. Lua benefited from overlapping unsplit functions with workers in the first dispatch. The new scheduler also split functions in zlib and SQLite. Median parse and emit time fell 22.9%, 41.2% and 36.6% respectively. Wall time fell 19.1%, 34.8% and 28.3%. The CPU parser still leads on these projects. Use the comparison commands below with `before` at `1c91c9c` and `after` at `25a03db`.

#### Earlier full GPU parser comparison

The Metal declaration pass now checks the bytes between tokens in parallel and writes a 32-bit mask per SIMD group. The statement parser checks only the bits inside its function. Record layouts with eight or more fields use the lexer's identifier hash to select a chain, then compare the spelling of candidate names. This costs four extra bytes per field. A typedef search starts at the current binding when possible and retains a binary search for lookahead and earlier declarations. The CPU verification path keeps the scalar gap checks, linear field search and full binary search.

The M3 Ultra ran `ccaa674` and `1c91c9c` in separate daemons, alternating their order over 11 warm rounds with `--target=arm64-darwin --native-pp -j 32`. Each compiler first passed an untimed `--check`. Every timed request wrote fresh objects identical to the baseline CPU build. The comparison also required identical declaration, function, definition token, parallel block and Mach-O coverage. GPU parsing covered every emitted function and every definition token. Lua split the same 83 blocks covering 42,671 tokens in both builds.

| Project | GPU functions | GPU tokens | Parse + emit before, ms | After, ms | Wall before, ms | After, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zlib 1.3.1 | 194 | 57,116 | 50.596 | 47.775 | 60.545 | 58.088 |
| Lua 5.4.7 | 1,171 | 217,226 | 66.451 | 65.333 | 79.149 | 78.355 |
| SQLite 3.47.2 | 3,120 | 704,568 | 157.238 | 147.730 | 202.641 | 193.029 |

These medians use the compiler's `arm_emit_ms` and `wall_ms` timers. The first includes instruction generation and synchronization. At equal coverage its elapsed time fell by 5.6%, 1.7% and 6.0% respectively. SQLite improved in all 11 paired rounds, zlib and Lua in 10 each. The small Lua change has little effect on overall build time.

Build the two revisions in separate checkouts with `make metal`. Point `before` and `after` to their `build/metal/gpucc` binaries, leaving each `gpucc-client` and `gpucc-include` alongside its compiler. Set `z` to the zlib tree, `lua` to the Lua release's `src` directory and `sql` to the SQLite amalgamation. In Bash or Zsh, run the following from the newer checkout.

```sh
python3 tests/metal_arm64_compare.py --report build/zlib.json -DZ_HAVE_UNISTD_H -I"$z" \
    "$before" "$after" "$z"/{adler32,compress,crc32,deflate,gzclose,gzlib,gzread,gzwrite,infback,inffast,inflate,inftrees,trees,uncompr,zutil}.c
python3 tests/metal_arm64_compare.py --report build/lua.json -I"$lua" \
    "$before" "$after" "$lua"/l*.c
python3 tests/metal_arm64_compare.py --report build/sqlite.json -I"$sql" \
    "$before" "$after" "$sql"/{sqlite3,shell}.c
```

#### Compiler modes

In a separate run at `25a03db` the M3 Ultra compiled raw C with `--target=arm64-darwin --native-pp -j 32`. Each mode passed `--check` and produced identical objects to `--cpu`. Each value is the median `wall_ms` of 11 warm daemon requests, reversing mode order every round. This includes output writes and excludes client startup and linking.

| Project | Full Metal, ms | `--host-macho`, ms | `--arm-gpu-limit 256`, ms | `--host-codegen`, ms | `--cpu`, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| zlib | 46.496 | 46.014 | 18.619 | 9.312 | 8.816 |
| Lua | 51.107 | 50.912 | 25.101 | 14.007 | 13.282 |
| SQLite | 138.634 | 137.837 | 57.745 | 53.491 | 62.628 |

Full Metal and `--host-macho` parsed all 194, 1,171 and 3,120 functions respectively. Median wall time with Metal serialization was 0.20–0.80 ms higher on these applications. The corresponding median `macho_ms` values were 0.684, 1.072 and 1.756 ms for Metal and 0.246, 0.646 and 1.349 ms for the scalar writer. The largest cost remains statement parsing and instruction generation. With `--arm-gpu-limit 256`, Metal parsed 150, 993 and 2,528 functions, accounting for 11,143, 94,185 and 223,446 definition tokens. `--host-codegen` and `--cpu` parsed zero functions on Metal. CPU was fastest for zlib and Lua. SQLite ran fastest with `--host-codegen`.

#### Earlier measurements

Each row reports milliseconds on the M3 Ultra from resident tokenization through object assembly. The two synthetic workloads use 32 preprocessed files with equal numbers of functions. The zlib, Lua and SQLite rows use 15, 34 and two preprocessed sources respectively. Each mode ran six warm daemon requests in alternating order with `-j 32 --bench 11`. Values are medians of the six per-request medians. Input reads, pipeline startup, file writes and linking are excluded.

* Arithmetic functions return `((x * K + y) ^ (y >> 3)) + (x & 65535u)`.
* Loop functions initialize an unsigned accumulator to K, iterate over `0 <= k < y`, skip even indices, add `step(x + k)` for odd indices and return the accumulator. The prototype is `extern unsigned step(unsigned);`. Both workloads use unsigned inputs and per-function constants K starting at 5.

| Workload | Functions | Metal | Metal lexer, host parser | CPU |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | 32 | 0.677 | 0.543 | 0.488 |
| Arithmetic | 1,024 | 1.185 | 1.113 | 1.012 |
| Arithmetic | 32,768 | 2.247 | 2.472 | 2.281 |
| Arithmetic | 131,072 | 5.630 | 6.508 | 6.388 |
| Loop and external call | 32 | 1.000 | 0.567 | 0.500 |
| Loop and external call | 1,024 | 1.621 | 1.304 | 1.078 |
| Loop and external call | 8,192 | 2.062 | 1.932 | 1.760 |
| Loop and external call | 32,768 | 3.920 | 4.070 | 4.174 |
| zlib 1.3.1 | 194 | 39.391 | 1.966 | 1.881 |
| Lua 5.4.7 | 1,171 | 146.700 | 4.176 | 4.433 |
| SQLite 3.47.2 | 3,120 | 138.053 | 30.557 | 39.920 |

At `da944fe` the CPU led on small synthetic inputs. On 32,768 loop functions Metal took 6.1% less time than CPU. GPU parsing and encoding took 0.464 ms. The same stage took 37.303 ms on zlib, 143.116 ms on Lua and 113.732 ms on SQLite. One lane processes an entire function, so the longest body limits throughput. A host parser remains the faster choice for all three real workloads.

A separate cold-build probe of the original compact parser at `b2b4196` examined 74,376 live Linux x86-64 function jobs. Five complete definitions matched its call-free grammar. Six more matched direct-call syntax before prototype validation. Those counts describe the earlier parser. The Linux target continues to use its full host parser.

## What runs where

The Metal kernels compute quote and line-marker state over 32-byte tiles. A hierarchical SIMD scan propagates state across long lines. Each tile tokenizes from its first safe boundary through the next occupied tile's boundary. The scanner and keyword classifier come from `gpu_lexer.cuh`. Each tile has 16 temporary records of four bytes each for relative offset, length, flags and kind. The scanner keeps counting after the records fill. A second prefix scan assigns output slots. Four lanes per tile compact tokens and compute identifier hashes. If the interval exceeds 255 bytes or contains more than 16 tokens, one lane re-lexes it directly into those slots.

For large inputs the Metal backend estimates one token per four source bytes and retains grown buffers. Inputs up to 1 MiB have room for one token per byte. The scan supplies the exact count before compaction. If it exceeds capacity, the output kernels guard their writes and the host grows the arrays. One additional submission repeats only compaction, delimiter indexing if selected and any token restoration. The original input, macro expansion, token counts and concurrent host work are reused.

Metal matches delimiters in 64-token blocks. Each merge combines up to eight adjacent spans and pairs outstanding opens and closes without crossing translation unit boundaries. Metal converts short decimal integers. For Linux x86-64, host workers handle the remaining literals, including double precision, as well as declarations, parsing and expression lowering.

The Linux target records IR on the host. Metal selects scalar load and store instructions by C type, including signed extension, width and SSE moves. Metal also selects integer casts, addition, subtraction, multiplication, bitwise operations, variable shifts and comparisons from the C operator and promoted types. It expands conditional integer branches into a test and jump. Other operations arrive as x86 IR from the shared compiler. The GPU runs the shared x86-64 encoder over individual instructions. The encoder computes local byte and relocation offsets together in each 32-lane SIMD group. One paired scan of the group totals supplies the global offsets. A final kernel compacts the output, fixes jump displacements and adjusts relocations. During Metal lowering, host workers group symbols by linkage, estimate string table sizes and prepare the relocation maps. They defer the choice of referenced externs, final symbol addresses and alias values until the GPU supplies the code and relocation offsets. Data-only batches do the same preparation without submitting empty GPU work. The host lays out aligned code, initialized data, NOBITS sections, symbols, aliases and per-section relocation tables.

The first build packs per-file IR into a shared Metal buffer. For subsequent builds the daemon remembers instruction counts, token counts and worker times for up to 4,096 file names. It uses those estimates to start expensive units early and assign disjoint slices of the existing buffer. Workers generate every function again. When a unit outgrows its slice or its token count changes, it uses host storage. Before submitting work, the driver checks the actual lengths and repacks the batch if any live slice moved or spilled. The same mechanism works when a project spans multiple batches.

Once compilation and optional verification succeed, up to four workers write fresh output files with exclusive creation. Larger writer pools increased directory contention on the test Mac. Batches that overwrite existing files keep serial writes.

### Indexed archive output

Use one request for all members. The Linux target writes a deterministic GNU archive with a symbol index, so the linker can pull individual definitions without a separate `ranlib` pass.

The Darwin target writes a BSD archive with extended member names and a little-endian `__.SYMDEF` index. It scans the final Mach-O symbol tables for public definitions, including aliases and assembly symbols. Imports and private definitions stay out of the index. The native tests verify member offsets, lazy extraction and linking with Apple Clang. The optional zlib test links the original example with the archive of all 15 modules.

```sh
build/metal/gpucc --target=arm64-darwin --native-pp --check \
    --emit-archive build/libmath.a build/arm/square.c
```

For Linux objects and kernel benchmarks, run

```sh
build/metal/gpucc --check --emit-archive build/libanswer.a build/answer.c
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --kernel-batch 326 --jobs 32 --kernel-plan-mib 1024 --kernel-state-mib 5120 --requests 10 --steady --archive
```

The archive contains the same bytes and names as the loose objects in input order across batches. The driver rejects duplicate names, offsets beyond the 32-bit archive index, symbolic link destinations, `-o`, stage-only modes and `--bench`. A same-directory temporary file replaces the destination after a successful close. A new archive is private (0600). Replacement retains the original read, write and execute bits.

On the M3 Ultra, ten warm requests per mode in alternating order took a median **256.9 ms for 978 fresh objects** and **217.5 ms for a fresh archive** (15.3% less client time). The write stage fell from 43.4 to 5.6 ms including indexing. Each trial used the kernel configuration above and a fresh output directory. Two archives matched byte for byte. GNU `ar` extracted all 978 reference objects in manifest order and GNU `ld -r --whole-archive` gave the same output as linking the ordered objects. A second ten-pair run after adding ARM64 measured 264.4 ms for objects and 219.5 ms for an archive (17.0% less). This measures the C object build through publication. It excludes linking and boot.

### Pipelined batches

For a large object build, submit the entire input list to the daemon once. The following examples use 512 MiB batches, 32 host workers and the Linux x86-64 kernel code model.

```sh
build/metal/gpucc-client --pipeline-mib 512 -j 32 -mcmodel=kernel -mno-sse -funsigned-char build/kernel-inputs/*.i
python3 scripts/bench_metal.py build/kernel-inputs --kernel --objects --pipeline --mib 512 --requests 9 --steady --jobs 32
```

The driver keeps files in input order. It starts a new batch before adding a file that would exceed the byte target or the 512-file cap. A single large file stays intact. The target is based on source file sizes plus one separator per file. Expanded C can grow well beyond that estimate. Each batch must still fit below 1 GiB after preprocessing. Choose a target between 1 and 1023 MiB. The option requires object output and is incompatible with `--bench`. The entire argument list must fit the operating system's command line limit, and output basenames must be unique across the request.

With at least two batches, Metal alternates between two sets of buffers and command queues. In a kernel manifest build, the CPU preprocesses the second batch while the GPU runs the first front end. For subsequent submissions, while the GPU lexes and indexes the next batch, the host finishes the previous one, including any GPU code generation on its own queue. One CPU worker pool handles both stages. During token compaction Metal converts unsuffixed decimal integers up to nine digits, excluding multi-digit numbers beginning with zero. It marks the remaining numbers and character literals for the shared host parser. Workers scan for that marker before compiling each unit. The driver drains submitted work on errors and waits for all batches to pass compilation and optional checks before opening outputs. Filesystem failures during writing can still leave partial output. The CPU backend processes the same groups serially.

For a new kernel manifest request, the daemon checks each slot before preprocessing. If the previous source buffer is at least 32 MiB and the last front end finished at least 500 ms ago, it can initialize the index error flag early and tell Metal which buffers the next pass will use. This lets buffer preparation overlap header reads and macro expansion. Each such command counts toward `metal_submits`. A failed build drains the command even if it never reaches the lexer. The daemon submits no keepalive work while idle.

This mode is opt-in because both sets of Metal buffers can retain their peak capacity, and the driver keeps all completed objects until the final write. With `--pipeline-mib 512`, 512 MiB is the input target for each batch. Peak memory can be much higher. Without this option the driver keeps the original single-batch path. The benchmark script normally submits separate requests for each group. Use `--pipeline` with `--mib` to group inside the compiler instead.

### Native preprocessing

Use `--native-pp` with either backend. For example, from the project root run

```sh
h=/path/to/linux/usr/include
build/metal/gpucc-client --metal --native-pp --check -Iinclude \
  -I"$h/x86_64-linux-gnu" -I"$h" tests/c99_torture.c -o build/c99.o
build/metal/gpucc-client --metal --native-pp -Iinclude \
  -I"$h/x86_64-linux-gnu" -I"$h" tests/c99_torture.c -o build/c99.o
build/metal/gpucc-client --daemon-stop
```

Host workers splice physical lines, remove comments, record identifier positions, compile macro definitions and link conditional branches. A compact tag identifies each directive. Links connect the arms of a conditional so the worker can skip nested inactive code. The daemon caches this immutable syntax for source files and headers by absolute path. It compares the complete input bytes once per path per request. This catches same-length edits even if timestamps stay unchanged. Missing paths get checked again on the next request. The cache retains up to 256 MiB of estimated syntax and file data between requests, evicting whole shards when necessary. Stopping the daemon clears it.

When building a preprocessing plan, each worker evaluates includes and conditionals with a private macro table. Function-like and recursive expansions use the shared gpucc preprocessor on the host. For chunks containing only simple object-like replacements, a Bloom filter selects potential matches. The host sends only the definition chains reachable from those candidates. Metal compares names along hash chains using the bucket head and macro epoch at each use. This preserves redefinitions and `#undef`. A prefix scan computes replacement offsets. A second kernel emits the expanded text directly into the lexer's shared source buffer. Mixed `.i` inputs bypass expansion. The CPU backend renders the same plan in host memory. The driver generates fresh object files for every build.

With `--kernel-manifest`, workers can reuse expansions of ordinary header chunks across batches and daemon requests. Each chunk can retain up to eight variants, so one header can serve files with different macro definitions or different incoming counter values. Each variant records which macros the worker read, including names that were undefined. Each parsed macro has a process-wide numeric identity. A changed file gets new identities even when its length and timestamp are unchanged or the allocator reuses storage. Workers check every dependency against their current macro table, including absence. They also check the file path for dynamic builtins and the starting value for `__COUNTER__`, then advance the counter on a hit. When constructing plans, workers evaluate conditional branches independently. Per-file command-line definitions, chunks joined across directives, ambiguous matches and dependency logs above 256 names cause the affected expansion to run locally. The 256 MiB syntax budget includes the slot arrays. Expansion records, text and dependencies have a separate 64 MiB budget. The daemon conservatively counts both evicted expansions and reservations lost in a race and clears all variants between requests once the estimate reaches 60 MiB. A full slot or exhausted budget falls back to local expansion on a miss.

For kernel headers, the parser groups adjacent complete pieces of ordinary text up to 1 KiB. It preserves the original line offsets and stops at directives and split macro calls. One lookup validates the dependencies of the entire group. A per-file macro can therefore prevent reuse of neighboring lines as well.

The expansion cache packs text into a page-aligned buffer. Each hit contributes offsets and lengths to the input plan. Metal maps the buffer directly and uses four threads per piece to copy the selected bytes to the final lexer input. This skips both the private copy for each translation unit and its subsequent upload into the Metal staging buffer. The host renderer reads the same spans. Workers only append to the buffer while a batch is in flight. The daemon resets it between requests when it clears the expansion cache.

`pp_expansions` counts eligible host expansion attempts, `pp_reused` counts hits and `pp_reused_bytes` counts bytes from hits. `pp_retained` counts the subset of hits served by variants created during earlier requests. Hit counts can vary with worker order. In `--check` mode every hit is expanded again and checked for identical bytes and counter advancement. For multi-file plans with at least 1 MiB of text, workers also fill disjoint parts of the Metal input buffers in parallel.

This experimental path supports explicit `-I` and `-D`, quoted and angle includes, `#include_next`, direct `__has_include` probes, `#pragma once`, conditional directives, stringification, token pasting and variadic macros. It assumes x86-64 Linux and has no implicit system header search. It shares the research compiler's macro and expression limits. Builtins, pragmas and diagnostics have partial coverage. `#line` and numeric line markers in raw C are unsupported. Use the default Clang path for broader compatibility. The native path has been tested on the applications below and on one Linux 6.12.6 SMP configuration.

For an all-source Metal request the preprocessor, lexer and delimiter index normally share one command buffer. The expansion scan supplies the exact byte count directly to the lexer. The grid covers a conservative upper bound, so extra tiles produce zero tokens. The device writes each unit's terminator. While Metal runs, the host schedules compiler workers and assigns IR storage. With `--check` it also renders the reference expansion and compares the bytes after completion, before generating any code.

Mixed source and `.i` batches require a pause to read the preprocessed files into their final locations. The driver also submits preprocessing separately for `--bench`, which expands once before repeated passes, and when macro redefinitions make the expansion estimate unusually large. It waits for the exact length if the upper bound exceeds both twice the minimum expansion length and that minimum plus 1 MiB.

`pp` identifies the preprocessor. `pp_fused=1` means the expansion command time is included in `front_ms` and `gpu_ms`. In that case `pp_ms` covers planning and staging during setup and `pp_gpu_ms` is zero. With separate preprocessing, `pp_ms` also includes that command and its GPU time appears in `pp_gpu_ms`. Use client wall time to compare the two paths. `pp_candidates` counts potential macro matches, including false positives. `pp_headers` counts distinct headers read and `pp_hits` counts those with reusable syntax from earlier requests.

### Assembly and kernel code

* Simple inline instructions that gpucc translates into raw bytes stay on the normal code generation path. Functions with remaining textual assembly use the project's in-process x86 assembler. File-scope assembly and unsupported syntax go through Clang's integrated assembler targeting x86-64 Linux. A failed assembly or object merge fails the compilation. Clang never compiles a C function for this backend.
* `gpu_functions` counts functions lowered on Metal. `asm_functions` counts functions routed to host assembly. `asm_external_tus` counts translation units requiring the external assembler, including units with only file-scope directives. A single object may contain code from both paths.
* `-mcmodel=kernel` also enables reachability analysis for static helpers after constant folding. It follows calls, data references, aliases and assembly references, and inlines selected helpers for immediate constraints and constant guards. Use `-mno-sse -funsigned-char` alongside it for the tested configuration.
* The Metal driver shares preprocessor routines with CUDA. The CUDA kernels, Multi-PCH, Arch D optimizer and linker are outside this backend. GNU C and assembly support are partial. In particular, a successful object comparison checks the Metal implementation against the host implementation. Both share parsing, assembly and ELF logic. Link and execute the result on the target.

To exercise the project's assembly suites, preprocess on Linux. Preserve GNU attributes for the kernel test.

```sh
gcc -E -P -std=gnu99 -Iinclude tests/kernel_features_test.c > kernel_features_test.i
gcc -E -P -std=gnu99 -U__GNUC__ -U__has_extension -Iinclude tests/asm_torture.c > asm_torture.i

# macOS
build/metal/gpucc --check -funsigned-char -mno-sse kernel_features_test.i
build/metal/gpucc --check asm_torture.i

# Linux x86-64
cc -no-pie kernel_features_test.o -o kernel_features_test && ./kernel_features_test
cc -no-pie asm_torture.o -o asm_torture && ./asm_torture
```

## Building a kernel corpus

The measured workload used an in-tree Linux 6.12.6 x86-64 SMP build with GCC 14. To prepare a similar build in a fresh kernel source tree, start with the following commands. The measured tree also had a small union-find boot check added under `init/`.

```sh
make ARCH=x86_64 CC=gcc-14 tinyconfig
scripts/config -e 64BIT -e PRINTK -e TTY -e SERIAL_8250 -e SERIAL_8250_CONSOLE \
  -e SMP -e KERNEL_GZIP -d KERNEL_XZ -e BLK_DEV_INITRD -e BINFMT_ELF -e FUTEX \
  -e PCI -e NET -e UNIX -e INET -e PROC_FS -e SYSFS -e TMPFS -e SHMEM -e BLOCK \
  -e EXT4_FS -e DEVTMPFS -e HIGH_RES_TIMERS -e POSIX_TIMERS -e MULTIUSER \
  -e EPOLL -e EVENTFD -e SIGNALFD -e TIMERFD -e FILE_LOCKING -d DEBUG_INFO
make ARCH=x86_64 CC=gcc-14 olddefconfig
make ARCH=x86_64 CC=gcc-14 -j14 KCFLAGS=-save-temps=obj bzImage
```

### Native kernel build

Start with a **trusted, in-tree x86-64 GCC build**. The export uses Kbuild's generated headers, saved commands and archive membership. Run it once on Linux from the gpucc root. This example copies only the source dependencies into a portable directory.

```sh
tree=/path/to/linux-6.12.6
python3 scripts/prepare_metal_kernel.py --native "$tree" build/kernel-native
rsync -a --files-from=build/kernel-native/sources.list "$tree/" build/kernel-native/
```

Copy `build/kernel-native/` to the Mac, preserving relative paths. The directory includes these four metadata files.

* `kernel.tsv` lists each C input with its own include paths, forced includes, definitions and undefines. The driver reads these as tab-separated fields without invoking a shell.
* `predefs.h` captures the GCC target macros and the results of literal attribute and builtin feature probes in the dependencies. The exporter runs GCC once on a synthetic probe with `-O0`. No C translation unit goes through GCC in the export or in subsequent native builds.
* `sources.list` lists inputs to copy. Include lookup still runs on every compilation. A change in configuration, tools, dependencies or feature probes can require a fresh export. If a header is missing from the saved dependencies, use the complete configured tree with `--kernel-root DIR`.
* `objects.tsv` maps the flat object names back to Kbuild paths, for example `init__main.o` to `init/main.o`.

Build and verify every object on the Mac. The output directory must be new for `--emit`. The second command measures repeated builds in a private daemon.

```sh
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --jobs 32 --emit build/kernel-objects
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --jobs 32 --requests 9 --steady
```

For direct driver use, run the following from an object directory. Use an absolute path to the compiler and manifest. Omit `--kernel-root` when the sources are next to the manifest.

```sh
/path/to/gpucc/build/metal/gpucc-client --kernel-manifest /path/to/kernel-native/kernel.tsv \
  --kernel-root /path/to/linux-6.12.6 --kernel-batch 128 -j 32 --check
```

The manifest selects `-mcmodel=kernel -mno-sse -funsigned-char` and GCC macro locations. It accepts a single target profile, with separate macro state for each file. The driver reuses parsed headers across all batches of a request. Workers reuse angle-include lookups only while the search path stays the same. Each new request checks the source and header bytes again. Batches default to 128 files because raw C sizes poorly predict the expanded size. Lower `--kernel-batch` on smaller machines or if a batch reaches the 1 GiB expanded limit.

#### Reusing preprocessing plans

For repeated builds, add `--kernel-plan-mib 1024` to a kernel manifest request through `gpucc-client`. The budget is per daemon and defaults to zero. A plan stores the host preprocessing decisions for one source file, including literal text, spans of shared expansions and the macro chains that remain for Metal to resolve. The CPU backend can render the same plan. Lexer hints are attached separately for each submission. Every build still runs code generation, assembles ELF and writes all requested objects.

The daemon rereads the source and compares its bytes and per-file options. A source-only edit normally replaces just that plan. The compiler also checks the union of the previous include searches, including unsuccessful candidates that could now shadow a header. It invalidates all plans when a header changes, a missing candidate appears, the target profile, root or global options change, or the syntax or shared expansion cache is cleared. A C file included by another file counts as a header too. Files using clock macros, direct include probes or `#pragma once`, and files that produce preprocessing diagnostics, are replanned.

On a complete first-batch hit, Metal can start from the staged plans while the CPU validates headers. If validation fails, the driver waits for that command to finish, discards its results and retries once with the plan cache empty. No speculative tokens reach code generation. The CPU path, partial first-batch hits and `--check` validate before expansion. In `--check` mode the host reconstructs each matching plan and compares its rendered bytes with the cached copy.

`pp_plan_hits` counts reused plans, or plans compared in `--check` mode. `pp_plan_bytes` estimates retained plan storage, separate from the syntax, expansion, declaration and lexer budgets. The expansion counters count only work done in this request. A full plan hit can report zero expansion attempts. `pp_ms` includes validation time, which can overlap GPU execution.

#### Parsed header declarations

For `--kernel-manifest`, the host parser can reuse a common prefix of expanded headers before the first active line of C in the main file. It samples the input at 4 KiB intervals to find candidates in 256 KiB steps up to 2.5 MiB. On the third use of a candidate, a worker can save the parser state at the next complete top-level declaration boundary. It skips checkpoints with active packing state or file-scope assembly.

Before reuse, the compiler compares **every expanded byte** in the saved prefix and checks the compile flags and the next token's byte offset. The worker copies the saved tables and initializers into its own workspace and adjusts source offsets and function body token positions. Later declarations can modify those private copies. Every file still goes through preprocessing. Token reuse can also skip lexing part of the prefix. With `--check`, a hit also triggers a fresh host compilation without the declaration cache for byte-for-byte object comparison.

The daemon can keep frequently used checkpoints across requests with a separate 256 MiB budget for estimated snapshot storage. `decl_hits` counts files that restored a checkpoint, `decl_tokens` counts tokens skipped in the declaration pass, and `decl_cache_bytes` estimates retained snapshot bytes. Worker order can affect which prefixes fit. Previous preprocessing sizes are hints for reserving space only.

#### Reusing header tokens

The daemon can save a balanced prefix’s tokens, literal values and delimiter links with a declaration checkpoint. A file name suggests the previous checkpoint even if the source has moved or the batch order has changed. Both backends compare every expanded byte in the prefix before reuse. A changed header takes the normal lexer path. Editing a function after the prefix can still reuse the header tokens. The compiler always generates new code and writes new objects.

In a fused Metal build, the GPU checks the expanded text against the saved bytes in shared memory. A mismatch leaves the ordinary lexer cuts untouched. On a hit the token scan reserves the exact number of slots. The delimiter index sees neutral placeholders there because a complete prefix has no links to the remaining tokens. A final kernel fills those slots and adjusts byte offsets and token links. The CPU backend checks the bytes on the host and tokenizes only the suffix on a hit. `--check` independently tokenizes and indexes the full file, including restored prefixes.

The token cache defaults to 512 MiB per daemon in addition to the declaration and syntax caches. `--kernel-token-mib 0` disables it. Changing the budget resets declaration checkpoints. Standalone processes skip token storage. `lex_hits` counts files that restored tokens, `lex_tokens` counts restored tokens and `lex_cache_bytes` reports the page-rounded storage used by token records and their validation bytes. The declaration and token counters can cover the same text.

#### Reusing kernel compiler state

Use `--kernel-state-mib N` on a kernel manifest request through `gpucc-client` to retain the state immediately before function code generation. The budget is per daemon, independent of the plan and token caches, and defaults to zero. The compiler still preprocesses and tokenizes the source, using any enabled plan and prefix caches. The file path selects a candidate. Reuse requires matching compile flags, token count and **every byte of the expanded translation unit**.

A snapshot holds the declaration tables, initialized data, relocations, file-scope assembly, function jobs, constant helper results and the initial list of functions to emit. Each worker restores a private copy and adjusts source offsets and token indices to the current batch. It discovers additional live functions from the instructions it generates. A hit skips declaration parsing and helper analysis. The compiler generates fresh function IR, machine code and ELF objects on every request. In `--check` mode a hit also triggers an independent host compilation without cached declarations and a byte comparison of the objects.

`state_hits` counts complete snapshots restored and `state_bytes` estimates their retained size, including the expanded source used for validation. Inputs with active packing state or snapshots exceeding the available budget use the regular compiler path. A changed input replaces the old entry. Unused entries expire after a skipped request. Set the budget to zero on a kernel request to release all snapshots.

### GCC-preprocessed reference

From the gpucc root on Linux, run the preparation script against a trusted build. It reuses GCC options in Kbuild's saved commands, selects C members of the three main archives plus `init/version-timestamp.o`, and runs preprocessing with `-E -P -O0`. This selects unoptimized header paths consistent with gpucc. Using the original optimized `.i` files for linking left unresolved compile-time assertions in this configuration. The script writes unique basenames and a tab-separated mapping from output names to original object paths.

```sh
python3 scripts/prepare_metal_kernel.py /path/to/linux-6.12.6 build/kernel-inputs -j 12
```

Copy the resulting directory to the Mac. To generate objects in a new directory and check them against the host backend, run the following command. The batch size below targets a 512 GB Mac. Start with smaller batches on systems with less memory.

```sh
python3 scripts/bench_metal.py build/kernel-inputs --objects --kernel --jobs 32 \
  --mib 704 --emit build/kernel-objects
```

For the boot test, I substituted the resulting C objects in a separate copy of the Kbuild output using `objects.tsv`, refreshed the thin archives, linked `vmlinux` with GNU ld and rebuilt the boot wrapper with Kbuild's saved commands. The 20 assembly inputs and the outer setup and decompression code came from the reference build. Kbuild also supplied the generated headers, build string and linker script. This is a cross-build experiment for one configuration. The helper scripts stop at object generation.

## Measuring performance

```sh
# Resident input, sum of per-batch medians
python3 scripts/bench_metal.py path/to/linux-inputs --index --jobs 32 --samples 11
python3 scripts/bench_metal.py path/to/sqlite-inputs --objects --jobs 24 --samples 21

# Compare fresh processes with a private daemon, alternating traversal order
python3 scripts/bench_metal.py build/kernel-inputs --objects --kernel --jobs 32 --mib 704 --requests 5

# Repeated daemon builds with input reads and output writes
python3 scripts/bench_metal.py build/kernel-inputs --objects --kernel --jobs 32 --mib 704 --requests 9 --steady
python3 scripts/bench_metal.py path/to/sqlite-inputs --objects --jobs 24 --requests 11 --steady
```

The script groups real `.i` files into batches of approximately 128 MiB by default. Without a stage option it measures lexing. With `--requests` it starts a private daemon, checks the Metal results before timing and stops the daemon on exit. `--steady` runs consecutive traversals of each backend after an additional warmup. Add `--request-gap-ms N` to sleep for N milliseconds after cleanup and before starting each timed traversal. There is no added delay between batches in the same traversal. Each traversal includes the client process for every batch, IPC, file reads and, for `--objects`, writes. For `.i` inputs these times exclude preprocessing, transfer between machines, verification, linking and boot.

The driver reports `front_ms` through literal conversion and the selected indexing stage, `total_ms` through the last requested stage, and `gpu_ms` for GPU commands including `lower_ms` for x86 lowering. These are separate medians. `setup_ms` covers preparation and input reads. `wall_ms` covers the whole request inside the compiler including any verification, repetitions and writes. `metal_allocs` counts explicit Metal buffer allocations in the request.

`metal_submits` counts command buffers committed during the whole request, including any warmup and repeated passes. `metal_wait_ms` sums time spent inside `waitUntilCompleted` after independent host work. It can include GPU execution, queueing and the host wakeup. It overlaps with GPU and wall times. The benchmark script sums both counters over all batches in a traversal.

The driver reports `batches` per request. For multiple batches, `pipeline_ms` measures elapsed time from loading the first batch through completing the last, including any verification and excluding output writes. Stage counters sum across the batches. In the Metal pipeline, `front_ms` excludes time spent compiling the previous batch, and `record_ms` includes per-file literal conversion. `pp_fused` counts batches with fused preprocessing. Use client wall time for comparisons.

Metal code generation reports the following additional counters. Stage times are independent medians, so their sums can differ from the median total.

| Field | Measurement |
|---|---|
| `record_ms` | Declaration parsing, IR recording and any assembly work before submitting x86 lowering |
| `ir_ops`, `staged_ops` | Total operations and operations copied during final packing on the last pass. A direct rebuild has zero staged operations. |
| `stage_ms` | Buffer preparation and packing after host recording |
| `lower_wall_ms` | Elapsed lowering time including staging, submission, GPU work and waiting for completion |
| `lower_ms` | GPU command time within `lower_wall_ms` |
| `elf_prep_ms` | Host symbol ordering, name sizing and relocation map preparation within `lower_wall_ms`. This can overlap `lower_ms`. |
| `elf_ms` | Host ELF assembly and merging after GPU completion |
| `write_ms` | Object output time within `wall_ms`, outside `total_ms` |

### M3 Ultra kernel measurements from source

The Linux 6.12.6 SMP export took 1.02 seconds on the Linux workstation. The portable tree occupied about 50 MiB on the Mac with 3,210 source and header files and zero `.i` files. The original results at `23af39c` below cover nine warm client requests per backend on one 32 CPU core, 80 GPU core M3 Ultra with 512 GB of memory. Each request used 32 workers, eight batches, a fresh object directory and all 978 C inputs. Times include reading files, preprocessing, compiling and writing objects. They exclude configuration, export, transfer, verification, linking and boot.

| Backend | Source to objects (ms) | Preprocessing setup (ms) |
| --- | ---: | ---: |
| Metal | 1,086.556 | 696.988 |
| Metal with host code generation | 1,072.158 | 693.803 |
| CPU | 1,242.869 | 641.918 |

Preprocessing setup includes host planning and staging. On Metal the expansion kernels shared the front-end submission in all eight batches. The host handled includes, conditionals and complex macros. Metal resolved 1,258,331 candidate identifiers and emitted the expanded text. Each warm request reused parsed syntax for 1,926 of 2,276 header paths. The two Metal timings were close. The default Metal path took about 13% less wall time than CPU alone.

All 475,970,646 lexer tokens matched the GCC 14 `-E -P -O0` reference by spelling and order, including file terminators. All 978 Metal objects matched the existing gpucc build from those `.i` files byte for byte. The 16 translation units using Clang's integrated assembler still required it. Relinking the C objects with the reference assembly and boot wrapper reproduced the same boot image. It passed the two-CPU QEMU checks below. This measures a configured kernel's C objects. The published RTX 3090 build covers 1,648 C files in a different configuration.

#### Sharing header expansions across the kernel

I reran the saved `23af39c` binary and the new build on the same M3 Ultra, using the source benchmark command above. Both used 32 workers and eight batches of up to 128 files. Each number is a median in milliseconds across nine warm requests per backend, including writes to a fresh object directory. Preprocessing setup is part of client time.

| Backend | Previous client | New client | Previous preprocessing setup | New preprocessing setup |
| --- | ---: | ---: | ---: | ---: |
| Metal | 1,094.503 | 758.184 | 693.785 | 351.539 |
| Metal with host code generation | 1,089.626 | 749.041 | 695.859 | 354.060 |
| CPU | 1,253.914 | 976.490 | 636.438 | 352.271 |

The default Metal build took **30.7% less wall time**. Preprocessing setup fell by 49.3% with shared expansions and parallel staging together. The median request reused 7,149,886 of 7,845,687 eligible header expansions (91.1%), representing 1.32 GB of text. These bytes still pass through the lexer and the rest of the compiler for each translation unit.

The checked Metal build reproduced all 978 reference objects. The Linux host build independently matched them and the GCC-preprocessed token spellings. Relinking the Mac outputs reproduced the same boot image and passed the two-CPU QEMU checks. The five application workloads and C99 suite also reproduced their earlier objects.

#### Reusing parsed kernel declarations

I compared the saved `a9518e5` binary with the declaration cache and related parser changes on the same Mac and source export. The table shows median client time in milliseconds across nine warm requests with 32 workers and fresh outputs, including preprocessing and writes. The default is eight batches of up to 128 files. Adding `--kernel-batch 245` gives four batches for this export and needs more memory for each batch.

| Backend | Previous, 128 | New, 128 | Previous, 245 | New, 245 |
| --- | ---: | ---: | ---: | ---: |
| Metal | 761.158 | 719.807 | 723.638 | 690.006 |
| Metal with host code generation | 747.677 | 716.611 | 719.844 | 686.282 |
| CPU | 974.859 | 936.829 | 906.602 | 873.821 |

At a fixed batch size the Metal build took **5.4% less time at 128** and **4.6% less at 245**. With 128 files per batch the median request reused declarations in 627 files, skipping 167,103,840 tokens (35.1%) in the declaration pass. The median `record_ms` fell from 256.770 to 229.316 ms. This stage also includes literal conversion, IR recording and assembly. The changes include using the existing delimiter index for nested expressions, filtering repeated attempts to fold constant helpers and reserving space in preprocessing buffers.

At 245 files per batch, the median request reused declarations in 646 files and skipped 170,838,930 tokens (35.9%). Preprocessing setup still took 330.353 ms. The two Metal paths were within 4 ms of each other. These measurements cover building the 978 C objects from configured sources. Linking and boot checks ran separately.

I switched between both batch sizes and all three backends in one daemon with `--check`. Each of five traversals matched all 978 reference objects. The independent Linux host build also matched. Relinking the Mac objects reproduced the reference boot image byte for byte and passed the two-CPU QEMU checks. The five application builds and C99 suite reproduced their previous objects and passed the Linux runtime checks.

#### Token reuse and first-batch overlap

I reran the saved `5370fc6` binary and the updated compiler on the same M3 Ultra with the same configured Linux 6.12.6 SMP sources. Each cell is a median in milliseconds over nine warm client requests with 32 workers. Every request rebuilt and wrote all 978 C objects to a fresh directory. Configuration, export, verification, linking and boot were outside the timer.

| Files per batch | Compiler | Metal | Metal with host code generation | CPU |
| ---: | --- | ---: | ---: | ---: |
| 128 | Previous | 719.327 | 709.214 | 929.481 |
| 128 | Updated, default | 617.928 | 610.142 | 821.009 |
| 245 | Previous | 694.167 | 684.595 | 869.234 |
| 245 | Updated | 573.058 | 563.803 | 757.741 |
| 326 | Previous | 669.918 | 662.185 | 830.658 |
| 326 | Updated, token cache disabled | 543.088 | 537.773 | 767.860 |
| 326 | Updated | 538.970 | 534.200 | 719.049 |

The full Metal path took **17.4% less time at 245 files per batch** and **19.5% less at 326**. At 326, preprocessing setup fell from 315.770 to 252.738 ms and time waiting for Metal fell from 80.087 to 20.807 ms. The CPU now prepares the second batch during the first GPU submission. Workers also reuse multiple header expansion variants, classify special builtins once and copy literal text in longer runs. The median request reused 7,703,837 of 7,845,687 eligible expansions (98.2%).

At 326 files per batch, Metal restored 110,906,506 tokens across 430 files (23.3% of all tokens). With token reuse disabled and all other changes enabled, the Metal median was 543.088 ms. The 4.118 ms difference is small and the individual run times overlap. The CPU median fell by 48.811 ms with reuse. The old and new Metal builds spent 60.995 and 60.376 ms respectively writing objects.

To reproduce the three-batch run on a machine with sufficient memory, use the following command. Add `--kernel-token-mib 0` for the control. The 128-file default leaves more room for larger expanded headers in other configurations.

```sh
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --jobs 32 --kernel-batch 326 --requests 9 --steady
```

With `--check`, five consecutive traversals in a single daemon switched between CPU, Metal and Metal with host code generation at different batch sizes. All 978 objects matched the reference every time. A separate warm three-batch Metal run reproduced the reference boot image after linking with the existing assembly objects and boot wrapper. It passed the two-CPU QEMU checks. Same-size header edits with preserved timestamps rejected stale tokens. Suffix edits still reused the header tokens and changed the affected object. The C99 suite and five application workloads reproduced their previous objects and passed the Linux runtime checks.

#### Retaining header expansions between builds

I reran `df6bb73` and the updated compiler on the same M3 Ultra. The table gives median client time in milliseconds for nine warm requests per backend with 32 workers. Each request read the configured sources, compiled all 978 C inputs and wrote fresh objects. Both versions used four writers. The three-batch command above uses `--kernel-batch 326`. Omit that option to reproduce the eight-batch default.

| Files per batch | Compiler | Metal | Metal with host code generation | CPU |
| ---: | --- | ---: | ---: | ---: |
| 128 | Previous | 608.603 | 589.876 | 800.511 |
| 128 | Updated | 555.564 | 541.203 | 750.930 |
| 326 | Previous | 523.522 | 519.986 | 702.636 |
| 326 | Updated | 472.203 | 464.710 | 655.731 |

At 326 files per batch the Metal path took **9.8% less wall time**. Preprocessing setup fell from 251.766 to 213.817 ms. Compact directive records let all 2,276 headers stay in the syntax cache, up from 1,926. The median request reused 7,778,299 of 7,845,687 eligible expansions (99.1%) from earlier requests, representing 1.49 GB of text. The driver also spent less time releasing per-request data. Object writes were similar at 42.471 and 42.840 ms. The previous run on this machine spent about 60 ms on writes, so compare the matched runs when attributing gains.

The daemon tests cover changes to a macro in a separate header while preserving the file size and timestamp, nested conditional arms, counter variants and failure recovery. Five checked traversals across backends and batch sizes matched all reference objects. The Linux host build matched independently. Relinking the warm Metal outputs with the reference assembly and boot wrapper reproduced the same boot image and passed the two-CPU QEMU checks. Linking, verification and boot are outside the timer. On Linux, all 39 C99 cases and the five application workloads passed their runtime checks.

#### Sharing expanded text with Metal

I compared `b232d90` with the updated compiler on the same M3 Ultra using the three-batch command above and the 128-file default. Each cell gives median client time in milliseconds for nine warm requests with 32 workers. Each request reads the configured Linux 6.12.6 SMP sources and writes 978 new C objects. Configuration, manifest export, verification, linking and boot ran separately.

| Files per batch | Compiler | Metal | Metal with host code generation | CPU |
| ---: | --- | ---: | ---: | ---: |
| 128 | Previous | 565.901 | 559.071 | 765.287 |
| 128 | Updated | 495.946 | 484.460 | 690.916 |
| 326 | Previous | 489.295 | 484.057 | 668.695 |
| 326 | Updated | 426.153 | 419.858 | 597.808 |

Metal wall time fell **12.4% at 128 files per batch** and **12.9% at 326**. At 326, preprocessing setup fell from 215.552 to 143.598 ms. The updated compiler reused 2,111,557 of 2,147,005 eligible groups, covering 1,825,107,877 bytes. Grouping reduces the number of lookups, so reuse counts differ from earlier measurements. The median time waiting for Metal increased from 21.179 to 40.205 ms as less host work overlapped GPU execution. Object writes took 59.663 and 59.938 ms respectively.

The five checked builds switched batch sizes and backends in one daemon. Each build matched all 978 reference objects. The Linux CPU build also matched. Linking the 326-file Metal batches with the reference assembly and boot wrapper reproduced the reference boot image byte for byte and passed the two-CPU QEMU tests. Separate tests on both platforms exercised a complete input from shared text, physical line numbers, concurrent reuse, same-timestamp edits and a cache sweep after 60 MiB. The Linux AddressSanitizer runs, 39 C99 cases and five application workloads passed.

#### Rebuilds after a pause

Back-to-back requests measure sustained throughput. To approximate a developer pausing between builds, I also ran five requests per backend with a two-second gap on the same M3 Ultra. The table reports median client times in milliseconds, excluding the gap. The compiler stayed running and produced all 978 C objects each time.

| Files per batch | Metal | Metal with host code generation | CPU | Time waiting for Metal on the full Metal path |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 661.241 | 657.446 | 709.862 | 179.423 |
| 326 | 852.042 | 846.273 | 623.177 | 456.094 |

At `b3a4dd5`, the 128-file default was faster for interactive Metal builds and 326 files per batch was faster for continuous builds. At 326, most of the extra wall time after a pause appeared in `metal_wait_ms`, up from 40.205 ms. The timing does not identify the cause. The CPU backend at 326 was the fastest of these paused cases.

```sh
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --jobs 32 --requests 5 --steady --request-gap-ms 2000
```

#### Reducing Metal startup and token compaction costs

On the same M3 Ultra I reran `b3a4dd5` and the updated compiler against all 978 Linux 6.12.6 SMP C files with 32 workers. Each request reads the configured sources and writes fresh objects. Times are median client milliseconds over nine back-to-back builds or five builds with a two-second pause before each request. The pause, configuration, export, verification, linking and boot are outside the timer.

| Files per batch | Cadence | Previous Metal | Updated Metal | Updated Metal with host code generation | Updated CPU |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Continuous | 496.852 | 478.495 | 468.912 | 688.959 |
| 326 | Continuous | 412.638 | 387.517 | 379.785 | 601.275 |
| 128 | Two-second pause | 631.990 | 510.483 | 515.158 | 717.982 |
| 326 | Two-second pause | 825.475 | 449.256 | 435.614 | 626.876 |

With 326 files per batch, **all nine consecutive full Metal builds finished under 400 ms**, ranging from 380.873 to 397.364 ms. GPU execution fell from 188.669 to 131.133 ms and the median time waiting for Metal fell from 39.594 to 0.004 ms. Shorter GPU execution let host work cover nearly the entire wait. Median object writes took 43.099 ms before and 59.620 ms after the change.

After a two-second pause the full Metal median fell **45.6%** at 326. The previous binary spent 454.604 ms waiting for Metal and the updated one spent 28.506 ms. Median object writes were 25.473 and 60.213 ms respectively. The old paused figures are from a separate five-request control with object comparisons after each timed request. Write times varied across runs, so the previous control also differs from the earlier paused measurements above. There is still a measurable pause penalty.

On this configuration, 326 files per batch was fastest for both cadences. The default remains 128 to accommodate other kernel configurations and smaller systems. To reproduce the sustained and paused runs, use

```sh
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --kernel-batch 326 --jobs 32 --requests 9 --steady
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --kernel-batch 326 --jobs 32 --requests 5 --steady --request-gap-ms 2000
```

The checked kernel builds matched all 978 reference objects across CPU, Metal and Metal with host code generation. Linking the Mac objects with the existing assembly and boot wrapper reproduced the reference boot image and passed the two-CPU QEMU checks. Tests covered a dense input requiring larger token arrays, errors near its end, successful retry with cached header tokens and recovery from a preprocessing failure after prefetch. The Linux host build, AddressSanitizer runs, 39 C99 cases and five application workloads passed. The CUDA build was not tested.

#### Reusing kernel preprocessing plans

These are warm daemon rebuilds of all 978 Linux 6.12.6 SMP C files on one M3 Ultra using 32 workers. They include client startup, reading the configured source tree, compiling every function and writing 978 fresh objects. The timer excludes the initial build that populates the cache, configuration, export, checking, linking and boot. Each continuous result is the median of nine client requests. The paused results use five requests and exclude the two-second pause.

| Files per batch | Plan budget | Cadence | Metal (ms) | Metal with host code generation (ms) | CPU (ms) |
| ---: | --- | --- | ---: | ---: | ---: |
| 326 | Off (default) | Continuous | 371.636 | 364.067 | 580.761 |
| 326 | 1024 MiB | Continuous | 276.522 | 265.030 | 492.084 |
| 128 | 1024 MiB | Continuous | 360.847 | 348.192 | 579.789 |
| 326 | 1024 MiB | Two-second pause | 391.730 | 380.603 | 568.387 |
| 128 | 1024 MiB | Two-second pause | 418.172 | 404.100 | 625.138 |

At 326 files per batch, enabling reuse cut median Metal client time by **25.6%** on the same binary. All nine requests finished in 272.606–277.790 ms. The daemon retained about 578 MiB of plans and validated all 978 on each build. Host preprocessing and staging fell from 144.957 to 44.988 ms, while measured GPU execution stayed close to 131 ms. Validation overlaps GPU work. Median object writes were 42.883 and 42.315 ms respectively. A separate comparison against `f22ab4a` went from 392.333 to 292.478 ms, with writes of 61.398 and 60.429 ms. After a two-second pause, the median time spent waiting for Metal reached 73.423 ms.

In a copy of the tree I added a function to `init/main.c` and alternated its return value between 1234 and 5678, preserving file size and modification time. Nine full Metal rebuilds at 326 files per batch took **313.724 ms** at the median. Each reused 977 plans. Only `init__main.o` changed, and both versions matched separate standalone CPU builds with `--check`.

To reproduce the continuous comparison, run the following commands. Add `--request-gap-ms 2000` and change the count to five for the paused run.

```sh
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --kernel-batch 326 --jobs 32 --requests 9 --steady
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --kernel-batch 326 --kernel-plan-mib 1024 --jobs 32 --requests 9 --steady
```

The warm Metal build matched all 978 reference objects, as did checked builds across batch sizes and backends. Linking the warm objects with the reference assembly and boot wrapper reproduced the boot image byte for byte and passed the two-CPU QEMU checks. Tests on both platforms covered same-timestamp edits, changes to include priority, a missing required header during retry, cache limits and clock macros. The Linux AddressSanitizer runs, 39 C99 cases and five application workloads passed. CUDA was untested.

#### Kernel compiler state and decimal literals

I rebuilt the same 978 configured Linux 6.12.6 SMP C files on one M3 Ultra with 32 workers and a 1024 MiB preprocessing plan budget. Each continuous result is the median client time over nine warm requests including fresh object writes. The paused measurement used five requests with a two-second pause before each, excluded from the timer. The build regenerates all 74,376 emitted functions. The timer excludes configuration, export, verification, linking and boot.

| Build | Files per batch | Metal (ms) | Metal with host code generation (ms) | CPU (ms) |
| --- | ---: | ---: | ---: | ---: |
| `08a925e`, plans only | 326 | 291.842 | 285.119 | 520.010 |
| Updated, plans only | 326 | 277.176 | 271.821 | 510.397 |
| Updated, plans and state | 326 | 241.549 | 236.157 | 473.349 |
| Updated, plans and state | 128 | 290.986 | 283.457 | 537.368 |
| Updated, plans and state, two-second pause | 326 | 345.517 | 338.123 | 518.612 |

With 326 files per batch, **all nine continuous Metal builds finished in 238.777–247.157 ms**. The median fell 17.2% from the previous binary. With only plans enabled, moving short decimal conversion onto Metal cut the host recording stage from 163.374 to 144.269 ms. Restoring compiler state reduced it to 90.017 ms. This stage includes host literal conversion, declaration processing, helper analysis, function IR recording and assembly. Object writes took 59.805, 60.042 and 60.614 ms respectively. Median GPU execution was 133.008 ms with state reuse. Waiting for Metal took 28.953 ms during continuous builds and 98.482 ms after a pause.

The daemon retained **4.08 GiB** of state for all 978 files. To measure startup cost, I alternated five fresh daemon launches per setting with filesystem caches warm. First-request medians were 1163.856 ms with plans alone and 1208.393 ms with state storage enabled. In a separate run I alternated the return value of an added function in `init/main.c` between 1234 and 5678 while preserving file size and modification time. Nine such rebuilds took 288.679 ms at the median. Each had 977 plan hits and 977 state hits. Only `init__main.o` changed and both versions matched standalone checked CPU builds.

To reproduce the continuous comparison on a machine with sufficient memory, run

```sh
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --kernel-batch 326 --jobs 32 --kernel-plan-mib 1024 --requests 9 --steady
python3 scripts/bench_metal.py build/kernel-native --kernel-manifest --kernel-batch 326 --jobs 32 --kernel-plan-mib 1024 --kernel-state-mib 5120 --requests 9 --steady
```

All 978 objects matched the reference across backends and batch sizes in one daemon. The warm Metal objects linked with the reference assembly and boot wrapper reproduced the boot image byte for byte and passed two-CPU QEMU tests. The test suite covers reordered files, changed token bases, partial budgets, file-scope assembly, custom sections, constant helpers and fallback literal formats. Linux AddressSanitizer, 39 C99 cases and five application workloads passed. CUDA was untested.

### M3 Ultra measurements with preprocessed inputs

One M3 Ultra with 80 GPU cores, 32 CPU cores and 512 GB of unified memory, running macOS 26.6.1. CPU means gpucc's host backend on that Mac. Times below are medians in milliseconds for complete warm traversals with `--objects --steady`. The kernel used nine repetitions, three batches and 32 workers. Applications used eleven repetitions, one batch and up to 24 workers. No timed traversal allocated additional Metal buffers.

| Workload | C files | Metal | Metal with host codegen | CPU |
|---|---:|---:|---:|---:|
| Linux 6.12.6 SMP | 978 | 493.65 | 487.15 | 531.98 |
| Lua 5.4.7 | 33 | 8.08 | 7.79 | 7.21 |
| zlib 1.3.1 | 15 | 4.66 | 4.99 | 4.08 |
| SQLite 3.47.2 | 2 | 15.29 | 15.05 | 23.17 |

The kernel corpus contained 2,088,831,339 input bytes and 475,970,646 tokens including file terminators. Metal lowered 71,368 functions including 183,223 integer cast and binary operations. Another 3,008 required textual assembly, with 16 translation units invoking Clang's assembler. All 978 objects matched the host path byte for byte. The fastest measured kernel configuration used the Metal front end with host code generation. GPU lowering adds IR staging and a second command submission. Smaller jobs can favor the CPU throughout.

The QEMU boot used `-smp 2,sockets=2,cores=1,threads=1` with TCG. Three consecutive boots passed an in-kernel union-find check and ran a gpucc-built userspace init linked with static libc. Init mounted procfs and sysfs, read the kernel version, verified both CPUs online, tested fork, pipe and wait, then rebooted.

As a separate coverage test, all 981 original optimized Kbuild inputs (2,370,416,322 bytes, 505,690,342 tokens) passed token, delimiter and object comparison. Those inputs include C files outside the main link and predate the added boot check.

The GPU lowered all 4,351 functions in the three preprocessed application workloads. On Linux x86-64 the Mac-generated C99 suite passed 39/39. The inline assembly and kernel feature suites, Lua summation, zlib example, SQLite queries and integrity check passed. For the application inputs use the C99 preprocessing flags above with the following files and defines.

| Project | Sources | Additional flags |
|---|---|---|
| Lua | All `src/*.c` except `luac.c` | `-DLUA_USE_POSIX` |
| zlib | All 15 top-level C files | `-DHAVE_UNISTD_H -D_LARGEFILE64_SOURCE=1` |
| SQLite | `sqlite3.c` and `shell.c` | `-D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION` |

### Building from C source

The measurements above begin with already preprocessed `.i` inputs. To include the cost of preprocessing on macOS, run the following commands from the project root with the benchmark sources and an x86-64 Linux header tree. For these tests I copied the headers from Ubuntu's `libc6-dev` and `linux-libc-dev` packages, preserving paths relative to `/usr/include`. The Mac used Apple Clang 21 via `/usr/bin/clang`.

```sh
h=/path/to/linux/usr/include
bench_source() {
  python3 scripts/bench_metal.py --sources --requests 11 --steady --jobs 32 \
    -Iinclude -I"$h/x86_64-linux-gnu" -I"$h" "$@"
}
bench_source tests/c99_torture.c
z=benchmarks/zlib-1.3.1
bench_source "$z" -I"$z" -DHAVE_UNISTD_H -D_LARGEFILE64_SOURCE=1
l=benchmarks/lua-5.4.7/src
bench_source "$l" -I"$l" -DLUA_USE_POSIX --exclude luac.c
s=benchmarks/sqlite-amalgamation-3470200
bench_source "$s" -I"$s" -D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION
d=benchmarks/zstd-1.5.6/lib
bench_source "$d" -I"$d" -I"$d/common" -DZSTD_DISABLE_ASM -DXXH_NAMESPACE=ZSTD_ --recursive --exclude legacy
m=benchmarks/mbedtls-2.28.9
bench_source "$m/library" -I"$m/include" -I"$m/library" -D_POSIX_C_SOURCE=200112L
```

### Clang preprocessing measurements

Each timed traversal starts with an empty object directory. The preprocessor runs again on every request. To retain the checked outputs, replace `--requests 11 --steady` with `--emit` and a new output directory for each project.

| Raw source to objects | C files | M3 Ultra Metal, ms | Of which setup, ms | [Published RTX 3090, ms](benchmarks.md#1-end-to-end-compilation-time) |
|---|---:|---:|---:|---:|
| C99 torture | 1 | 19.73 | 15.06 | 15.9 |
| zlib 1.3.1 | 15 | 58.43 | 52.30 | 21.0 |
| Lua 5.4.7 | 33 | 121.65 | 113.22 | 29.5 |
| zstd 1.5.6 | 32 | 110.63 | 101.06 | 34.4 |
| mbedTLS 2.28.9 | 96 | 293.62 | 278.57 | 48.7 |
| SQLite 3.47.2 | 2 | 79.44 | 63.50 | 62.8 |

The five libraries and applications total 178 files. The sum of their Metal medians was 663.76 ms, including 608.65 ms of setup (separate medians). With the previous serial preprocessor the same Mac took 513.49 ms for Lua, 225.24 ms for zlib and 109.78 ms for SQLite. The new driver uses up to eight simultaneous Clang processes. Starting them and expanding headers still dominate on the Mac.

The RTX 3090 figures are the project's published daemon wall times. The projects, application source lists and feature defines match [the CUDA benchmark script](../scripts/bench.py). The CUDA run uses GPU preprocessing and Arch D. The Mac results in this table use Clang preprocessing, host parsing and Metal lowering. System headers, hardware, code generation and timing statistics differ. The Mac reports medians of eleven consecutive runs. The upstream script selects the run with the lowest compiler wall time from two warm application trials. The separate 567 ms RTX 3090 Linux result includes preprocessing for 1,648 C files in an expanded configuration. The earlier Metal Linux test covers 978 preprocessed files in a smaller configuration. The [source measurements](#m3-ultra-kernel-measurements-from-source) include preprocessing for that same smaller configuration. Those kernel times cannot establish a relative speedup.

All 178 Mac-built application objects passed the host comparison. Linux runtime checks covered zlib and zstd 4 MiB round trips, Lua Fibonacci, a 10,000-row SQLite query and integrity check, and the mbedTLS 16 MiB SHA-256 benchmark. The C99 suite passed 39/39.

### Native preprocessing measurements at `aaa102e`

Add `--native-pp` to the `bench_source` command above. The table compares the same compiler build with both preprocessors on the same Mac. Each daemon column reports the median of eleven consecutive warm requests per project. The standalone column uses `--requests 5` without `--steady` and measures five fresh compiler processes per project, including initialization. File system caches may be warm. The last row sums the five medians.

| Raw C to new objects, ms | Metal with Clang | Metal native | Native with Metal front end and host codegen | CPU native | Standalone Metal native | [Published RTX 3090](benchmarks.md#1-end-to-end-compilation-time) |
|---|---:|---:|---:|---:|---:|---:|
| zlib | 57.79 | 8.64 | 8.00 | 6.93 | 62.34 | 21.0 |
| Lua | 120.86 | 14.81 | 12.57 | 11.90 | 96.09 | 29.5 |
| zstd | 110.22 | 15.41 | 14.43 | 13.33 | 108.05 | 34.4 |
| mbedTLS | 289.11 | 24.44 | 23.14 | 20.51 | 134.26 | 48.7 |
| SQLite | 79.29 | 28.63 | 27.92 | 35.11 | 151.31 | 62.8 |
| **Sum** | **657.26** | **91.92** | **86.05** | **87.78** | **552.04** | **196.4** |

The native Metal daemon reduced the sum of warm build times by **86% (7.15×)** compared with the Clang preprocessing path. Across those builds the preprocessing medians summed to 39.85 ms, including 0.44 ms of Metal commands. All 852 header paths across the five projects hit the syntax cache on each warm traversal. Fresh processes had zero hits. They also paid for worker and pipeline initialization. Avoiding subprocesses and reusing syntax account for much of the gain. CPU-only builds were faster on four of the five applications. SQLite benefited from Metal. The RTX 3090 comparison has the platform, optimizer and timing differences described above.

Every one of the 178 native Metal application objects matched its Clang-preprocessed gpucc counterpart byte for byte. The Mac-built C99 suite also matched and passed 39/39 on Linux. Native outputs passed the same Linux application checks described above. The separate kernel check reproduced all 978 previously linked objects from preprocessed inputs.

### Reducing Metal code generation overhead

I compared the saved `aaa102e` executable with `0faf07d` on the same M3 Ultra. The application tests use the source lists above with `--sources --native-pp --requests 15 --steady --jobs 32`. Each request writes new objects. The kernel test uses `--objects --kernel --mib 704 --requests 9 --steady --jobs 32` on preprocessed files and overwrites the previous objects. Each compiler ran in its own session. Values are warm medians in milliseconds, including client startup, IPC, reads and writes.

| Workload | Previous Metal | Current Metal | Current Metal with host codegen | Current CPU |
|---|---:|---:|---:|---:|
| zlib | 8.57 | 8.14 | 7.64 | 6.45 |
| Lua | 14.28 | 13.94 | 11.82 | 10.79 |
| zstd | 15.47 | 14.48 | 13.85 | 12.72 |
| mbedTLS | 24.08 | 20.90 | 20.19 | 17.74 |
| SQLite | 28.39 | 27.96 | 27.92 | 34.88 |
| **Sum of five application medians** | **90.79** | **85.41** | **81.42** | **82.58** |
| Linux 6.12.6 SMP, 978 preprocessed files | 494.84 | 478.17 | 470.33 | 516.51 |

The paired scan reduced the sum of application GPU lowering times from 0.917 to 0.662 ms. The corresponding lowering wall times on the new build summed to 3.476 ms, including 0.004 ms for staging. Command submission and waiting still cost more than the encoder itself. Fresh object writes and earlier scheduling of expensive inputs also contribute to the wall time change. The Metal front end with host code generation remained the fastest configuration across the five applications and on the kernel.

Across three kernel batches, GPU lowering time fell from 2.568 to 1.427 ms. A separate warm verification recorded 4,728,525 IR operations with zero copied at final packing. All 978 objects matched the previously linked objects byte for byte. The 981 optimized inputs passed a separate differential check. The 178 application objects and C99 suite matched the previous compiler, and the Linux runtime checks passed.

### Reducing Metal submissions and waits

The five application builds each went from three command buffers to two with full Metal code generation, and from two to one with host code generation. All five used the fused path. I reran the saved `0faf07d` executable and the new driver on the same M3 Ultra using the steady daemon settings above. Times are median milliseconds per complete build with 32 workers, 15 trials for each application and nine for the kernel.

| Workload | Metal at `0faf07d` | Fused driver, Metal | Fused driver, host codegen | CPU |
|---|---:|---:|---:|---:|
| zlib | 8.141 | 7.865 | 7.305 | 6.348 |
| Lua | 13.449 | 12.485 | 11.335 | 10.940 |
| zstd | 14.856 | 13.488 | 12.968 | 12.621 |
| mbedTLS | 21.464 | 19.920 | 18.806 | 17.624 |
| SQLite | 27.945 | 27.033 | 26.878 | 34.881 |
| **Sum of five application medians** | **85.855** | **80.791** | **77.292** | **82.414** |
| Linux 6.12.6 SMP, 978 preprocessed files | 479.271 | 476.316 | 470.398 | 521.172 |

For full Metal the application sum fell by 5.9%. GPU lowering still took 3.926 ms of elapsed time for 0.602 ms of GPU execution across the five application medians. The preprocessed kernel still used two submissions per batch. Its small timing change does not measure the benefit of fusing preprocessing.

In a separate test I instrumented the three waits in `0faf07d` with the same steady clock and interleaved 21 builds per version per application. The sum of median blocked times fell from 14.874 to 11.984 ms (19.4%). The corresponding sum of client times fell from 85.297 to 81.431 ms. The difference between the two runs illustrates the variation in client and filesystem timings.

All 178 application objects and the C99 test object matched `0faf07d` byte for byte. The Linux runtime checks passed, including 39/39 C99 tests. All 978 kernel objects matched the previously linked build. The separate 981 optimized inputs passed differential checks.

### Overlapping lowering and successive kernel batches

**The Mac timer starts with preprocessed files.** This test compiles 978 Linux 6.12.6 SMP `.i` files (2,088,831,339 bytes) into 978 objects on the M3 Ultra. Each measurement includes client startup, reads and object writes. It excludes source preprocessing, transfer to the Mac, assembly-only files, linking and boot. The [published CUDA SMP benchmark](benchmarks.md#1-end-to-end-compilation-time) starts from 1,648 C files and includes preprocessing. The two kernel workloads cannot establish a GPU speed ratio.

I reran the saved `d45c29d` compiler and the new compiler with 32 workers. Each row gives median elapsed milliseconds across nine warm daemon traversals. The first two rows use separate requests per batch. The last two use one request with `--pipeline`. The CPU column processes each group serially with parallel workers inside the group.

| Input grouping | Full Metal | Metal with host codegen | CPU | Full Metal blocked time |
|---|---:|---:|---:|---:|
| `d45c29d`, three requests at 704 MiB | 478.938 | 469.525 | 522.684 | 190.392 |
| New driver, three requests at 704 MiB | 472.897 | 466.695 | 521.284 | 184.703 |
| One request, three 704 MiB batches | 351.958 | 343.366 | 494.854 | 65.642 |
| One request, four 512 MiB batches | 339.464 | 331.279 | 510.210 | 47.966 |

With the original grouping the median combined time for lowering and final ELF assembly fell from 11.944 to 8.329 ms. The same change had little effect on the five raw C applications. Their summed Metal medians were 81.285 and 81.207 ms over 15 trials per application.

The 512 MiB pipeline cut full Metal client time by 29.1% relative to the saved compiler. This includes the effect of fewer client requests and a different batch size. In a separate control using one request, four equal-target batches and the same per-unit literal conversion, waiting for each front end before starting host compilation took 461.923 ms. Overlapping the stages took 338.517 ms across 12 warm trials.

All 978 objects matched the previously linked kernel objects byte for byte on both Metal paths. The full Metal rebuild recorded 4,728,525 IR operations with no copies at final packing. The separate 981 optimized inputs passed differential checks. The 178 application objects and the C99 test object matched `d45c29d` when built with 1 MiB batches. All application runtime checks and 39 C99 tests passed on Linux.
