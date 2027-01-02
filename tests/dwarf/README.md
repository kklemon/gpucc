# DWARF Debug Symbols, GDB, Addr2line & Profiling Test Suite (`tests/dwarf/`)

End-to-end automated conformance suite for DWARF debug info generation, linking,
`readelf` structural validity, `-fcompare-debug` bit-identical `.text` codegen,
`addr2line -f -e` multi-TU/header/`#line` resolution, headless `gdb -batch`
debugging, C type-system DWARF coverage, `objdump -d -S` source interleaving,
and statistical `ITIMER_PROF`/`SIGPROF` (`REG_RIP`) source-line profiling.

## Usage

```bash
# Golden reference validation on GCC and Clang
python3 scripts/run_dwarf_tests.py --compiler gcc --opt-levels O0,O1,O2,O3,Os --jobs 8
python3 scripts/run_dwarf_tests.py --compiler clang --opt-levels O0,O2,O3 --jobs 8

# Validate gpucc / gpucc-client (with isolated private daemon socket)
python3 scripts/run_dwarf_tests.py --compiler gpucc-client --opt-levels O0,O1,O2,O3,Os --jobs 8 --verify
```

## Fixtures
- `basic_single.c`: Single-TU loops, switch, structs, FP, and vectorizable loop.
- `compare_debug_algos.c`: Dense jump-table switch, SIMD-vectorizable SAXPY/dot, FP struct integration, CRC loop for `-fcompare-debug`.
- `main_tu.c`, `math_tu.c`, `virtual_line.c`, `include/inline_hdr.h`: Multi-TU program with header functions, `#line 700 "virtual_gen.c"`, duplicate `static local_helper` names across TUs, `&&label`, and `__builtin_return_address(0)`.
- `gdb_debug_main.c`, `gdb_debug_helper.c`, `include/gdb_types.h`: Multi-TU headless GDB breakpoint, backtrace, arguments/locals/globals/statics, and stepping (`next`/`step`/`finish`) suite.
- `types_dwarf.c`: Exhaustive C type system (`char`..`__int128`, `_Bool`, pointers, `const`, `typedef`, 1D/2D arrays, self-referential `struct Node`, `union Value`, bitfields, `enum Status`, function pointers).
- `profile_hotspots.c` & `pc_sampler_preload.c`: Unprivileged 2,000 Hz `ITIMER_PROF`/`SIGPROF` `REG_RIP` statistical source-line profiler (both in-process and `LD_PRELOAD`) + `objdump -d -S` verification.
