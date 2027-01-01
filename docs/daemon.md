# Resident Daemon Mode & `gpucc-client`

Cold-starting a CUDA process incurs ~150–300 ms of driver/context initialization, VRAM pool reservation, and CRT/DSO symbol scanning. For fast edit-compile-link loops and multi-target build graphs, `gpucc` includes a persistent daemon (`gpucc --daemon`) and a zero-CUDA pure-C thin client (`build/gpucc-client`, ~20 KB) with **`< 0.3 ms`** Unix-socket IPC latency and built-in anti-deadlock timeout watchdogs.

---

## Usage

### Automatic (via `gpucc-client`)

`build/gpucc-client` automatically spawns a background `gpucc --daemon` on first use and reuses it across subsequent compile and link invocations:

```bash
# First call starts the daemon automatically; subsequent calls reuse hot VRAM & linker caches
./build/gpucc-client -O3 hello.c -o hello
./build/gpucc-client -O3 --profile --outdir /tmp/objs src/*.c

# Stop the background daemon when done
./build/gpucc-client --daemon-stop
```

### Explicit / Isolated Socket Control

For parallel test runners or isolated benchmark harnesses, run dedicated daemons on explicit Unix domain sockets:

```bash
# Start daemon manually on a custom socket
./build/gpucc --daemon --daemon-sock /tmp/my_gpucc.sock &

# Send compile+link jobs to that daemon
./build/gpucc-client --daemon-sock /tmp/my_gpucc.sock -O3 app.c -lm -o app

# Or via environment variable
GPUCC_DAEMON_SOCK=/tmp/my_gpucc.sock ./build/gpucc-client -O2 -c foo.c -o foo.o

# Stop the daemon cleanly (releases VRAM & unlinks socket)
./build/gpucc-client --daemon-sock /tmp/my_gpucc.sock --daemon-stop
```

---

## What Stays Cached Across Builds

The resident daemon maintains sound `mtime` + `size` + `inode` + directory-validated caches across the entire compile-and-link pipeline:

1. **CUDA Context, Shared Async Memory Pool & Double-Buffered Pinned Slabs (`cudaDeviceGetDefaultMemPool`)**:
   - Eliminates cold driver startup, `cudaMalloc` page-fault overhead, and multi-megabyte host `mmap`/`munmap` TLB-shootdown storms. Both the GPU preprocessor (`pp_ensure_pooled`) and backend (`ad_ensure_pooled`, `RegAllocWarpScratch`) share a persistent async memory pool (`ReleaseThreshold = UINT64_MAX`) paired with reusable double-buffered pinned host staging slabs (`s_wide_pinned[2]`, `s_mini_pinned[2]`, `s_mini_ctrl_pinned`, and `BzImageCache`) so warm waves up to `1,473` kernel TUs incur **zero OS page-table teardown**.
2. **Host/GPU VFS & Immutable System-Header Cache (`src/host/vfs/vfs_cache.cpp`)**:
   - Mutable project headers and `.c` sources are strictly `stat()`-validated, while immutable `/usr/include` and builtin system header closures skip redundant syscall probes (`HostVFS+H2D` drops from `1.47 ms` to **`0.01–0.04 ms`** on single-TU builds).
3. **Incremental Header-Suffix Pass 0, 6-Level `p1hdr` & Multi-PCH Snapshots (`src/frontend/preprocess/`, `src/backend/arch_d/multi_pch.cpp`)**:
   - Standard glibc header trees (`44/44` headers up to 6 `#include` levels deep) stay pre-indexed and pre-expanded in VRAM. Editing or compiling a new `.c` file sharing the same header closure runs a 5-kernel incremental `fid=0` Pass-0 rebase in **`~0.57–0.70 ms`**.
   - On multi-TU builds (`>= 16` TUs), automatic Multi-PCH header snapshots (`K` up to `20`) keep preprocessed and declaration-parsed header environments hot in VRAM (`0.00 ms` warm PCH cost on `zstd` and Linux 6.12.6).
4. **Userspace Linker CRT & System DSO Symbol Cache (`src/daemon/daemon_link_cache.cpp`)**:
   - `UserspaceLinkerCache` caches parsed `Scrt1.o` / `crti.o` / `crtbeginS.o` / `crtendS.o` / `crtn.o` sections and dynamic symbol export tables of `libc.so.6`, `libm`, `libpthread`, and `ld-linux-x86-64.so.2`, cutting warm ELF64 executable linking from `6.65 ms` to **`0.37–0.50 ms`**.

---

## Flags & Environment Variables

| Flag / Variable | Effect |
|---|---|
| `GPUCC_DAEMON=1` | Route `gpucc` invocations through the resident daemon |
| `--daemon-sock <path>` / `GPUCC_DAEMON_SOCK=<path>` | Override default Unix socket (`/tmp/gpucc_daemon_<uid>.sock`) |
| `--daemon-stop` | Cleanly shut down the daemon listening on the target socket |
| `--timeout-ms <N>` / `GPUCC_TIMEOUT_MS=<N>` | Socket deadline in `gpucc-client` (default `30000` ms); auto-`SIGKILL`s a wedged daemon PID and exits `124` |
| `--profile` | Print per-stage GPU & host wall-clock timings (`HostVFS+H2D`, `PP`, `Decl`, `ParseIR`, `OptRA`, `Lower`, `ELF`, `Link`) |
| `GPUCC_TRACE=1` | Emit sub-pass GPU event & `clock64()` trace breakdowns (`sroa`, `ltco`, `unr`, `cfg`, `cmov`, `ra`, `post`, `simd`) |
| `GPUCC_INCLUDE_DIR=<dir>` | Override built-in C99/C11/C23 compiler header directory |
| `GPUCC_NO_PCH=1` | Disable automatic Multi-PCH |
| `GPUCC_MAX_PCHS=<N>` | Cap the number of Multi-PCH anchors (`0–32`) |
| `GPUCC_NO_ICF=1` | Disable cross-TU GPU Identical-Code-Folding |
| `GPUCC_SOLO_SMS=<N>` / `GPUCC_SOLO_DRAIN=<N>` | Override dedicated 1-warp/SM `Solo-SM` count and LPT straggler drain depth in `ParseIR` |
| `GPUCC_PAR_MIN_TOKS=<N>` | Minimum function token count for 32-warp `PAR_SWITCH`/`PAR_SEQ`/`PAR_IF` intra-function splitting |
| `GPUCC_NO_INPROC_ASM=1` | Force external GNU `as` instead of zero-fork in-process Mini-GAS |
