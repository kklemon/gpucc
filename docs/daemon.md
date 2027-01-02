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

# Drop-in CC=gpucc-client replacement for CMake + Ninja or Make (GPU .d depfiles + GPU -shared .so linking)
CC="$PWD/build/gpucc-client" cmake -S /path/to/repo -B /tmp/build_repo -G Ninja -DBUILD_SHARED_LIBS=ON
ninja -C /tmp/build_repo -j16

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

## What Stays Cached & Coalesced Across Builds

The resident daemon combines a multi-tier VRAM + `/dev/shm` persistent cache hierarchy with concurrent `-c` IPC micro-batching:

1. **Lazy `cudaLimitStackSize` Escalation, Shared Async Memory Pool & Double-Buffered Pinned Slabs**:
   - Initializes CUDA threads with a compact `16 KB` frontend stack (`ensure_cuda_stack_size`, escalating lazily to `20 KB` for `Decl` and `56 KB` for `ParseIR` only when uncached functions compile) and defers loading the `1.90 GiB` Arch-D `GpuPchContext` slab whenever `GpuTuElfCache` hits — saving **~4.35+ GiB VRAM** on cached builds.
   - Both the GPU preprocessor (`pp_ensure_pooled`) and backend (`ad_ensure_pooled`, `RegAllocWarpScratch`) share `cudaDeviceGetDefaultMemPool` (`ReleaseThreshold = UINT64_MAX`, accounted via `gpu_arch_d_reusable_vram_bytes()`) paired with reusable THP/double-buffered pinned host staging slabs (`s_wide_pinned[2]`, `MiniPackAsyncState`, `VramLinkArena`), incurring **zero OS page-table teardown** across `1,473`-TU waves.
2. **4-Slot LRU `DaemonVfsSnapshot` with Linux `inotify` + Parallel `O_PATH`/`fstatat` Validation (`src/daemon/daemon_state.cpp`, `src/host/vfs/vfs_cache.cpp`)**:
   - Arms Linux `inotify` watches on tracked source/include directories with multi-threaded directory-grouped `O_PATH`/`fstatat()` fallback, validating all `1,473` Linux kernel TUs and header closures in **`0.11 ms`** (`0.01 ms` on single-TU builds).
3. **4-Slot LRU `DaemonPchSlot` (`K` up to `56`) & Two-Tier `/dev/shm` WC-DMA Persistent Cache (`src/host/vfs/persistent_cache.cpp`)**:
   - Persists validated VFS snapshots (`.gvfs`), Pass-0 + `PpPchState` macro tables (`.gpp0`), 2-way `p1hdr` header expansion caches (`.gpphc`), and up to `56` critical-path & tail-shaving Multi-PCH `TuEnv` slabs (`.gpch`) in `/dev/shm/gpucc_cache` (L1 tmpfs, plus opt-in `/var/tmp/gpucc_cache` L2) via a 4-stream Write-Combined (`cudaHostAllocWriteCombined`) pinned GDDR6X DMA engine (`0.00 ms` warm daemon PCH cost; standalone cold `linux_boot_ext_1648` reduced from `1.95 s` to `0.64–0.87 s`).
4. **Post-Preprocessor 256-Thread SMEM GPU Merkle-SHA256 TU ELF Cache (`src/driver/tu_elf_cache*`, `src/backend/arch_d/hybrid_finalize.cpp`)**:
   - Runs full VFS validation and full GPU preprocessing on every invocation, then hashes every preprocessed byte + compiler binary ABI salt + `compile_flags` + per-TU PCH signature on GPU (`~0.4 ms` across `1,473` TUs). Hits map zero-copy into VRAM + host slabs (backed by wanted-digest-filtered `/dev/shm` `.gtup` packs and 32-shard 128-bit Mini-GAS/Merged-ELF caches); partial incremental hits recompile only modified TUs in a compact sub-wave.
5. **Concurrent `-c` / `-c -MD` IPC Micro-Batcher (`src/daemon/daemon_ipc.cpp`)**:
   - Coalesces up to 64 concurrent `gpucc-client -c` compile requests — including Ninja/CMake per-TU `-c -MD/-MMD -MF <out>.d -MT/-MQ <target> -o <out>.o` invocations — arriving simultaneously over the Unix domain socket into unified multi-TU GPU waves (`make -j33` Lua 5.4.7 drops from `715.5 ms` to **`73.9 ms` cached / `193.2 ms` uncached**, **`9.7×`** faster, and `ninja -j16` builds 115-TU `mbedTLS` and `yyjson` at up to **`162×`** `gcc` speed).
6. **Userspace & Kernel Linker Caches (`src/daemon/daemon_link_cache.cpp`, `src/linker/kernel/gpu_kernel_link.cu`)**:
   - `UserspaceLinkerCache` caches parsed CRT startup objects and system DSO symbol exports (`0.37–0.60 ms` warm userspace links), while `DaemonLinkCache` and a 32-shard 4-lane full-content 128-bit `ParsedObj` cache keep external `.o`/`.a` inputs and parsed ELF metadata hot across kernel links (`27.5 ms` Linux UP / `48.8 ms` Linux SMP total compile+link+`bzImage`).

---

## Flags & Environment Variables

| Flag / Variable | Effect |
|---|---|
| `GPUCC_DAEMON=1` | Route `gpucc` invocations through the resident daemon |
| `GPUCC_DAEMON_BIN=<path>` | Explicit `gpucc` binary path spawned by `gpucc-client` when auto-starting a daemon |
| `--daemon-sock <path>` / `GPUCC_DAEMON_SOCK=<path>` | Override default Unix socket (`/tmp/gpucc_daemon_<uid>.sock`) |
| `--daemon-stop` | Cleanly shut down the daemon listening on the target socket |
| `--timeout-ms <N>` / `GPUCC_TIMEOUT_MS=<N>` | Socket deadline in `gpucc-client` (default `30000` ms); auto-`SIGKILL`s a wedged daemon PID and exits `124` |
| `--profile` | Print per-stage GPU & host wall-clock timings (`HostVFS+H2D`, `PP`, `Decl`, `ParseIR`, `OptRA`, `Lower`, `ELF`, `Link`) |
| `GPUCC_TRACE=1` | Emit sub-pass GPU event & `clock64()` trace breakdowns across VFS, PP, PCH, TU cache, `D0`–`D4`, and linkers |
| `GPUCC_INCLUDE_DIR=<dir>` | Override built-in C99/C11/C23 compiler header directory |
| `GPUCC_NO_CACHE=1` / `GPUCC_COLD_CACHE=1` | Disable all persistent `/dev/shm` + TU caches (`NO_CACHE`) or force cold cache bypass (`COLD_CACHE`) |
| `GPUCC_CACHE_DIR=<dir>` / `GPUCC_ENABLE_L2_CACHE=1` | Override `/dev/shm/gpucc_cache` L1 directory or opt into `/var/tmp/gpucc_cache` L2 mirroring |
| `GPUCC_NO_TU_CACHE=1` | Bypass the post-Preprocessor GPU Merkle-SHA256 TU ELF cache (run full uncached `Lexer` -> `ELF` pipeline) |
| `GPUCC_NO_MICROBATCH=1` | Disable `daemon_ipc.cpp` concurrent `-c` request micro-batching |
| `GPUCC_NO_PCH=1` / `GPUCC_NO_COMP_PCH=1` | Disable automatic Multi-PCH (`NO_PCH`) or disable composite/tail-shaving PCH synthesis (`NO_COMP_PCH`) |
| `GPUCC_MAX_PCHS=<N>` | Cap the number of Multi-PCH anchors (`0–96`, default up to `56` on `>= 1,000`-TU builds) |
| `GPUCC_NO_ICF=1` | Disable Cross-PCH / cross-TU GPU Identical-Code-Folding |
| `GPUCC_NO_LEAN=1` / `GPUCC_ENABLE_LEAN=1` | Disable SIMT `parse_lean` (`NO_LEAN`) or force-enable it even at `-O2+` (`ENABLE_LEAN`) |
| `GPUCC_STACK_SIZE=<bytes>` | Override lazy `cudaLimitStackSize` (`4096–131072`) |
| `GPUCC_NO_ELASTIC_BATCH=1` | Disable free-VRAM-aware elastic wave batch downsizing |
| `GPUCC_SOLO_SMS=<N>` / `GPUCC_SOLO_DRAIN=<N>` | Override dedicated 1-warp/SM `Solo-SM` count and LPT straggler drain depth in `ParseIR` |
| `GPUCC_PAR_MIN_TOKS=<N>` | Minimum function token count for 32-warp `PAR_SWITCH`/`PAR_SEQ`/`PAR_IF` intra-function splitting |
| `GPUCC_NO_INPROC_ASM=1` / `GPUCC_NO_MINIGAS_CACHE=1` | Force external GNU `as` (`NO_INPROC_ASM`) or bypass sharded 128-bit Mini-GAS `/dev/shm` cache |
| `GPUCC_NO_GPU_BZIMAGE=1` / `GPUCC_NO_KLINK_PARSE_CACHE=1` | Use 32-thread CPU `bzImage` fallback or disable 4-lane 128-bit `ParsedObj` kernel-link cache |
| `GPUCC_STRICT_GPU_LD=1` | Fail hard instead of falling back to host `cc`/`ld` if any userspace link request (`-shared`, `-pie`, `-r`, executable) cannot be linked natively by `gpucc-ld` |
| `GPUCC_FORCE_GPU_USER_LD=1` | Force the 82-SM GPU relocation patching kernel (`k_patch_relocs`) in `userspace_linker.cpp` even on small userspace binaries/shared libraries |
