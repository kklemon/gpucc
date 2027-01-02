# GPUCC next generation — a plan for another 10× on Linux

## What counts as another 10×

The goal is to reduce the time from invoking gpucc to having **both a usable `vmlinux` and a bootable `bzImage`** on the same RTX 3090. Start with Linux 6.12.6 SMP. Keep the existing flags, Kbuild input order, non-C objects, linker script, kallsyms, exception-table sorting and packaging. Time the entire client process, including IPC and output creation. Report ELF validation and QEMU boot separately.

There are two distinct 10× goals. **43.53 ms** would recompile all C translation units (TUs) with a warm daemon. **4.88 ms** would recreate both outputs for an unchanged request. A third measurement, the latency of a real edit, tells us how useful the system is during development. A hit on a saved final image only counts toward the unchanged case.

This plan uses commit `fd0faad` and the single-command Linux table in [benchmarks.md](benchmarks.md). The measured baseline already includes the first 10× improvement. The budgets below are hypotheses to test. Commands marked **available today** use the existing code. The task IDs, new interfaces, counters and scenarios describe work to implement.

[Assignments](#agent-handoff) · [Time budgets](#full-recompile-budget) · [Baseline commands](#commands-available-today) · [Scenarios](#scenario-contract-for-a) · [Tests](#focused-checks-by-owner) · [Handoff report](#agent-report-template)

## Agent handoff

Give each agent one row. Start **A** first. **D, E, F, G and H** can collect traces, build small tests and prototype in parallel using the current interfaces. **B** can start on dependency validation and **C** on file publication. Coordinate their first integration through A. Defer **I** until the compute and transfer costs are measured again.

> Take task **[ID]** in `docs/GPUCC_NEXT_GEN.md`. Read the benchmark contract, your linked section and the release checks. Implement the first patch in your row, with the old path selectable. Add a failing regression test first where possible. Prove that the new path and its fallback both run. Report the correctness results and the paired measurements using the handoff template. If the evidence rules out the next step, document the measured limit and the next viable experiment. Keep the workload unchanged.

| ID | Owner and instructions | First reviewable patch | Evidence before expanding scope |
|---|---|---|---|
| A | [Benchmark and integration](#2-land-instrumentation-and-edit-tests-first-p0) | Pair wall times and profiles, report effective flags, add path assertions and edit runner | Detect an intentionally wrong cache mode and a stale artifact |
| B | [TU reuse and invalidation](#31-look-up-objects-before-preprocessing) | Observe manifest predictions, then skip PP for a validated exact repeat with a fresh link | Zero PP visits on a hit, no false reuse after an edit or eviction |
| C | [Image replay](#32-cache-completed-images-and-measure-output-costs) and [incremental linking](#33-add-a-persistent-incremental-kernel-linker) | Measure publication cost, then replay an immutable pair using B's validated identity | Both files match after deletion or mutation. Only then patch fixed-layout edits |
| D | [ParseIR and inlining](#41-multi-lane-parseir-and-inline-helper-reuse-p1) | Measure time by bailout and job class, then handle one expensive class | Lower ParseIR and full wall time including retries, unchanged behavior |
| E | [Declarations and reachability](#42-parallel-declaration-analysis-p2) | Compare prescan boundaries to the ordered cursor, then parallelize one proven class | Identical symbol and type results, less serial time across the longest TUs |
| F | [PP, shared headers and lexing](#43-shared-semantic-headers-and-frontend-traffic-p2) | Count duplicate post-PCH spans with validated context, then share tokens for one safe class | Measure unique bytes, physical token writes and peak memory. Pass provenance tests |
| G | [Compiler-to-linker handoff](#44-direct-compiler-to-linker-handoff-p2) | Emit and compare section, symbol and relocation views alongside ELF | Zero unexplained differences, then fewer bytes staged and lower wall time |
| H | [GPU packaging and output](#34-transfer-the-kernel-payload-once) | Prove stored-block scatter/gather writes on the CPU, then eliminate the redundant GPU download | Both files identical, one bulk payload download, better pair completion time |
| I | [Scheduling](#45-pipeline-batches-and-reduce-synchronization-p3) and [startup](#46-cold-startup) | Measure the longest wait, then remove one synchronization or defer one unused allocation | Repeatable wall improvement with stable p95, memory and output |

### Coordination and interfaces

- **A owns the shared interfaces.** Land the profile fields, protocol, switch parsing and benchmark schema once. Other agents supply small instrumentation patches and test fixtures. Coordinate edits to `CMakeLists.txt` and common headers through A. Start from the same commit, in separate branches or worktrees, with private build, scratch and report directories. Share no running daemon. Serialize timing and high-memory tests on each GPU, including CTest runs in different worktrees.
- **B owns cache lookup in `wave_runner.cpp`.** B publishes a validated request generation, an ordered list of owned object handles and a dirty set. C consumes the generation only after validating its own additional link inputs. F supplies dependency and context records. I changes scheduling separately. Put the implementations in separate modules and keep call sites small.
- **Split `arch_d_driver.cpp` by function.** E owns `run_d0_decl_pass` and `run_d0_bfs_classify_sort`, D owns `run_d1_parse_to_ir` and G owns `run_d4_emit_elf_and_d2h`. E and F agree on immutable header IDs and mutable per-TU storage before either changes the environment layout.
- **Split link work by phase.** G owns object ingestion and the view in `gpu_link_bridge.hpp`. C owns retained layout, invalidation and replay. H owns the final device-to-host (D2H) transfer and writer. Agree on ID lifetime, completion events and who releases each allocation. First test C against the normal ELF path and H against the full linker. Integrate with G only after parity.
- **Isolate experiments.** A should add a request-scoped `GPUCC_EXPERIMENTS` list, initially empty, with independently selectable features such as `manifest`, `replay`, `patch`, `parse`, `inline`, `decl`, `headers`, `views`, `writev`, `pipeline` and `startup`. Reject unknown names, validate dependencies and report the effective set. Reserve `none` to force the original paths even after defaults change. Keep performance switches out of the semantic cache key only after proving output equivalence.

### Integration checkpoints

These are whole-system median targets, separate from the acceptance test for any one patch. At each checkpoint rerun [the baseline](#1-establish-a-reproducible-baseline) and [the release checks](#5-verify-correctness-and-decide-what-ships). Reallocate the remaining budget using measured time on the critical path.

| Round | Warm full build | Integration order | Separate test for edits and replay |
|---|---:|---|---|
| 1 | ≤150 ms | A, costliest parser cases and repeated inline work, first declaration speedups, G and H prototypes | B exact hits, C verified replay, aim for ≤10 ms unchanged |
| 2 | ≤75 ms | Broaden D, combine E and F, enable validated G inputs, retain H if faster | Per-closure invalidation and fixed-layout patches, aim for ≤30 ms leaf and ≤75 ms subsystem |
| 3 | ≤43.53 ms | Attack the remaining long jobs and transfers, then test I against the best single wave | Aim for ≤4.88 ms unchanged, ≤10 ms leaf and ≤25 ms subsystem |

P0, P1, P2 and P3 below indicate implementation priority. Start long-lead investigations early. A missed checkpoint calls for a new profile and scope decision before investing further.

## Baseline and proposed milestones

The fixture named `linux_boot_ext_1648` contains **1,473 C inputs and 23 prebuilt non-C objects** in the recorded run. It has 62.29 million tokens after precompiled header (PCH) selection and 117,187 live functions. The target name is historical. Record the actual counts. The older 498.2 ms result in the [kernel walkthrough](linux-kernel.md) predates the TU object cache.

| Scenario | Recorded best wall | First milestone | Stretch goal |
|---|---:|---:|---:|
| Unchanged, daemon warm, outputs removed | 48.82 ms | 10 ms | 4.88 ms |
| One live function edited | Measure first | 30 ms | 10 ms |
| One subsystem header edited | Measure fan-out first | 75 ms | 25 ms |
| Full C recompile, daemon and PCHs warm, TU cache off | 435.29 ms | 150 ms | 43.53 ms |
| Standalone process, full compilation | 1,782.5 ms | 750 ms | 250 ms |

The published results are **best of five**. Use fresh paired medians for new speedup claims and also publish p95 and best. Treat the absolute goals above as proposed median budgets. The published standalone result with the TU cache enabled was 869.8 ms. A new process may still read persistent caches. Measure empty persistent caches separately. If measuring time to the first response from a newly launched daemon, label it separately from standalone startup.

### Full recompile budget

| Stage | Full recompile | Unchanged | Proposed full budget | Approx. reduction needed |
|---|---:|---:|---:|---:|
| Preprocessing (PP) | 17.91 ms | 15.56 ms | 3 ms | 6.0× |
| Lexer and structural indexing | 15.61 ms | 0 | 2 ms | 7.8× |
| Declaration analysis, reachability and sort | 110.07 ms | 0 | 6 ms | 18.3× |
| Parse to IR | 222.89 ms | 0 | 15 ms | 14.9× |
| Optimization, register allocation, lowering and ELF | 11.79 ms | 0 | 5 ms | 2.4× |
| Link and package | 38.30 ms | 30.55 ms | 9 ms | 4.3× |
| Approximate residual | 18.72 ms | 2.71 ms | 3 ms | 6.2× |
| **External wall time** | **435.29 ms** | **48.82 ms** | **43 ms** | **10.1×** |

### Where the target can fail

- **The whole compiler must change.** Declaration processing and ParseIR account for about 76.5% of the recorded wall time. Making both 10× faster leaves `102.33 + 332.96 / 10 = 135.63 ms`, about 3.21× overall. Even eliminating them caps the gain at about 4.25× with other costs fixed. PP and linking alone exceed 43.53 ms. On unchanged builds those two stages account for about 94% of wall time.
- **Measure parser time coverage.** For a fraction `f` of baseline ParseIR time sped up by `s`, estimate `222.89 × (1 − f + f/s) + overhead_ms`. Even at an optimistic `s = 32` and zero overhead, meeting 15 ms requires about 96.3% coverage by time. Count queueing, retries and slow jobs. If the measured bound misses the goal, remove work such as repeated inline parsing before tuning occupancy further.
- **Measure physical token traffic.** Processing 62.29M tokens in 2 ms requires 31.15 billion tokens/s. At the recorded average rate the same budget covers only about 7.98M tokens. The [token layout](../src/core/types.hpp#L309) and [lexer allocation](../src/frontend/lexer.cu#L1931) reserve roughly 27 bytes per token with line storage disabled, about 1.68 GB at that count before headroom. Allocation size differs from bytes actually written. Measure physical reads and writes and how many spans can be shared.
- **Measure output creation early.** The 4.88 ms target includes creation and close of both files. Use the [output experiment](#34-transfer-the-kernel-payload-once) on the intended filesystem before committing to a replay design.

The current harness pairs the best wall time with the last timed profile. The residual is the difference between those figures and cannot be attributed to host overhead alone. `GPU_Total` excludes linking. Once stages overlap, use the timeline to attribute critical-path time and avoid adding concurrent intervals.

## 1. Establish a reproducible baseline

Run the following Bash commands from the repository root on Linux x86-64 with CUDA, an NVIDIA GPU, CMake 3.20+, a host C/C++ toolchain, Python 3, GNU binutils and QEMU. Use the same GPU, CPU, filesystem, kernel tree, generated headers and reference objects for baseline and candidate. Record driver and toolkit versions, clocks, power limits, available VRAM, CPU load and the filesystem backing `/tmp`. Keep other GPU jobs off the device.

The [kernel harness](../scripts/bench_kernel_link.py) expects prepared fixtures. It does not configure Linux or generate an initramfs. The SMP run needs the following paths.

| Path | Contents |
|---|---|
| `/tmp/linux-boot-ext` | Configured Linux 6.12.6 tree with generated headers, `vmlinux.a`, library archives, `arch/x86/kernel/vmlinux.lds`, `arch/x86/boot/setup.bin` and compressed boot objects and script |
| `/tmp/linux-boot-ext-gcc-ref` | Corresponding Kbuild reference objects, including assembly inputs |
| `/tmp/linux_boot_ext_cfiles.txt` | Matching C source paths, one per line |
| `/tmp/initramfs_ext.cpio.gz` | Initramfs that emits the boot and network success markers |

For UP, use `/tmp/linux-boot`, `/tmp/linux-boot-gcc-ref`, `/tmp/linux_boot_all_cfiles.txt` and `/tmp/initramfs.cpio.gz`. Treat all original fixtures as read-only. Check that the input counts and configuration match the recorded run before comparing results. Even `--dry-run` checks for the binaries, tools and fixtures.

Use the [SMP flags](../scripts/bench_kernel_link.py#L279) and [ordered response file](../scripts/bench_kernel_link.py#L762) unchanged. The batch size is 1,500 and the command omits `-O`, which gives [effective level 1](../src/core/types.hpp#L47). Keep `--gpu-ld --gpu-kallsyms --gpu-sorttable` and both output options. Include the reference objects and archive groups in the request identity. Configuration, generation of the prebuilt inputs and QEMU run outside the measured interval. This measures the integrated gpucc command, with the prepared non-C inputs held fixed.

### Commands available today

Use a clean shell without inherited gpucc tuning switches. The harness creates a private daemon socket per invocation when `--daemon-sock` is omitted. Each warm series includes one untimed warmup. The harness removes both outputs before every kernel run.

```bash
set -euo pipefail
cmake -S . -B build
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

reports=$(mktemp -d /tmp/gpucc-next.XXXXXXXX)
echo "$reports"
git rev-parse HEAD > "$reports/commit.txt"
nvidia-smi > "$reports/gpu.txt"
nvcc --version > "$reports/cuda.txt"
unset GPUCC_DAEMON GPUCC_DAEMON_BIN GPUCC_TRACE GPUCC_VERIFY
unset GPUCC_NO_TU_CACHE GPUCC_NO_CACHE GPUCC_COLD_CACHE GPUCC_EXPERIMENTS
unset GPUCC_CACHE_DIR GPUCC_MINIGAS_CACHE_DIR GPUCC_NO_MINIGAS_CACHE
bench=(python3 scripts/bench_kernel_link.py --mode gpu-single-cmd
       --targets linux_boot_ext_1648
       --gpucc-bin "$PWD/build/gpucc" --client-bin "$PWD/build/gpucc-client")
"${bench[@]}" --dry-run

# Repeated identical requests with the object cache enabled.
"${bench[@]}" --warm-only --repeats 30 --json-out "$reports/unchanged.json"

# All C TUs compiled each time. The daemon keeps VFS and PCH state.
GPUCC_NO_TU_CACHE=1 "${bench[@]}" --warm-only --repeats 30 \
    --json-out "$reports/full.json"

# Includes standalone process samples plus a separate warm series.
GPUCC_NO_TU_CACHE=1 "${bench[@]}" --repeats 5 \
    --json-out "$reports/startup.json"
```

At the baseline revision, [the daemon protocol](../src/daemon/protocol.h) forwards `GPUCC_TRACE` but omits `GPUCC_NO_TU_CACHE`. The private daemon inherits the latter when the client launches it. Changing it only on a client talking to a running daemon can silently give the wrong experiment. Unset the variable to re-enable caching. The driver tests its presence, so `GPUCC_NO_TU_CACHE=0` still disables caching. Check that the full profile contains real declaration and ParseIR work.

For empty-cache startup, use fresh directories for [VFS, PCH and TU data](../src/host/vfs/persistent_cache.cpp#L512) and the [separate Mini-GAS cache](../src/backend/arch_d/hybrid_finalize.cpp#L267). Mini-GAS settings are process-static. Repeat this block for each sample and read only `cold`. Use the same storage medium each time, with enough space for the snapshots. A custom `GPUCC_CACHE_DIR` disables L2. The OS page cache may remain warm.

```bash
cache=$(mktemp -d /dev/shm/gpucc-next.XXXXXXXX)
mkdir "$cache/main" "$cache/minigas"
GPUCC_CACHE_DIR="$cache/main" GPUCC_MINIGAS_CACHE_DIR="$cache/minigas" \
    GPUCC_NO_TU_CACHE=1 "${bench[@]}" --repeats 1 \
    --json-out "$reports/startup-$(basename "$cache").json"
```

Reclaim the private sample directories after collecting the reports. For side-by-side experiments isolate writable caches for both builds in the same way, then prewarm both to the same state. Keep a separate run with the default cache configuration for comparison to the published result.

### Read the reports

Run in the same shell. This computes nearest-rank p95 from the existing JSON. The script's exit status covers correctness. Its `budget_pass` uses best time, so check the median separately.

```bash
python3 - "$reports" <<'PY'
import json, math, statistics, sys
from pathlib import Path

for name in ("unchanged", "full", "startup"):
    data = json.loads((Path(sys.argv[1]) / (name + ".json")).read_text())
    if len(data["results"]) != 1 or data["results"][0]["target"] != "linux_boot_ext_1648":
        raise SystemExit(f"{name} needs exactly the SMP target")
    for r in data["results"]:
        if not (r.get("ok") and r.get("vmlinux_elf_ok") and r.get("qemu_boot_ok")):
            raise SystemExit(f"{name} failed validation")
        if name in ("full", "startup") and r["profile"].get("ParseIR", 0) <= 0:
            raise SystemExit("Full rebuild needs a nonzero ParseIR profile")
        for group in ("cold", "warm"):
            if group not in r:
                continue
            x = sorted(r[group]["samples_ms"])
            p95 = x[math.ceil(0.95 * len(x)) - 1]
            print(name, group, len(x), "samples, best/median/p95 ms",
                  x[0], statistics.median(x), p95)
PY
```

Use at least 30 timed samples per warm scenario and repeat the series in alternating baseline/candidate order. Five startup runs are a smoke test. Increase the count before drawing conclusions about startup tails. Report the ratio of matching baseline and candidate medians. Keep failures and timeouts in the report. At this revision `profile` describes only the last warm request, even in `startup.json`. The ParseIR check above is a smoke test. A must add per-sample checks before using the reports to prove which path ran.

### Capture a diagnostic trace before changing the harness

The harness captures client stderr internally. This temporary wrapper saves the trace of each request in the report directory. Use the same shell as above on a filesystem that permits script execution. The wrapper changes process and I/O costs, so exclude its timings from performance comparisons.

```bash
export GPUCC_TRACE_CLIENT="$PWD/build/gpucc-client"
export GPUCC_TRACE_DIR="$reports"
cat > "$reports/trace-client" <<'SH'
#!/bin/sh
exec "$GPUCC_TRACE_CLIENT" "$@" 2>"$GPUCC_TRACE_DIR/client-$$.log"
SH
chmod +x "$reports/trace-client"
GPUCC_TRACE=1 GPUCC_NO_TU_CACHE=1 python3 scripts/bench_kernel_link.py \
    --mode gpu-single-cmd --targets linux_boot_ext_1648 --warm-only --repeats 2 \
    --client-bin "$reports/trace-client" --gpucc-bin "$PWD/build/gpucc"
grep -E 'TRACE-(WAVE|LEAN|ICF|LEX|TUCACHE|KLINK|BZ-GPU)|PROF-PARSE|Decl done|ParseIR done' \
    "$reports"/client-*.log
```

## 2. Land instrumentation and edit tests first (P0)

**First patch.** Extend `bench_kernel()`, `parse_gpu_profile()` and `summarize_times()` in [bench_kernel_link.py](../scripts/bench_kernel_link.py). Keep the existing JSON keys for compatibility. Add a sample record for each timed invocation, with its own stdout profile, wall time, exit status, scenario, input counts, output sizes and effective cache settings. Include p95 and the profile associated with the best run. Save the exact argv, working directory and ordered input list for standalone and daemon runs. The current dry run prints an abbreviated preview. Add a separate median-budget check that fails the performance job on a miss.

1. Save stderr per run when tracing. Today the harness captures successful stderr and discards it. Run a separate diagnostic series with `GPUCC_TRACE=1`. Keep traces, verifiers and sanitizer runs out of the timing series.
2. Forward new per-request flags and `GPUCC_NO_TU_CACHE` in [protocol.h](../src/daemon/protocol.h). Test toggling a flag on consecutive requests to the same daemon. Record effective values on the server. Isolate cache namespaces by compiler ABI, format version and any setting that can change results.
3. Add counts for TUs requested, preprocessed, compiled, reused and linked, plus objects restored from disk. Cached token and function totals include saved statistics. They cannot establish that the compiler ran. In full mode bypass whole-build, object, per-source function and previous-link reuse. Permit the ordinary warm header environment. Report any new persistent semantic-header or IR reuse separately and run an ablation with it disabled.
4. Save output hashes outside the timed interval. Validate both files on every sample. The current ELF and QEMU checks cover the last output pair. Boot each distinct edit case and its restored baseline in correctness runs. Keep validation time outside wall time.

| Question | Existing entry point | Add or collect |
|---|---|---|
| What consumes parser time? | [Arch D driver](../src/backend/arch_d/arch_d_driver.cpp), `TRACE-LEAN`, `TRACE-ICF`, `PROF-PARSE` | Per-size and per-feature histograms of cycles, tokens, accepted jobs, fallback reasons, repeated inline tokens, active lanes, spills and longest jobs. The slowest function alone is insufficient. |
| Which declarations and headers repeat? | [PCH planner](../src/host/vfs/pch_planner.cpp), [declaration pass](../src/backend/decl/decl_pass.cu) | Count expanded tokens and declarations by origin and validated context after PCH selection. Separate cloning, prescan, serial replay, deferred layouts, initializers, BFS and sort. |
| Where does link time go? | [Driver linker](../src/driver/linker.cpp), `TRACE-KLINK`, `TRACE-BZ-GPU` | Split staging, ELF hashing, symbol resolution, layout, relocation, kallsyms, sort, DMA, packaging and each write. Record bytes and overlap. |
| What stalls the pipeline? | [Wave runner](../src/driver/wave_runner.cpp), `TRACE-WAVE`, `TRACE-TUCACHE` | Capture host waits, stream dependencies, launch gaps, pool high-water marks and wave count. Compare external time with internal wall time. |

### Scenario contract for A

Extend the kernel path of the existing harness. Keep its default invocation working. Add `--scenario`, `--check-path` and `--max-median-ms`. The following table specifies the new behavior **after implementation**. Time from launching the client through its exit after both files are closed. Exclude fixture mutation, removal of old outputs, reference construction and validation. Count all request-time validation, cache work, compiler work, linking, IPC and writes.

| Scenario | Preparation | Required observations |
|---|---|---|
| `full` | Warm daemon and ordinary PCHs. Force every source TU through compilation and do a fresh link | `compiled == requested`, zero TU, function-result and image hits from earlier requests. Include any templates built during this request in the time |
| `objects` | Warm the object cache. Force a fresh link and exclude final replay and patching | `compiled == 0`, `reused == requested`, `link_mode == full`. At baseline PP still runs. Require zero PP with a confirmed B hit |
| `unchanged` | Repeat the same inputs after deleting both outputs, allow all enabled optimizations | Record actual path. When testing C replay, require `link_mode == replay`, zero PP, compiled TUs and linker executions |
| `leaf`, `resize` | Change a live function, first preserving and then changing its layout | Dirty-set and actual compiled IDs, output differs from prior state, record `patch` or `full` and reason |
| `header`, `config` | Edit a subsystem header or widely included configuration input | Independently measured fan-out, PP visits, recompiles and conservative rebuilds. Keep these distributions separate |
| `repair` | Valid → invalid → corrected on the same daemon | Matching error, recovery and no publication of failed state |

Use counts of **distinct original input indices** for `requested`, `dirty`, `preprocessed`, `compiled` and `reused`. Count every TU pass through PP separately as `pp_visits`. For successful object-consuming builds, `compiled + reused == requested`. On final replay both can be zero. Count the non-C objects separately. Keep cache-miss reasons, wave count, link executions, H2D and D2H bytes, output bytes, peak VRAM, compiler revision and input identities with each sample. Record whether a header representation is rebuilt, shared inside this build or restored from a prior request. Publish cross-request semantic reuse as a separate variant of `full`.

Proposed example of the path fields in one `warm.samples[]` entry for a two-TU test. Attach `wall_ms`, `profile`, `exit_code`, hashes, byte counts and the other fields above to the same entry.

```json
{
  "scenario": "leaf", "sample_id": 7, "effective_experiments": ["manifest", "patch"],
  "requested": 2, "dirty": 1, "preprocessed": 1, "pp_visits": 1,
  "compiled": 1, "reused": 1, "link_mode": "patch", "fallbacks": []
}
```

**Proposed CLI acceptance tests for A, unavailable at `fd0faad`.** Use the `bench` array from section 1. Once implemented, A should make the edit runner create and restore the isolated fixture automatically. Each invocation gets its own daemon. A feature-specific run should fail on a silently ignored switch or missing counter. Also test a deliberately impossible median bound and assert a nonzero exit.

```bash
"${bench[@]}" --warm-only --scenario full --check-path --repeats 30 \
    --json-out "$reports/full-checked.json"
GPUCC_EXPERIMENTS=manifest "${bench[@]}" --warm-only --scenario objects \
    --check-path --repeats 30 --json-out "$reports/objects.json"
GPUCC_EXPERIMENTS=manifest,replay "${bench[@]}" --warm-only --scenario unchanged \
    --check-path --max-median-ms 10 --repeats 30 --json-out "$reports/replay.json"
for scenario in leaf resize header config repair; do
    GPUCC_EXPERIMENTS=manifest,patch "${bench[@]}" --warm-only --scenario "$scenario" \
        --check-path --repeats 30 --json-out "$reports/$scenario.json"
done
```

Unit-test the harness with a fake compiler that emits a different profile for every sample, returns a failure midway, skips a file, or claims the wrong path. Check warmup exclusion, ties, p95, timeouts, JSON compatibility, failed validation and median-budget exit status. Test the daemon with the same socket across `on → off → unset → on` requests. Restore the request environment after each call, including failures.

### Paired runs after A lands

Publish a measurement-only commit with all new paths disabled. Check it against `fd0faad` using section 1 and quantify any instrumentation overhead. Use this commit as the common comparison point for new scenarios. The original binary cannot report the new counters. Keep the original integrated measurements too.

**Proposed commands after implementing A and the selected feature.** This example measures D. Substitute `decl`, `headers`, `views`, `writev` or `pipeline` for the other full-build experiments. Choose the appropriate scenario from the table for caching work. Preserve the same cache policy on both sides. A switch comparison in one binary isolates the feature. Repeat with separately built reference and candidate binaries to catch effects such as register pressure in code shared by both branches.

```bash
feature=parse
series=0
for enabled in none "$feature" "$feature" none; do
    series=$((series + 1))
    GPUCC_EXPERIMENTS="$enabled" "${bench[@]}" --warm-only --scenario full \
        --check-path --repeats 30 --json-out "$reports/$feature-$series-$enabled.json"
done
```

For rollback, rerun with `GPUCC_EXPERIMENTS=none`, a fresh private daemon and an isolated cache. Check the effective settings, rerun the failing input and its successor, then compare with the measurement-only build. If the difference persists, investigate shared code and cache formats.

### Build an edit harness

Add a scenario runner beside the existing benchmark. Reuse its input discovery, argument order, ELF checks and QEMU checks. These scenarios require new code.

1. Copy the fixture into an isolated writable tree. Rebase source lists, include paths, forced includes, linker script, boot paths and any thin archive references. Reject links back to mutable originals. Never edit a hard-linked copy. Use one stable path across candidate and reference runs so `__FILE__` agrees.
2. Warm a dedicated daemon on state A. Apply a deterministic change B before starting the timer. Remove both outputs and run the complete command. Compare B against a standalone fresh build of B with a separate empty cache, `GPUCC_NO_TU_CACHE=1` and all experimental reuse disabled. Keep the fixture path fixed, including for the reference. Store reference outputs outside all watched directories. Restore A and repeat the comparison.
3. For timed edits, use distinct, previously unseen values that survive code generation. Check that emitted bytes actually change. A repeated A/B toggle can measure two cache hits. Keep repeated reversions as a separate correctness case.
4. Start with a same-size live constant change, then change function size, a private header, a subsystem header and a common configuration header. Record the number of dependents and actual recompiles. Include a whitespace-only edit as a control.
5. Exercise invalid C followed by a repair. Require matching diagnostics, no stale successful response and a correct next build. Include daemon restart, cache eviction and repeated requests with different flags.
6. Store the edit recipe with the fixture revision, relative file, unique original text, replacement and expected affected IDs. Refuse an ambiguous match. Establish the affected set independently by recording includes and comparing all preprocessed outputs from fresh A and B compilations. A header may be read without changing emitted bytes. Keep changes to generated configuration self-consistent and regenerate any dependent fixtures outside the timer.
7. Separate the first edit after a daemon restored only cached objects from steady-state edits with PCH data resident. Run the same edit sequence in the same order on each revision, resetting all persistent reuse of prior edit values between series.

**Exit criterion.** A report can distinguish a clean recompile, an object hit, an unchanged image hit and a partial rebuild. A deliberately stale output, missing output, wrong cache mode or budget miss fails its intended check.

## 3. Shorten unchanged builds and real edits (P1)

Land the changes in three independently measurable steps. First avoid unnecessary PP while retaining the existing full link. Next reuse a validated final image on identical requests. Then patch a previous link for edits. This order isolates cache correctness from linker correctness.

### 3.1 Look up objects before preprocessing

**Current path.** [wave_runner.cpp](../src/driver/wave_runner.cpp#L1343) preprocesses a wave before obtaining its TU digests. For eligible partial hits with up to 75% misses, it repacks the misses and [runs PP again](../src/driver/wave_runner.cpp#L1469). [vfs_upload.cpp](../src/host/vfs/vfs_upload.cpp#L190) combines the selected PCH closures into one signature. [tu_elf_cache_gpu.cu](../src/driver/tu_elf_cache_gpu.cu#L204) incorporates this shared signature for PCH-backed TUs, so a change to one closure can invalidate unrelated work.

**First patch for B.** Record what the manifest would reuse but run the old pipeline. For each predicted hit compare the recomputed digest, restored object identity and diagnostics. Require zero false hits before skipping any work. A missed opportunity is safe and should be counted. First enable only the exact-repeat case, then implement partial invalidation.

**Implement in this order.**

1. Attach a last-successful compile manifest to [DaemonState](../src/daemon/daemon_state.hpp). Match on compiler and cache versions, working directory, ordered input paths, target, flags, defines, includes and relevant environment. Keep the validated VFS generation separately so an edit can reuse the previous dependency index. Store original input index, PCH identity, dependency set, TU digest and object cache handle. Model volatile builtins and per-input macros or decline the shortcut. Save replayable diagnostics. Never retain bare slab pointers across eviction.
2. After `setup_vfs_and_snapshot()` and before PCH restoration or wave allocation, try a validated exact-request hit. Reacquire all object handles through [tu_elf_cache.cpp](../src/driver/tu_elf_cache.cpp). Pin their lifetimes through link completion and install descriptors in original input order. Start with successful in-VRAM compile-and-link commands. Bypass this path for dumps, verification, syntax-only, incompatible flags and disabled caches.
3. Extend [VFS validation](../src/host/vfs/vfs_cache.cpp) to report changed paths and uncertain coverage. Build a reverse index from files and include-search decisions to dependent TUs. Include forced and generated headers, macro-selected includes, negative lookups and earlier search directories where a new file could shadow an old one. If tracking is incomplete, revalidate or rebuild conservatively. Handle watch overflow, replacement and changes during the build.
4. Compute a digest per PCH closure including its effective macro environment, ordered anchors and relevant file contents. Use a stable identity independent of slot numbering. Retain the aggregate key for loading an entire snapshot if necessary. Version affected persistent formats. A changed plan must still select the correct environment for every TU.
5. Preprocess only dirty TUs. Use the existing post-PP digest as the second lookup. Preserve the resulting byte spans and source maps for misses, or rebase them into a compact buffer. Feed those misses directly to lexing. Preserve original IDs for output order and diagnostics. Invalidate affected cross-TU optimization consumers or rebuild their whole wave.
6. Publish the new manifest only after successful validation. On missing handles, stale generations, allocation failure or ambiguous dependencies, resume the existing path. Keep a bounded memory budget and count every fallback.

**Where a one-file edit can still be slow or incorrect**

- [Watcher validation](../src/host/vfs/vfs_cache.cpp#L407) currently drains events then falls back to parallel stat. [VFS setup](../src/driver/wave_runner.cpp#L160) can discard the slot when disk state changes. Collect the change set before invalidation. Retain the prior dependency map, update just the dirty file data and affected VFS metadata in a new generation, and preserve unaffected PP state only when its input references remain valid. Start with fixed-size source replacements. Rebuild on offsets moving until remapping is verified.
- [Lazy PCH restore](../src/driver/wave_runner.cpp#L847) can defer roughly 1.9 GiB of environment data until the first miss. Measure that transfer on the first edit. Try loading only the needed closures. Charge any prefetch to the request that starts it and report background work.
- [TU object lookup](../src/driver/tu_elf_cache.cpp#L444) returns entry pointers. Add an owning lease over the backing storage or reacquire by digest with a generation check. Pin through the last GPU and host consumer. Test eviction between validation and link.
- [Cross-TU inlining](../src/backend/ir/ir_opt_inline_sroa.cu#L7352) can change callers when another TU changes. Initially disable partial reuse for these modes and rebuild the whole affected wave from source. Add an `-O3` two-file test that changes only the callee. Extend reuse only after recording optimization dependencies and wave membership.

**Tests.** An exact replay must show zero TUs preprocessed and zero compiled. A leaf edit should preprocess only the affected set. Verify two independent PCH groups, a header shadowed earlier in the search path, an absent header becoming present, atomic rename, deletion, same-size edits, changed flags, reordered inputs, a cache eviction and an interrupted build. Force uncertain watcher coverage and confirm the conservative path runs.

### 3.2 Cache completed images and measure output costs

**First experiment.** Take a known-good pair of files and time recreating both in the benchmark filesystem with the normal writer. Include open, copy, close and final publication. Compare with same-filesystem copy-on-write cloning where supported. Repeat with the actual client path. Measure sizes with `stat`. If this alone exceeds 4.88 ms, report the filesystem limit before optimizing the compiler further.

The [driver](../src/driver/linker.cpp#L893) mentions a 42 MB `vmlinux`. [fast_bzimage.cpp](../src/linker/kernel/fast_bzimage.cpp#L698) uses stored deflate blocks, so a pair near 84 MB would require about **17.2 GB/s** if every byte is copied in 4.88 ms. Actual sizes and throughput determine feasibility.

| Unchanged-build work | Proposed budget |
|---|---:|
| Client and request handling | 0.3 ms |
| VFS and dependency validation | 0.2 ms |
| Compile and link manifest lookup | 0.3 ms |
| Publish both outputs | 3.5 ms |
| Remaining overhead | 0.5 ms |
| **Total** | **4.8 ms** |

1. Derive a separate link key from ordered input identities, archive/group semantics and thin members, linker options and script contents, entry point, boot tree inputs, packaging options and tool versions. Include all external objects, generated version data, `setup.bin`, compressed loader objects and their script. Watch optional inputs appearing or disappearing. The current [boot cache](../src/linker/kernel/fast_bzimage.cpp#L335) can reuse inputs by tree path. Validate them before accepting any fast path.
2. Retain private immutable artifacts after a successful link. On a validated hit, create independent output files using reflinks when available and a checked copy otherwise. Preserve modes and output error semantics. Stage both files before publishing, handle partial publication failures explicitly and report success only after both are complete. Never hard-link mutable user outputs to cached files.
3. Bound the cache. Invalidate on eviction, failed validation or changed inputs. Count bytes cloned, copied and transferred. A missing output must be recreated even if its sibling still exists.

**Order of checks for C.** Validate B's compile identity and dependencies, validate the separate link key, then try final replay **before** restoring individual objects. If the artifact is missing or cloning is unsupported, use the saved bytes or fall through to B's object path. On a real write error return failure. Never treat a path, timestamp, output size or the presence of a prior file alone as proof. Validate the boot input cache on the normal link path too, including a loader change that keeps `vmlinux` size fixed. Recheck the generation before publishing.

**Tests.** Delete either or both files, change output paths, mutate a returned file and repeat. Change a prebuilt object, linker script, boot stub or archive member without changing its size. Simulate unsupported cloning, a read-only destination and a failed second write. Compare both artifacts with fresh builds. Verify that failures cannot poison the next hit.

### 3.3 Add a persistent incremental kernel linker

Start in [linker.cpp](../src/driver/linker.cpp), [gpu_kernel_link.cu](../src/linker/kernel/gpu_kernel_link.cu), [gpu_kallsyms.cu](../src/linker/kernel/gpu_kallsyms.cu) and [gpu_sorttable.cu](../src/linker/kernel/gpu_sorttable.cu).

1. Retain the last successful image and link plan in the daemon. Record input section ranges, alignment, symbol winners and addresses, archive extraction choices, relocation sites indexed by source and target, generated tables and packaging block boundaries. Use stable IDs and offsets. Keep immutable source bytes for relocation replay.
2. Begin with identical layout, definitions, archive selection, symbol positions and table geometry. Replace dirty sections, reapply their relocations and re-evaluate affected references. Compare a freshly computed layout fingerprint before using prior offsets. Preserve Kbuild order, initcalls, per-CPU addressing and script-defined symbols.
3. Invalidate changed generated data. Regenerate kallsyms and exception tables in full until a narrower update is proven equivalent. Recompute affected stored blocks and combine CRCs in byte order only when the block partition and lengths permit it. Regenerate the wrapper when sizes or boot inputs change.
4. Fall back to the full linker on changed symbol resolution, layout shifts, unsupported relocations or uncertainty. Later support changed addresses by recomputing dependent layout ranges and replaying incoming relocations. Commit a new generation only on success. Never patch the sole known-good copy in place.

**First patch test for C.** Build a two-object fixture with a live fixed-width constant in one function, a caller in the other object and relocations in both directions. Change the constant without moving a symbol. Compare the dirty section list and final bytes against an independent full link. Next grow the section past alignment padding and require an explicit full-link fallback. Run `A → B → failed C → B → A`, including an output error. Check that the retained plan and both outputs correspond to the most recent successful state. Repeat on the real fixture with replay disabled. Report the patch success fraction, bytes touched, CRC blocks rebuilt and full fallbacks in the latency distribution.

**Tests.** Compare incremental and full links for same-size code changes, moved symbols, alignment growth, new sections, weak/strong replacements, archive order changes, added and removed relocations, inline assembly, exception-table entries and changes around the 65,535-byte stored-block boundary. Assert both hit and fallback counts. Boot the patched and restored SMP images.

### 3.4 Transfer the kernel payload once

This is H's experiment for **fresh links** and **patched links**. The [GPU linker](../src/linker/kernel/gpu_kernel_link.cu#L2709) completes the ELF in VRAM and downloads the load-image region for a contiguous host `vmlinux`. The [GPU packager](../src/linker/kernel/fast_bzimage.cpp#L764) downloads nearly the same payload again in four chunks for `bzImage`. The [stored DEFLATE kernel](../src/linker/kernel/gpu_kernel_link.cu#L824) emits raw ELF bytes in blocks of up to 65,535 bytes with five bytes of framing each. Reuse those bytes for both files. This eliminates one bulk transfer while preserving both file writes.

1. Run the CPU experiment below on a real retained pair. Compare two independent contiguous writes, two outputs from the `bzImage` buffer and filesystem cloning. Cloning applies to C's saved files. Use the result to decide whether to optimize publication, GPU transfers or both.
2. Add an explicit request option and an explicit result state in [gpu_kernel_link.hpp](../src/linker/kernel/gpu_kernel_link.hpp#L47). Select the new path only for `-o` plus `--emit-bzimage` with the GPU stored-block packager and no consumer that needs a contiguous host ELF. Preserve the baseline path for other callers, including `GPUCC_NO_GPU_BZIMAGE=1`. Keeping the ELF in VRAM alone says nothing about whether the host copy is valid.
3. Keep the ELF header and tail patches and `ev_vmlinux_ready`. On the new path skip the load-region D2H and do not expose an incomplete `elf_ptr`. Update both the immediate write and callback in [linker.cpp](../src/driver/linker.cpp#L879). Today `!res.d2h_async_pending` can start a writer reading `res.elf_ptr`. Dispatch on the explicit result state instead. If switching back to the host packager, materialize and wait for a complete host ELF first.
4. In `build_linux_bzimage_from_vram`, keep the existing stream wait on `ev_vmlinux_ready`, stored-block generation, CRC downloads and `bzImage` writer. Build `iovec` entries pointing into the pinned host buffer, in ascending block order. Use the actual layout offsets, checked arithmetic and the known ELF size `N`.

```text
body_start = setup_padded_sz + zo_input_data + 10
for b in 0 .. ceil(N / 65535) exclusive
    len = min(65535, N - b * 65535)
    ptr = h_bz + body_start + b * 65540 + 5
    append (ptr, len)
assert sum(len) == N
```

5. Exclude setup bytes, gzip header, block headers, trailer and wrapper CRC. Validate bounds against the body length. For the first version wait for all body events. The [current chunk boundaries](../src/linker/kernel/fast_bzimage.cpp#L791) can split a block. Later submit only fully arrived spans or split a span at the DMA boundary. Preserve the existing overlap of the `bzImage` writer where possible.
6. Implement `writev_all` with `IOV_MAX` and byte-count limits. Retry `EINTR`, advance inside a partially written vector, reject zero progress and propagate errors including close failures. Preserve path and mode behavior. Join both writers and finish outstanding transfers before returning or recycling pinned buffers, including on failure.

**Tests.** Use payload sizes 1, 65,534, 65,535, 65,536, 131,070 and 131,071, then more than `IOV_MAX` blocks. Test an empty input according to the caller's contract. Inject truncated and corrupt framing, short writes, interruptions, zero progress, full storage and a failed second output. Compare `vmlinux`, the decompressed gzip member, both CRCs and the full `bzImage` to the original path. Exercise CPU fallback and boot both kernels. Measure D2H bytes and the time until **both** writers finish. Existing transfers overlap. Retain the change only if total wall time improves.

**CPU experiment available today.** Run in the section 1 shell. This saves the last full pair and the input order for later differential tests.

```bash
GPUCC_NO_TU_CACHE=1 "${bench[@]}" --warm-only --repeats 2 --keep-tmp \
    --json-out "$reports/retained.json" | tee "$reports/retained.log"
workdir=$(awk '/^Workdir: / {print $2; exit}' "$reports/retained.log")
test -n "$workdir"
pair="$workdir/linux_boot_ext_1648_gpu-single-cmd"
stat -c '%n %s bytes' "$pair/vmlinux" "$pair/bzImage"
test -s "$pair/ordered_klink_inputs.rsp"
```

<details>
<summary>Run the verified output-only comparison with Python 3.9+ on Linux</summary>

The script checks the stored blocks, gzip member, wrapper CRC and both emitted files. It times opening two new files, buffered writes or clones, and close in a private directory on the benchmark filesystem. Input reads, validation, cleanup, the GPU, client launch and cache checks are outside the timer. The worker pool is warm. Reflink requires `fcntl.FICLONE` in Python and support on the same filesystem. A skipped clone test provides no evidence about clone latency.

```bash
python3 - "$pair/vmlinux" "$pair/bzImage" --dir "$workdir" --repeats 30 <<'PY' \
    | tee "$reports/output-only.log"
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import math
import os
from pathlib import Path
import statistics
import struct
import tempfile
import time
import zlib

HEADER = bytes.fromhex("1f 8b 08 00 00 00 00 00 00 03")
BLOCK = 65535


def payload_views(bz, elf):
    """Validate gpucc stored DEFLATE blocks and borrow the raw ELF spans."""
    if not elf:
        raise ValueError("Empty ELF input")
    start = bz.find(HEADER)
    while start != -1:
        p = start + len(HEADER)
        views = []
        for off in range(0, len(elf), BLOCK):
            n = min(len(elf) - off, BLOCK)
            final = int(off + n == len(elf))
            if bz[p:p+5] != struct.pack("<BHH", final, n, 65535 - n):
                break
            p += 5
            span = memoryview(bz)[p:p+n]
            if span != memoryview(elf)[off:off+n]:
                break
            views.append(span)
            p += n
        else:
            if bz[p:p+8] == struct.pack("<II", zlib.crc32(elf), len(elf) & 0xffffffff):
                if zlib.decompress(bz[start:p+8], wbits=31) != elf:
                    raise ValueError("Decompressed ELF mismatch")
                return views
        start = bz.find(HEADER, start + 1)
    raise ValueError("No matching gpucc stored gzip member. Check the output pair and format.")


def write_slices(fd, views, limit):
    for i in range(0, len(views), limit):
        group = views[i:i+limit]
        while group:
            n = os.writev(fd, group) if len(group) > 1 else os.write(fd, group[0])
            if n <= 0:
                raise OSError("Zero-length write")
            j = 0
            while j < len(group) and n >= len(group[j]):
                n -= len(group[j])
                j += 1
            group = group[j:]
            if n:
                group[0] = group[0][n:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vmlinux", type=Path)
    parser.add_argument("bzImage", type=Path)
    parser.add_argument("--dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    files = [args.vmlinux, args.bzImage]
    elf, bz = [p.read_bytes() for p in files]
    if len(bz) < 4 or bz[-4:] != struct.pack("<I", ~zlib.crc32(memoryview(bz)[:-4]) & 0xffffffff):
        raise ValueError("Invalid bzImage wrapper CRC")
    raw = [[memoryview(elf)], [memoryview(bz)]]
    slices = [payload_views(bz, elf), raw[1]]
    limit = max(1, os.sysconf("SC_IOV_MAX"))
    expected = [hashlib.sha256(data).digest() for data in (elf, bz)]
    print(f"vmlinux {len(elf):,} bytes, bzImage {len(bz):,} bytes, {len(slices[0])} stored blocks")
    print(f"Copy rate for both in 4.88 ms = {(len(elf)+len(bz))/4.88e6:.2f} GB/s")
    methods = ["separate buffers", "bzImage buffer + writev"]
    if hasattr(fcntl, "FICLONE"):
        methods.append("reflink")
    else:
        print("Skipping reflink because Python does not expose fcntl.FICLONE")
    times = {key: [] for key in methods}
    with tempfile.TemporaryDirectory(dir=args.dir) as tmp, ThreadPoolExecutor(max_workers=2) as pool:
        targets = [Path(tmp) / name for name in ("vmlinux", "bzImage")]

        def emit(key, idx):
            fd = os.open(targets[idx], os.O_WRONLY | os.O_CREAT | os.O_EXCL, (0o755, 0o644)[idx])
            try:
                if key == "reflink":
                    with files[idx].open("rb") as src:
                        fcntl.ioctl(fd, fcntl.FICLONE, src.fileno())
                else:
                    write_slices(fd, (raw if key == methods[0] else slices)[idx], limit)
            finally:
                os.close(fd)

        for rep in range(args.repeats + 1):
            for key in (methods.copy() if rep % 2 else methods[::-1]):
                try:
                    t = time.perf_counter_ns()
                    jobs = [pool.submit(emit, key, i) for i in range(2)]
                    errors = [job.exception() for job in jobs]
                    elapsed = (time.perf_counter_ns() - t) / 1e6
                    if any(errors):
                        err = next(e for e in errors if e is not None)
                        if key == "reflink" and rep == 0 and isinstance(err, OSError):
                            print(f"Skipping reflink ({err})")
                            methods.remove(key)
                            continue
                        raise err
                    for i, target in enumerate(targets):
                        if hashlib.sha256(target.read_bytes()).digest() != expected[i]:
                            raise ValueError(f"{target.name} mismatch with {key}")
                    if rep:
                        times[key].append(elapsed)
                finally:
                    for target in targets:
                        target.unlink(missing_ok=True)
    print(f"Output only, {args.repeats} verified pairs per method, milliseconds")
    for key in methods:
        xs = sorted(times[key])
        p95 = xs[math.ceil(0.95 * len(xs)) - 1]
        print(f"{key:26} median {statistics.median(xs):7.3f}   p95 {p95:7.3f}   best {xs[0]:7.3f}")


if __name__ == "__main__":
    main()
PY
```

The probe searches for a matching gzip member to check an existing pair. In the compiler use the known offsets above. Compare these results with the actual integrated writer using the same output paths and filesystem. Keep this experiment separate from end-to-end speedup claims.

</details>

## 4. Redesign full compilation

The goal is to schedule independent declarations, expressions, functions and relocations at the granularity each operation needs. Preserve serial execution for constructs whose semantics depend on source order. Start each path behind an independent switch with its own counters and a reference implementation.

### 4.1 Multi-lane ParseIR and inline helper reuse (P1)

[The full parser](../src/backend/codegen/parse_ir.cu#L1765) returns all lanes except lane zero after worker initialization. The [lean parser](../src/backend/codegen/parse_lean.cu#L1975) already assigns multiple functions per warp. The benchmark reports 20.6% lean coverage and 47.4% identical-code folding (ICF). These percentages count functions. They do not predict the fraction of time recoverable.

**First patch for D.** Add separate CUDA events around ICF, order selection, lean parsing, delimiter matching, full parsing, splitting and stitching. [The current event interval](../src/backend/arch_d/arch_d_driver.cpp#L1028) can include ICF and ordering in the reported lean time. [PROF-PARSE](../src/backend/arch_d/arch_d_driver.cpp#L1292) describes the slowest job. Add sampled per-job records keyed by original TU and symbol with token count, feature class, attempt and final path, cycles and IR length. Reduce by bucket on the GPU. Use job cycles to rank work and event timings to confirm actual savings. Concurrent jobs share wall time.

- Count [early rejections](../src/backend/codegen/parse_lean.cu#L2006) before the attempt counter increments. Distinguish length, signatures, strict language mode and [unsupported syntax](../src/backend/codegen/parse_lean.cu#L1781) such as `typeof`, statement expressions, assembly and builtins. Attribute the **subsequent full parse cost** to that rejection. Track failed speculative attempts separately.
- [Default selection](../src/backend/arch_d/arch_d_driver.cpp#L979) requires at least 256 functions and normally optimization below level 2. Start at eight lean lanes and a 640-token limit. The full parser's [batched work claim](../src/backend/codegen/parse_ir.cu#L2109) still executes jobs serially in lane zero. Increasing that batch size alone cannot give independent lane execution.
- Measure how many jobs survive [ICF eligibility](../src/backend/decl/icf.cu#L206) and how much IR is later [discarded](../src/backend/codegen/parse_ir.cu#L2314). Non-PCH eligibility currently needs an inline candidate of at most 192 tokens. The PCH limit is 4,096. Investigate moving proven dead work earlier and broadening canonicalization only if the measurements justify it. Keep a canonical body alive while any live duplicate requires it.

**Diagnostic sweep available today.** Run each variant in a fresh daemon. The following commands reuse the section 1 shell. Start with five samples for screening, then rerun the promising variants against the default with at least 30 each. Capture traces separately. Verify that each setting changed the intended path.

```bash
for setting in GPUCC_NO_LEAN=1 GPUCC_DUAL_LEAN=1 GPUCC_NO_ICF=1 \
               GPUCC_NO_PAR_SPLIT=1 GPUCC_LEAN_LPW=8 GPUCC_LEAN_LPW=16 \
               GPUCC_LEAN_LPW=32 GPUCC_DUAL_LEAN_TOKS=1024; do
    env GPUCC_NO_TU_CACHE=1 "$setting" "${bench[@]}" --warm-only --repeats 5 \
        --json-out "$reports/parse-$setting.json"
done
```

**Implementation sequence**

| Candidate jobs | First scheduling experiment |
|---|---|
| Tiny scalar bodies | 32 independent jobs per warp |
| Medium regular bodies | Compare 8 and 16 jobs per warp |
| Complex bodies | One cooperative warp per function, with serial fallback |
| Giant bodies | Multiple warps for independent switch, conditional and statement regions |

1. In `run_d1_parse_to_ir`, retain current optimization-level eligibility and add a classifier that predicts each job's lane assignment without changing execution. Compare predictions to actual parse, fallback and scratch usage. Identify which class limits the 15 ms target.
2. Bucket remaining jobs after ICF using token length, nesting, declaration count, branch structure and unsupported constructs. Use cheap prefilters. Preserve long-job priority so a single giant function cannot dominate the tail. Sweep `GPUCC_LEAN_LPW` and compare against the existing default of eight lanes. Do not equate 32 active lanes with 32× throughput.
3. Extend the lean parser for the most expensive common bailout class first. Replace common recursive paths with bounded explicit stacks. Store stack slots and hot state in structure-of-arrays form indexed by depth and lane. Precompute delimiter matches and candidate expression boundaries. Resolve casts, typedefs, precedence and short-circuit semantics with the correct scope.
4. Emit speculative results into private scratch. Commit IR, relocations, metadata and diagnostics once per successful job. Discard partial state and enqueue exactly one reference parse on overflow or unsupported semantics. Retain the deep fallback stack. Test queue exhaustion and partially filled warps.
5. For cooperative jobs, parallelize token scans, lookup and fixups first. For giant jobs, extend the existing skeleton, split and stitch machinery only where label, lifetime and control-flow dependencies are known. Check that the fallback path preserves source locations and label identity.

**Inline helpers, independently switchable.** [try_gen_call_inline()](../src/backend/codegen/fc_emit_helpers.cuh#L1342) handles the special `is_inline_asm` classes 1 and 4. It can [switch to the callee token stream](../src/backend/codegen/fc_emit_helpers.cuh#L1475) and invoke `gen_stmt()` again. Count actual entries, repeated callee tokens and exclusive cycles by helper. Avoid double-counting nested calls. Keep later IR inlining separate.

1. Choose a repeated, eligible leaf helper from the trace. Build its typed IR template once per compatible environment **inside the measured compile**. Key by the expanded body, referenced bindings and layouts, ABI, flags and any required constant-argument assumptions. Skip the experiment if the measured eligible cost is small.
2. Parameterize arguments, local slots, labels, exits and symbol references. Clone with a fresh ID map, specialize constant-dependent branches, rebase relocations and preserve single evaluation of arguments. Compare against direct parsing for every selected call site in a diagnostic run.
3. Keep caller-sensitive builtins, static locals, address escapes, cleanup attributes, complex assembly and unsupported return conventions on the original path. Report template build, lookup and clone cost, avoided token visits, generated code size and runtime. Persist across requests only as a separate cache experiment.

**Tests.** Differentially compile the same batch through both paths with reuse disabled. Exercise deep expressions, short-circuit side effects, nested switches, computed goto, variable-length arrays, shadowing, asm goto, aggregate returns, repeated inline calls and two TUs with identically named private symbols. Check IR validity, emitted behavior, ABI and diagnostics. Measure cycle-weighted coverage, critical-tail latency and total ParseIR time on Linux and userspace.

### 4.2 Parallel declaration analysis (P2)

[decl_warp_scan.cuh](../src/backend/decl/decl_warp_scan.cuh#L921) already has warp scans and giant-TU replay, but semantic work still follows a per-TU cursor. Extend the existing prescan and deferred queues in [decl_pass.cu](../src/backend/decl/decl_pass.cu) before replacing the entire pass.

**First patch for E.** Time PCH cloning, prescan, `warp_exec_pre_stream`, `PRE_SERIAL` intervals, deferred work, reachability and sort separately. In a wide kernel batch [the selection threshold](../src/backend/arch_d/arch_d_driver.cpp#L415) is 100,000 tokens. The [compiled constants](../src/backend/decl/decl_types.hpp#L52) allow 192 giant TUs, 16 warps per TU and 3,072 records per chunk. Count covered tokens, overflows, replay cycles and the last ten TUs to finish. Test just below, at and above each boundary. Try extending prescan coverage before allocating permanent graph storage.

```mermaid
flowchart TD
    T[Token spans] --> B[Find declaration boundaries]
    B --> N[Extract names, tags and typedef candidates]
    N --> G[Build dependency edges and source-order barriers]
    G --> R[Parse ready declarations in parallel]
    R --> L[Complete types, layouts and initializers]
    L --> E[Publish shared environment and TU overlay]
    E --> F[Reachability and function compilation]
```

1. Emit candidates with TU ID, token range, source ordinal, scope and confidence. Begin with function bodies that can be skipped via existing brace matches and unambiguous prototypes. Validate coverage against the sequential cursor. Send ambiguous intervals to ordered replay.
2. Reserve deterministic symbol and job slots by prefix sum. Track visibility by source ordinal and namespace. Distinguish dependencies requiring a tag identity from those requiring its completed layout. A pointer to a forward-declared struct need not wait for all fields.
3. Build compact ready queues for independent prototypes, fields and initializers. Keep barriers for typedef changes, tag completion, attributes, packing, redeclarations and dependent constant expressions. Publish results in C source order. On cyclic or unresolved work, replay the affected region with the original parser and diagnostics.
4. Feed the same symbol and type contracts into [reachability](../src/backend/decl/reach_classify.cu) and [ICF](../src/backend/decl/icf.cu). Measure queue depth, serial replay percentage, peak scratch, longest TU and layout iterations. Reject changes that reduce scan time while increasing total declaration plus sort time.

**Separate scheduling experiment.** [The BFS loop](../src/backend/arch_d/arch_d_driver.cpp#L690) reads a device queue tail back to the host every iteration. Compare with the existing [cooperative implementation](../src/backend/decl/reach_classify.cu#L1625) on devices and grid sizes that support it. Verify the reachable set, deferred claims and live-definition list, queue capacity, termination and progress with deep chains, cycles and empty frontiers. Retain the host loop as fallback. Measure its contribution independently of declaration changes.

**Tests.** Cover mutually recursive structs, incomplete types, typedef hiding, anonymous unions, bitfields, deferred atomic types, enum constants, static assertions, section attributes and designated initializers. Compare type sizes, alignment, field offsets, symbol visibility, live functions, diagnostics and initialized bytes. Run mixed valid/invalid batches.

### 4.3 Shared semantic headers and frontend traffic (P2)

The current 56-PCH plan reduced the SMP token count from 102.96M to 62.29M. Determine how many remaining tokens repeat in *equivalent contexts* before allocating another cache. Use [pch_planner.cpp](../src/host/vfs/pch_planner.cpp), [pp_driver.cpp](../src/frontend/preprocess/pp_driver.cpp) and [multi_pch.cpp](../src/backend/arch_d/multi_pch.cpp).

**First patch for F.** Build a histogram of remaining include spans by byte equality, then by equivalent incoming PP state, then by compatible semantic bindings. For each tier report total tokens, unique tokens, duplicated bytes and cost of validating a reuse. Start from the [existing PP chunks](../src/frontend/preprocess/pp_pass2.cu#L8). The [Pass 0 suffix shortcut](../src/frontend/preprocess/pp_driver.cpp#L565) currently excludes Linux, heavy headers and forced includes. A win on a small userspace case needs separate verification on this fixture.

1. Instrument include entry and exit. For each candidate fragment collect its bytes, include resolution, incoming macro reads including undefined names, conditional decisions, outgoing macro changes, pragma state and source provenance. First run in observation mode. Estimate saved PP, lexing and declaration work per resident byte.
2. Start with guarded, self-contained headers. Store expanded tokens, relative offsets, delimiter matches, source maps and replayable PP effects. Validate the incoming environment and replay effects in order, including definitions and undefinitions. Rebase filenames, lines and positions. Initially reject context-dependent expansions such as `__COUNTER__`, include-level changes and unmodeled pragmas.
3. Add immutable type layouts, declaration deltas and eligible inline templates only after the token path passes equivalence tests. Include ABI, language, flags, visible types, bindings and packing in semantic identity. Remap local IDs through per-TU overlays. Shared headers must preserve TU-private symbols and static storage identities.
4. For fresh text, profile [PP emission](../src/frontend/preprocess/pp_pass2.cu), [lexing](../src/frontend/lexer.cu) and [indexing](../src/frontend/struct_index.cu). Prototype direct token emission on proven-safe spans and reuse relative brace pairs. Carry lexical state across boundaries. Fall back on token pasting, ambiguous adjacency, escaping or source-map uncertainty. Preserve the existing text path for `-E`.
5. Track resident bytes and evictions. Pin shared fragments while jobs use them. Compare one build with intra-build sharing only, one with cross-request reuse and one with sharing disabled. A cache that forces more waves may lose on wall time.

**Storage contract with D and E.** [PCH cloning](../src/backend/decl/decl_pass.cu#L128) copies types, members, parameter and symbol records, hash tables, initialized data, relocations and jobs despite lazy zeroing. Count bytes by category. Replace one category at a time with an immutable base plus a sparse TU-local overlay. Look up local changes first, copy on first mutation and allocate new symbols locally. Validate ID remapping across lookups, merges and emission. Charge the extra lookup cost to the benchmark.

Keep fragment indices relative. [Function delimiter matching](../src/backend/codegen/parse_ir.cu#L12) writes to `d_match` later in the pipeline. Precompute immutable matches once or use private side arrays. Reject any span whose matches or lexical state cross its boundary until the boundary contract is modeled. A diagnostic mode should materialize the flat tokens and environment for comparison with the old path. Require a byte-traffic reduction that survives the extra indirection. If most spans are unique, prioritize compact fresh emission and fused indexing.

**Tests.** Compare PP text, token kinds and spelling, matched indices, source maps and declaration results with reuse disabled. Include conflicting macro values, an undefined macro later defined, reordered includes, repeated unguarded includes, token pasting, stringification, nested guards, line directives, packing changes and distinct TU-local statics. Check GPU memory usage on both UP and SMP.

### 4.4 Direct compiler-to-linker handoff (P2)

For integrated links the compiler already knows section sizes, symbol bindings and relocation sites. The proposed interface should avoid formatting this information as ELF, copying it to the host and parsing it again.

```text
Existing   IR -> x86 -> per-TU ELF -> parse and layout -> relocate -> vmlinux
Proposed   IR -> x86 + section, symbol and relocation arrays -> layout -> relocate -> vmlinux
```

**First patch for G.** Measure each of these boundaries with actual byte counts at the copy sites. Distinguish pure GPU objects, hybrid objects, cached TUs and external inputs. Test the default single wave, multiple waves and partial object hits separately.

| Boundary | Work to remove or reduce |
|---|---|
| [Single-wave emission](../src/backend/arch_d/arch_d_driver.cpp#L1917) | The single-wave fast path can copy the entire ELF buffer to pinned host memory even when GPU pointers survive. Compare the full mirror with a compact metadata transfer plus hybrid slices |
| [Other wave layouts](../src/driver/linker.cpp#L792) | Active device slabs can be mirrored in bulk. Skip pure payloads when the view supplies all host metadata |
| [Object cache fill](../src/driver/tu_elf_cache.cpp#L509) | Missing host pointers can trigger one synchronous D2H per object. Batch required persistence transfers or retain owned device data and materialize later. Account for deferred work |
| [Parsed-object lookup](../src/linker/kernel/gpu_kernel_link.cu#L1317) | Even a cache hit hashes the entire object. Use validated immutable identities for internal views. Continue validating external bytes |
| [Relocation preparation](../src/linker/kernel/gpu_kernel_link.cu#L2349) | The host constructs `GpuRelaWork` using symbol lookups. First keep host layout and send compact resolved IDs and addresses, then generate relocation work on device |

1. Define a versioned object view in [gpu_link_bridge.hpp](../src/driver/gpu_link_bridge.hpp). Carry stable TU and section IDs, names, flags, alignment, file and memory sizes, payload spans, symbol binding and visibility, section-relative values, relocation types and signed addends. Keep ownership and producer-completion events with each view.
2. Emit views beside the normal ELF writer in [elf_emit.cu](../src/backend/elf/elf_emit.cu). In a diagnostic build, compare each view to a parsed emitted object before exposing it to layout. Include zero-fill sections and local symbols. Treat every mismatch as a failure.
3. Consume views first for pure GPU kernel TUs. Keep external files, archives and hybrid assembly on the existing path. Merge inputs in exact link order. Reuse linker-script evaluation. Move symbol resolution, layout scans and relocation work generation to device arrays where profiling justifies it. Transfer only required metadata to the host.
4. Elide intermediate ELF serialization only when every consumer can use the view. Preserve `-c`, archives, dumps, verification, object cache storage and fallback linking. Keep a way to materialize ELF from retained data on demand. Do not silently disable a cache to improve the direct-path number.
5. Profile register allocation, lowering, ELF metadata emission and [hybrid assembly finalization](../src/backend/arch_d/hybrid_finalize.cpp) separately. Optimize the largest remaining cost. Avoid duplicate scans of code sizes and relocation counts. Keep Mini-GAS and full assembler fallbacks functional.

**Interface test.** Normalize both representations into ordered tuples of input ordinal, section ordinal, symbol ordinal and relocation site. Include defined, undefined, absolute, common, weak, local and section symbols. Preserve duplicate names. Verify section contents and bounds, sign extension, addend and relocation width, then compare the resolved relocation work lists before applying either. Poison recycled scratch in a test build to detect pointers escaping the producing wave. Only count the path as direct when its consumers actually bypass the old mirror and parse.

**Tests.** Run the same ordered inputs through both link interfaces. Compare symbol winners, input placement, addresses, relocation results, entry point, program headers, loaded bytes, kallsyms, exception tables and packaged image. Test duplicate local names, weak overrides, mixed C/assembly, archives, discarded sections, missing symbols and linker-script errors. Track host/device bytes and intermediate ELF bytes eliminated.

### 4.5 Pipeline batches and reduce synchronization (P3)

Use [wave_runner.cpp](../src/driver/wave_runner.cpp), [arch_d_driver.cpp](../src/backend/arch_d/arch_d_driver.cpp) and [arch_d_pool.hpp](../src/backend/arch_d/arch_d_pool.hpp). Begin after measuring the individual changes. A single large wave can win if smaller waves lose ICF opportunities or create more tail work.

```text
Time  --------------------------------------------------------------->
A     PP   Lex   Decl   Parse   RA   Lower   Link preparation
B          PP    Lex    Decl    Parse   RA   Lower   Link preparation
C                PP     Lex     Decl    Parse   RA   Lower   Link preparation
                                                     Global finalize -> outputs
```

1. Draw producer/consumer edges for every arena, stream and host readback. Preserve whole-program barriers for cross-TU optimization, ICF, archive extraction, final layout and relocation. Only overlap independent work.
2. Start with two bounded buffer sets and explicit CUDA events. Overlap next-batch preparation with current-batch lowering or metadata staging. Release buffers after the last consumer event. Bound batch size using measured peak memory and leave space for linking.
3. Replace one measured counter readback at a time with a bounded device work queue or gated launches. Preserve deterministic overflow, progress and error handling. Capture only stable launch sequences in CUDA Graphs. Invalidate captures on changed shapes, storage or configuration. Keep a serial fallback.
4. Sweep batch sizes, stream counts and long-job priority. Compare elapsed time, overlap, occupancy, contention, tail latency, memory and extra work. Retain the single-wave path if it wins.

**First experiment for I.** Keep the original 1,500-TU batch as control. In a separate scheduling study sweep 1,500, 750 and 375 with one stream and then with two. Preserve the command's input order and verify identical semantics at every split. Instrument new waits at the consumer, including assembly joins, graph setup, allocations and any final stream drain. Record lost ICF opportunities and any extra parsing. Compare ordinary launches with graph capture on the winning schedule. Include first capture, repeated reuse, a changed shape and a return to the original shape. Rerun the official benchmark with the unchanged CLI.

**Tests.** Vary wave boundaries, job order, pool reuse, VRAM pressure and repeated daemon requests. Stress empty batches, a giant TU mixed with small files, assembler failures and early cancellation. Run memory, initialization, race and synchronization checks. Require stable output across repeated schedules.

### 4.6 Cold startup

Instrument process start, client connection, CUDA initialization, module loading, memory-pool setup, VFS validation, snapshot read, transfer and first launch separately. The [driver](../src/driver/wave_runner.cpp#L794) already overlaps CUDA initialization with VFS work. Extend that overlap only where traces show idle time. Defer unused modules and pools, right-size initial allocations and load only validated snapshots that will be consumed. Retain the full stack for deep parsing. Measure first invocation, warm persistent cache and empty persistent cache independently. If unavoidable startup exceeds the proposed budget, report the measured floor.

**Tests.** Run the startup commands in section 1 before and after the change. Add an isolated new-daemon measurement that times the first client call including spawn. Test a valid snapshot, corrupt or incompatible snapshot, fallback reconstruction, then an edit requiring previously deferred state. Report total time through the second request as well as time to first output so a delay shifted to that edit is visible.

## 5. Verify correctness and decide what ships

### Focused checks by owner

These CTest selections are **available today** after the build in section 1. Run the relevant selection with the reference path and with your feature enabled. Add a dedicated test for the new path and assert its counters. Run the entire fast suite for integration.

```bash
# B and F
ctest --test-dir build --output-on-failure \
    -R '^(host_modules|preprocessor|snapshots|diagnostics_source_mapped|regressions)$'

# D and E
ctest --test-dir build --output-on-failure \
    -R '^(c99_torture|kernel_features|asm_torture|c11_c23_conformance|abi_static_suite|opt_torture_matrix)$'

# C, G and H
ctest --test-dir build --output-on-failure \
    -R '^(link_driver|gpu_linker_conformance|kernel_features|asm_torture)$'
```

A owns the harness self-tests and negative checks in section 2. B and C run the edit sequences together. H runs the output probe and the integrated writer tests. I and the integrator run all groups, then the scheduling and startup matrix. Have A add the new tests to CTest where practical and keep end-to-end fixture tests separately selectable.

### Run existing gates

Run the fast suite after each isolated change. Run the broader gates on the Linux GPU host before enabling a new path by default. See [testing.md](testing.md) for additional fuzzing and dependencies. The thorough target needs Csmith, compute-sanitizer and the external benchmark sources. Use [fetch_test_suites.sh](../scripts/fetch_test_suites.sh), [fetch_benchmarks.sh](../scripts/fetch_benchmarks.sh) and [fetch_realworld_eval.sh](../scripts/fetch_realworld_eval.sh) if the corresponding workloads have not been provisioned.

```bash
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# Frontend, ABI and optimization equivalence.
python3 scripts/run_tests.py --compiler gpucc --compiler-bin "$PWD/build/gpucc" --suite c11-c23 \
    --verify --check-equivalence
cmake --build build --target check-opt

# Exercise the GPU linker explicitly.
python3 scripts/run_linker_tests.py --compiler gpucc-client --compiler-bin "$PWD/build/gpucc-client" \
    --linker-flag=--gpu-ld --verify-elf --jobs 8

# Add new multi-TU fixtures that trigger the changed path to sanitizer coverage.
for tool in memcheck initcheck racecheck synccheck; do
    python3 scripts/run_compute_sanitizer.py --tool "$tool" --gpucc-bin "$PWD/build/gpucc" \
        --extra-gpucc-arg=--verify --check-exit-code yes tests/c99_torture.c
done
cmake --build build --target check-thorough -j1

# Preserve generated-code performance and the workload digests.
cmake --build build --target bench-opt-quality
python3 scripts/eval_realworld_suite.py --repeats 3 \
    --modes gpucc-client:-O3,gpucc-client:-Os,gcc:-O2
```

A verifier can bypass the object cache. Run every cache and incremental test again in normal mode and assert the intended path executed. A small single-TU sanitizer test will not exercise all size-gated kernels. Add forced-path or sufficiently large tests and record path counts. Register permanent regressions in [CMakeLists.txt](../CMakeLists.txt) with the GPU resource lock where appropriate.

The sanitizer wrapper uses standalone `-c`. For multi-TU compiler changes use `--batch --batch-size 0` with the new fixture files. For link or packaging changes run `compute-sanitizer` directly on the **standalone integrated command** captured by A, including its response file and original working directory. Preserve that file with `--keep-tmp`. Daemon-only changes also need a separately instrumented server or tests of the relevant copied code path. Running the sanitizer on the client alone misses the server's GPU work.

### Validate the complete kernel

Run both commands with the candidate built under `build/`. First run the defaults, then repeat with the feature set under review and a new report directory. Keep the timed series in section 1 for performance comparisons. These commands are available today and compare the last warm pair for UP and SMP in each mode.

```bash
set -euo pipefail
unset GPUCC_NO_TU_CACHE GPUCC_NO_CACHE GPUCC_COLD_CACHE GPUCC_DAEMON_BIN
checks=$(mktemp -d /tmp/gpucc-checks.XXXXXXXX)
echo "$checks"
kernel=(python3 scripts/bench_kernel_link.py --mode gpu-single-cmd --targets kernel
        --gpucc-bin "$PWD/build/gpucc" --client-bin "$PWD/build/gpucc-client"
        --warm-only --repeats 5 --keep-tmp)
"${kernel[@]}" --json-out "$checks/cached.json" | tee "$checks/cached.log"
GPUCC_NO_TU_CACHE=1 "${kernel[@]}" --json-out "$checks/full.json" | tee "$checks/full.log"
cached=$(awk '/^Workdir: / {print $2; exit}' "$checks/cached.log")
full=$(awk '/^Workdir: / {print $2; exit}' "$checks/full.log")
test -n "$cached" && test -n "$full" && test "$cached" != "$full" || exit 1
for target in linux_boot_695 linux_boot_ext_1648; do
    a="$cached/${target}_gpu-single-cmd"
    b="$full/${target}_gpu-single-cmd"
    cmp "$a/ordered_klink_inputs.rsp" "$b/ordered_klink_inputs.rsp"
    cmp "$a/vmlinux" "$b/vmlinux"
    cmp "$a/bzImage" "$b/bzImage"
    readelf -h -l -W "$b/vmlinux" > "$checks/$target.elf.txt"
    for path in "$a" "$b"; do
        grep -F 'GPUCC_VM_BOOT_OK' "$path/qemu_serial.log"
        if [[ "$target" == linux_boot_ext_1648 ]]; then
            grep -F 'NET_PING_OK' "$path/qemu_serial.log"
            grep -F 'online: 0-1' "$path/qemu_serial.log"
        fi
    done
done
```

- Require valid ELF64 headers, executable entry point, correct load ranges and alignment, and a successful `readelf -h -l -W`. [The harness](../scripts/bench_kernel_link.py#L546) checks `GPUCC_VM_BOOT_OK` for both kernels, `NET_PING_OK` on SMP, no timeout and no `Bad page map`. The extra `online: 0-1` check confirms the two CPUs using the [documented initramfs output](linux-kernel.md). Inspect the saved serial logs for new warnings or faults.
- For cache, replay and incremental changes, require byte-for-byte agreement with fresh results from the same compiler and inputs. Use `cmp` on both files. Investigate nondeterminism by repeating the reference before attributing a difference. A boot alone cannot establish equivalence.
- For deliberate code-generation changes, document expected binary differences. Compare loaded content, symbol and relocation semantics, ABI tests, diagnostic locations, workload checksums, runtime and code size. Preserve the kernel code model, no-SSE and no-red-zone settings.
- Verify failure handling with invalid inputs, stale cache formats, memory pressure and output errors. After each failure, the next valid request must match an isolated fresh build.

### Integration and release decisions

1. **Keep the reference runnable.** Split observation, validation, opt-in execution and default enablement into reviewable patches. On a correctness failure preserve a minimal reproducer, fix it and rerun. Disable the affected path if a mismatch remains. Version incompatible caches and test a rollback to the old binary with its own cache directory.
2. **Measure each contribution.** Compare reference, feature alone with required dependencies, cumulative candidate and cumulative candidate with just that feature disabled. Alternate baseline and candidate order. Use the same inputs and cache states. Run repeated control series to estimate noise. Record both median and p95 changes. Investigate regressions in unaffected scenarios, startup, memory or generated-code performance. Leave the feature opt-in when the improvement disappears after integration.
3. **Prove the combination.** Exercise B with F across a changed header, B with C on an eviction, C with G when layout changes, C with H on a block boundary, D with E and F on TU-local names, then I with all enabled features. Repeat with low memory and after errors. Confirm that a forced fallback produces the same files and subsequent daemon state as an isolated reference.
4. **Reprofile at each [checkpoint](#integration-checkpoints).** Target 100–150 ms for the first full-build milestone and 10 ms for unchanged requests. If the measured floor from the remaining serial work, unique header content or output bandwidth exceeds a target, report that bound and propose the next experiment. Do not multiply isolated speedups. Claim 10× only when `matching baseline median / candidate median ≥ 10` for the named scenario and both outputs pass validation. Report a missed absolute goal separately.

### Agent report template

Return this with the patch. Use `unmeasured` with a reason where a test could not run. Store raw logs and binary artifacts outside the source tree.

```text
Task ID, baseline and candidate commits, changed files
Hypothesis and first decision point
Feature switch, dependencies, effective server settings, rollback command
Fixture revision, input counts, GPU, CUDA, CPU, filesystem and cache state
Reproduction commands and report directory
Scenario | samples | reference median/p95 | candidate median/p95 | best | ratio
Stage time before/after, critical path and any newly deferred work
Requested, dirty, PP visits, compiled, reused, link mode, fallbacks by reason
Peak VRAM, pinned memory, persistent bytes, transfer bytes and output sizes
New regression tests, reference comparisons, sanitizer, UP/SMP boot and runtime results
Failures, limitations, untested paths and next action for the receiving agent
Recommendation with evidence for enablement, further experiments or removal
```
