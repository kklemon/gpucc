# Linux 6.12.6 on AArch64 with Metal

The M3 Ultra generated AArch64 code for **14,670 of 19,793 optimized C functions** in a configured SMP kernel. The resulting Image booted on two emulated Cortex-A72 CPUs, ran a static userspace init and powered down. A second build ran 40,960 in-kernel checks. Rebuilding from the source archive produced an identical uninstrumented Image.

There are two separate compilation paths. The measurements below keep their results separate.

* `gpucc --target=arm64-linux` compiles C directly to freestanding ELF. The existing ARM64 parser accepted 16 of 889 entire preprocessed files, including the libfdt files, timecounter, integer power and LCM. There were 182 function bodies and two files with no functions. All 16 CPU and Metal objects matched byte for byte. Substituting these 16 objects in a reference build passed the SMP boot test. Most of the rejected files encountered a block-scope extern declaration in an inline helper or an unsupported constant expression in a kernel header.
* `gpucc-kernel-arm64` is an optional code generator with a host LLVM front end. Clang parses and optimizes unmodified C using Kbuild's individual flags. The Linux importer removes selected function bodies before llc compiles the remaining module. Each Metal lane selects and encodes a typed operation. The host lays out the results, patches branches, serializes ELF and combines the code and residual objects with LLD. Kbuild continues to own assembly sources, modpost, the linker script and the boot Image. This second path produced the majority-GPU result.

## What ran on the GPU

| Denominator | Metal coverage | Share |
| --- | ---: | ---: |
| C files with at least one selected function | 833 / 889 | 93.7% |
| Functions after Clang optimization | 14,670 / 19,793 | 74.1% |
| LLVM instructions in selected functions | 510,592 / 970,041 | 52.6% |
| Function bytes weighted by the original Clang C objects | 2,225,984 / 4,187,832 | 53.2% |
| Matched functions in the linked Image | 14,534 / 19,858 | 73.2% |

All optimized bodies were selected in 291 files. Another 542 were mixed, 37 had host code only and 19 had no functions. The inventory counts Kbuild's archive inputs, including members the linker may omit. The reference byte measure uses the original function sizes so generated code expansion does not inflate coverage. The linked denominator includes assembly function symbols. The audit matched names, sizes and 1,898,504 unchanged instruction words in the raw Image. It excluded 82,250 words subject to linker relocations and gave no credit to 136 unmatched definitions.

The 833 GPU objects were identical to the scalar backend's objects on Linux and macOS. The verifier checks the public definitions and weak bindings in each combined object against Clang and checks all 889 installed objects again after linking. QEMU's block translation log covered about 2,600 verified functions in one boot. A translation trace cannot measure dynamic execution counts or prove every function correct. The instrumented build required trace hits in all ten tested functions. A separate userspace test compared 4,096 outputs byte for byte against Clang, including loop-carried values, a switch, indirect calls, a variadic host helper and arguments passed on the stack.

## Performance

On the same M3 Ultra, 16 alternating pairs of fresh processes read the same 833 nonempty operation tables and emitted 12,261,488 bytes of ELF. The total input had 883,820 operations. The table shows medians in milliseconds. Individual medians need not sum to the median total.

| Stage | Single CPU worker | Metal |
| --- | ---: | ---: |
| Load inputs and allocate buffers | 37.727 | 38.826 |
| Lower, including remaining setup and wait | 11.165 | 9.570 |
| Lay out and write ELF | 69.714 | 69.181 |
| External process time | 124.114 | 123.924 |

These process times are effectively tied. Metal device execution alone took 0.383 ms. Sharing page-aligned buffers eliminated the input and output copies. Pipeline creation overlaps loading the operation tables. Serialization, file I/O and process overhead dominate. The benchmark excludes the network, Clang, the importer, llc, partial linking and Kbuild.

The Linux host took 117.2 s to build the reference Image from the configured tree with 14 jobs. Separately, replaying the C files into optimized bitcode took 110.2 s, import and residual code generation took 6.1 s, and merge, symbol checks and incremental linking took about 7.5 s. The optional direct parser sweep cost another 35.4 s. The research workflow uses a reference build to capture commands and compare objects. There is no demonstrated end-to-end speedup.

The Image is 11,423,752 bytes versus 5,787,656 for Clang. Before register allocation it was 13,258,760 bytes. The current allocator uses four registers between calls and reuses stack slots across nonoverlapping live ranges. Further work should target redundant moves, spills, stack frames and memory traffic.

## Reproduce

Use a private scratch directory on Linux. The scripts replace build outputs there. They expect the upstream Linux 6.12.6 archive, LLVM and Clang 21 with development headers, LLD, standard Kbuild dependencies, Python 3 with pyelftools, cpio, qemu-aarch64 and qemu-system-aarch64. Set `QEMU_AARCH64` and `QEMU_USER_AARCH64` for nonstandard locations. The boot tests used QEMU 10.2.1, 512 MiB RAM, GICv3 and two Cortex-A72 CPUs. The Mac needs Xcode's Metal tools. Use the same gpucc revision on both machines.

### Linux preparation

From the repository root, place the original archive at `benchmarks/linux-6.12.6.tar.xz` or supply its absolute path to `reference.sh`. The script checks its digest. Keep this shell's working directory and variables for the link step.

```sh
make -j8 metal test-metal-arm64-kernel
scripts="$PWD/scripts/arm64_kernel"
work=$(mktemp -d "$PWD/build/arm64-linux-XXXXXX")
cd "$work"
source "$scripts/env.sh"
bash "$scripts/reference.sh"
python3 "$scripts/prepare.py" --probe
```

The reference build derives from tinyconfig with SMP, serial, initramfs, networking, PCI and ext4 enabled. See [the exact configuration commands](../scripts/arm64_kernel/reference.sh). The preparation step reads archive membership and each saved Kbuild command. It keeps optimized bitcode under `ir`, per-function decisions under `split` and the direct parser's first diagnostic for each file in `probe.json`. Use `--resplit` to reuse the bitcode after changing the importer.

### Apple Silicon

Build the two binaries in the Mac checkout. Create a fresh work directory on the Mac. From Linux, set `mac_work` to the SSH destination of that directory, for example `host:gpucc/build/arm64-linux`.

```sh
# On the Mac, in the repository root
make -j8 metal metal-arm64-kernel
mkdir -p build/arm64-linux

# On Linux, in the scratch directory
rsync -a --include='*/' --include='*.gir' --include='*.i' --exclude='*' split direct-input "$mac_work/"

# On the Mac, in the repository root
cd build/arm64-linux
python3 ../../scripts/arm64_kernel/metal.py --direct
python3 ../../scripts/arm64_kernel/bench.py
```

The Metal check compares emitted words, branch metadata and fixups against the CPU path. Transfer the objects back and complete both boot tests on Linux.

```sh
rsync -a "$mac_work/objmac" "$mac_work/direct-mac" .
python3 "$scripts/link.py" --direct
python3 "$scripts/link.py"
bash "$scripts/exercise.sh"
python3 "$scripts/audit.py" gpu exercise
```

The plain image is `gpu/Image`. The additional initcall lives only in `exercise/Image`. The script restores the original Makefile, relinks and requires the plain image to remain byte-identical. Reboot either image with `bash "$scripts/boot.sh" gpu` or `bash "$scripts/boot.sh" exercise`. Omit `--probe`, `--direct`, the direct input and output transfers, and the first link invocation for just the hybrid build.

## Scope and limitations

The direct compiler writes little-endian ELF64 relocatables with static AArch64 references, explicit RELA addends, weak symbols, custom sections, alignments and the tested Linux export markers. It uses unsigned plain char, eight-byte AAPCS64 stack slots and the Linux convention for outgoing variadic arguments. Darwin-only initialization, TLS and direct Linux va_list operations are rejected. Use the integer and pointer subset for kernel work. The direct driver has no general guarantee that arbitrary C expressions are free of floating-point or vector instructions.

The importer accepts the tested freestanding integer ABI and scalar LLVM operations. It uses explicit phi edge copies, general registers only and a 1,536-byte local frame bound. Clang handles unsupported functions in their entirety. The largest remaining groups were 3,495 functions with nonscalar values, including multi-output assembly, and 1,023 with unsupported assembly forms. Special entry sections, ABI-changing attributes, aliases and unsupported intrinsics also limit coverage. This build disabled modules, stack protection, KASLR, pointer authentication and kernel BTI. The results apply to this configuration and emulation only. A production kernel, other LLVM versions and booting directly on Apple hardware remain untested.
