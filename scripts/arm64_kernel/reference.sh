#!/bin/bash
# Run in a new disposable directory. The mixed build reuses this Kbuild tree.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env.sh"
archive=${1:-"$here/../../benchmarks/linux-6.12.6.tar.xz"}
if test -e linux-6.12.6 || test -e ref; then echo 'Use a fresh working directory' >&2; exit 1; fi
echo "d450ab215de4e1f8bb85e0f4216760fa33fd024b4526b144f4ce0d9012b29c9e  $archive" | sha256sum -c -
mkdir ref
tar xf "$archive"
cd linux-6.12.6
make -s tinyconfig >../config.log 2>&1 || { tail -20 ../config.log; exit 1; }
scripts/config -e ARCH_VIRT -e PRINTK -e TTY -e SERIAL_AMBA_PL011 -e SERIAL_AMBA_PL011_CONSOLE -e SERIAL_EARLYCON -e SMP -e ARM_PSCI_FW -e ARM_GIC -e ARM_GIC_V3 -e BLK_DEV_INITRD -e BINFMT_ELF -e FUTEX -e PCI -e NET -e UNIX -e INET -e PROC_FS -e SYSFS -e FILE_LOCKING -e TMPFS -e SHMEM -e BLOCK -e EXT4_FS -e DEVTMPFS -e HIGH_RES_TIMERS -e POSIX_TIMERS -e MULTIUSER -e EPOLL -e EVENTFD -e SIGNALFD -e TIMERFD -d DEBUG_INFO -d RANDOMIZE_BASE -d ARM64_PTR_AUTH -d ARM64_BTI_KERNEL -d ARM64_SVE -d STACKPROTECTOR -d ARM64_PAN -d ARM64_MTE -d MODULES -d LOCALVERSION_AUTO
make -s olddefconfig >>../config.log 2>&1 || { tail -20 ../config.log; exit 1; }
grep -E '^CONFIG_(ARM64=|ARCH_VIRT|SMP=|ARM_PSCI_FW|ARM_GIC|SERIAL_AMBA|BLK_DEV_INITRD|BINFMT_ELF|PROC_FS|NR_CPUS|PRINTK=)' .config
time make -j"$JOBS" Image >../build.log 2>&1 || { tail -25 ../build.log; exit 1; }
tail -6 ../build.log
ls -lh arch/arm64/boot/Image vmlinux
cp arch/arm64/boot/Image vmlinux System.map .config ../ref/
cd ..
bash "$here/boot.sh" ref
