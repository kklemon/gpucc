#!/bin/bash
# Add the test to the disposable build only. Restore and compare the
# uninstrumented Image before starting QEMU.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env.sh"
test -s gpu/Image
mkdir -p exercise
cd linux-6.12.6
test ! -e lib/gpucc_boot_test.c
cp -p lib/Makefile ../exercise/Makefile.orig
restore() {
    cp -p ../exercise/Makefile.orig lib/Makefile
    rm -f lib/gpucc_boot_test.c
}
trap restore EXIT
cp "$here/gpucc_boot_test.c" lib/gpucc_boot_test.c
printf '\nobj-y += gpucc_boot_test.o\n' >> lib/Makefile
make -j"$JOBS" Image >../exercise/build.log 2>&1 || { tail -24 ../exercise/build.log; exit 1; }
cp arch/arm64/boot/Image vmlinux System.map .config ../exercise/
for unit in lib/math/{gcd,int_pow,int_sqrt,lcm} lib/{hweight,bsearch}; do
    cmp "$unit.o" "../combined/$unit.o"
done
restore
trap - EXIT
make -j"$JOBS" Image >../exercise/restore.log 2>&1 || { tail -18 ../exercise/restore.log; exit 1; }
cmp arch/arm64/boot/Image ../gpu/Image
cd ..
bash "$here/boot.sh" exercise
grep GPUCC_ARM64_PASS exercise/boot.log
