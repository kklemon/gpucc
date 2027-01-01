#!/bin/bash
set -eu
root=$PWD
name=$1
case "$name" in ref|gpu|exercise|direct) ;; *) exit 2;; esac
qemu=${QEMU_AARCH64:-"$root/tools/usr/bin/qemu-system-aarch64"}
if ! test -x "$qemu"; then qemu=qemu-system-aarch64; fi
test -f "$name/Image"
if ! test -s initrd.cpio; then
 mkdir -p ramfs/dev
 cat > init.S <<'EOF'
.text
.global _start
_start:
 mov x0,#1
 adr x1,msg
 mov x2,#(past-msg)
 mov x8,#64
 svc #0
 ldr w0,=0xfee1dead
 ldr w1,=0x28121969
 ldr w2,=0x4321fedc
 mov x3,#0
 mov x8,#142
 svc #0
 mov x0,#1
 mov x8,#93
 svc #0
msg: .ascii "ARM64_INIT_OK\n"
past:
EOF
 clang --target=aarch64-linux-gnu -nostdlib -fuse-ld=lld -static -Wl,-z,max-page-size=65536 init.S -o ramfs/init
 (cd ramfs; printf 'dev\ninit\n' | cpio -o --quiet --owner 0:0 -H newc) >initrd.cpio
fi
timeout 65 "$qemu" -M virt,gic-version=3 -cpu cortex-a72 -m 512M -smp 2 -nodefaults -display none -serial stdio -no-reboot -nic none -kernel "$name/Image" -initrd initrd.cpio -append 'console=ttyAMA0 earlycon=pl011,0x9000000 nokaslr panic=-1 rdinit=/init' -d in_asm -D "$name/trace.log" > "$name/boot.log" 2>&1 || { tail -24 "$name/boot.log"; exit 1; }
grep -E 'Linux version|SMP:|smp: Brought|ARM64_INIT_OK|Power down|panic|WARNING:' "$name/boot.log" || true
grep -q 'smp: Brought up .*2 CPUs' "$name/boot.log"
grep -q 'ARM64_INIT_OK' "$name/boot.log"
grep -qi 'power down' "$name/boot.log"
if grep -Eq 'Kernel panic|WARNING:|Oops:|BUG:|GPUCC_ARM64_FAIL' "$name/boot.log"; then exit 1; fi
