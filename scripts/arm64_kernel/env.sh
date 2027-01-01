# Use the same Kbuild identity on every incremental link.
export ARCH=arm64 LLVM=1 KBUILD_BUILD_TIMESTAMP="Fri Jan 1 00:00:00 UTC 2027" KBUILD_BUILD_USER=gpucc KBUILD_BUILD_HOST=armtest KBUILD_BUILD_VERSION=1
export JOBS=${JOBS:-14}
