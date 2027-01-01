CC := gcc
NVCC := nvcc
GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo sm_75)
NVCC_FLAGS := -O2 --ptxas-options=-O1 -arch=$(GPU_ARCH) -std=c++17

OBJS := build/frontend.o build/arch_abc.o build/arch_d.o build/main.o

all: build/gpucc build/gpucc-client

build:
	mkdir -p build

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/frontend.o: src/frontend.cu src/common.cuh src/compiler_api.hpp src/gnu_ar.hpp src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh | build
	$(NVCC) -O3 --ptxas-options=-O3 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/arch_abc.o: src/arch_abc.cu src/common.cuh src/compiler_api.hpp src/gnu_ar.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_elf.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/arch_d.o: src/arch_d.cu src/common.cuh src/compiler_api.hpp src/gnu_ar.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_ir.cuh src/gpu_parse_lean.cuh src/gpu_elf.cuh src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp | build
	$(NVCC) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O2 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/main.o: src/main.cu src/common.cuh src/compiler_api.hpp src/gnu_ar.hpp src/host_vfs.hpp src/x86_linux_predefs.inc | build
	$(NVCC) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O1 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/gpucc: $(OBJS)
	$(NVCC) $(NVCC_FLAGS) $(OBJS) -o $@

test: all
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> All test suites passed!"

clean:
	rm -rf build/metal
	rm -f build/*.o build/gpucc build/gpucc-client build/test_*

.PHONY: all test clean

# Separate executable and build tree. No CUDA SDK needed for this target.
.PHONY: metal test-metal metal-arm64-kernel test-metal-arm64-kernel
metal-arm64-kernel:
	$(MAKE) -f src/metal/kernel/Makefile all

# Run the optional Linux integration test with LLVM 21 and qemu-aarch64.
test-metal-arm64-kernel: metal-arm64-kernel
	$(MAKE) -f src/metal/kernel/Makefile import
	python3 tests/metal_arm64_kernel.py build/k64

metal:
	$(MAKE) -f src/metal/Makefile
test-metal: metal
	$(CXX) -std=c++17 tests/metal_arm64_arch.cpp -o build/metal/check-arch
	build/metal/check-arch
	$(CXX) -std=c++17 tests/metal_arm64_types.cpp -o build/metal/check-types
	build/metal/check-types > build/metal/check-types.c
	$(CC) -std=c99 -pedantic-errors -fsyntax-only build/metal/check-types.c
	python3 tests/metal_backend.py build/metal/gpucc
	python3 tests/metal_arm64.py build/metal/gpucc
	python3 tests/metal_arm64_linux.py build/metal/gpucc
	python3 tests/metal_arm64_parallel.py build/metal/gpucc
	python3 tests/metal_arm64_compat.py build/metal/gpucc
	python3 tests/metal_arm64_neon.py build/metal/gpucc
	python3 tests/metal_daemon.py build/metal/gpucc
