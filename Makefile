CC := gcc
PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib/gpucc

# GPU backend:
#   cuda        nvcc                    NVIDIA
#   clang-cuda  clang++ -x cuda         NVIDIA, needs the CUDA SDK (CUDA_PATH) for headers/libdevice/ptxas
#   hip         hipcc (clang++ -x hip)  AMD, ROCm
BACKEND ?= $(if $(shell command -v nvcc 2>/dev/null),cuda,$(if $(shell command -v hipcc 2>/dev/null),hip,cuda))

# Extra flags for every GPU compile and link, e.g. --rocm-path=...
GPU_EXTRA_FLAGS ?=

# The sources type-pun freely (uint4 copies of uint16_t tables, word-wise string compares), which
# clang's type-based alias analysis is entitled to miscompile.
CLANG_CXXFLAGS := -std=c++17 -fno-strict-aliasing

# clang (hipcc, clang-cuda) picks the GCC installation with the highest version, preferring some
# target triples over others: a cross compiler such as Fedora's x86_64-linux-gnu-gcc wins over the
# native x86_64-redhat-linux one, and its libstdc++ lacks the host's bits/c++config.h. Pin clang
# to the GCC that $(CC) itself uses.
GCC_INSTALL_DIR ?= $(patsubst %/,%,$(dir $(shell $(CC) -print-libgcc-file-name 2>/dev/null)))
CLANG_GCC_FLAGS := $(if $(GCC_INSTALL_DIR),--gcc-install-dir=$(GCC_INSTALL_DIR))

# Per-object flags: $(call gpu_flags,<opt level>,<device assembler opt level>,<host needs AVX2: y|>)
ifeq ($(BACKEND),hip)
  HIPCC ?= hipcc
  # AMD ISA (gfx902, gfx1100, ...) of the first GPU in the build machine. Empty: left to hipcc.
  GPU_ARCH ?= $(shell $$(hipconfig --hipclangpath 2>/dev/null)/amdgpu-arch 2>/dev/null | head -n1)
  GPUCXX := $(HIPCC) $(if $(GPU_ARCH),--offload-arch=$(GPU_ARCH)) $(CLANG_GCC_FLAGS) $(GPU_EXTRA_FLAGS)
  # -mllvm -keep-loops: without it SimplifyCFG threads `if (lane == 0)` branches through loop headers,
  #   so the lanes of a warp reach the next __shfl_sync in different loop iterations: lane 0's value
  #   is never broadcast and the work-stealing loops spin forever.
  # -Wno-unused-value: HIP marks every hipError_t [[nodiscard]]; teardown paths (cudaFree,
  #   cudaEventDestroy) ignore it by design.
  # -real-true16 (gfx11 only): with 16-bit register instructions enabled, ROCm 7.2's LLVM crashes in
  #   post-RA pseudo expansion of k_pp_expand_misses. The host pass warns that it ignores the feature.
  GPU_CXXFLAGS := $(CLANG_CXXFLAGS) -mllvm -keep-loops -Wno-unused-value \
                  $(if $(filter gfx11%,$(GPU_ARCH)),-Xclang -target-feature -Xclang -real-true16)
  gpu_flags = -O$(1) $(if $(3),-Xarch_host -mavx2)
  GPU_LIBS := -lamdhip64
else
  GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo $(if $(filter cuda,$(BACKEND)),native,sm_75))
  ifeq ($(BACKEND),clang-cuda)
    CLANGXX ?= clang++
    CUDA_PATH ?= /usr/local/cuda
    GPUCXX := $(CLANGXX) --cuda-path=$(CUDA_PATH) --cuda-gpu-arch=$(GPU_ARCH) $(CLANG_GCC_FLAGS) $(GPU_EXTRA_FLAGS)
    GPU_CXXFLAGS := $(CLANG_CXXFLAGS)
    gpu_flags = -x cuda -O$(1) -Xcuda-ptxas -O$(2) $(if $(3),-Xarch_host -mavx2)
    GPU_LIBS := -L$(CUDA_PATH)/lib64 -Wl,-rpath,$(CUDA_PATH)/lib64 -lcudart
  else ifeq ($(BACKEND),cuda)
    NVCC ?= nvcc
    GPUCXX := $(NVCC) -arch=$(GPU_ARCH) $(GPU_EXTRA_FLAGS)
    GPU_CXXFLAGS := -std=c++17
    gpu_flags = -O$(1) --ptxas-options=-O$(2) $(if $(3),-Xcompiler -O3$(comma)-mavx2)
    GPU_LIBS :=
  else
    $(error BACKEND must be cuda, clang-cuda or hip, not '$(BACKEND)')
  endif
endif
comma := ,

OBJS := build/frontend.o build/arch_abc.o build/arch_d.o build/main.o
BACKEND_HDRS := src/common.cuh src/gpu_backend.cuh src/compiler_api.hpp

all: build/gpucc build/gpucc-client

build:
	mkdir -p build

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/frontend.o: src/frontend.cu $(BACKEND_HDRS) src/gpu_cub.cuh src/gpu_soft_float.cuh src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh | build
	$(GPUCXX) $(GPU_CXXFLAGS) $(call gpu_flags,3,3) -c $< -o $@

build/arch_abc.o: src/arch_abc.cu $(BACKEND_HDRS) src/gpu_cub.cuh src/gpu_x86_enc.cuh src/gpu_soft_float.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_elf.cuh | build
	$(GPUCXX) $(GPU_CXXFLAGS) $(call gpu_flags,2,1) -c $< -o $@

build/arch_d.o: src/arch_d.cu $(BACKEND_HDRS) src/gpu_cub.cuh src/gpu_x86_enc.cuh src/gpu_soft_float.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_ir.cuh src/gpu_parse_lean.cuh src/gpu_elf.cuh src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp | build
	$(GPUCXX) $(GPU_CXXFLAGS) $(call gpu_flags,3,2,y) -c $< -o $@

build/main.o: src/main.cu $(BACKEND_HDRS) src/host_vfs.hpp src/host_elf_merge.hpp | build
	$(GPUCXX) $(GPU_CXXFLAGS) $(call gpu_flags,3,1,y) -c $< -o $@

build/gpucc: $(OBJS)
	$(GPUCXX) $(OBJS) $(GPU_LIBS) -o $@

test: all
	@echo "==> Running macro stringification tests..."
	./build/gpucc tests/stringify_test.c -o build/test_stringify && ./build/test_stringify
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> Running C11 atomics test suite..."
	./build/gpucc tests/atomics_test.c -lpthread -o build/test_atomics && ./build/test_atomics
	@echo "==> Running library builtins test suite..."
	./build/gpucc tests/builtins_test.c -lm -o build/test_builtins && ./build/test_builtins
	@echo "==> Running conformance test suite..."
	./build/gpucc tests/conformance_test.c -o build/test_conformance && ./build/test_conformance
	./build/gpucc tests/vector_test.c -o build/test_vector && ./build/test_vector
	@# Before GCC 14, libgcc cannot convert between decimal types and __int128
	./build/gpucc -std=c2y $$(nm "$$($(CC) -print-libgcc-file-name)" 2>/dev/null | grep -q "T __bid_fixddti" || echo -DNO_DECIMAL_INT128) tests/c23_test.c -o build/test_c23 && ./build/test_c23
	@echo "==> All test suites passed!"

clean:
	rm -f build/*.o build/gpucc build/gpucc-client build/test_*

# gpucc finds its headers via ../include next to the real binary, so keep both in a private
# LIBDIR and symlink into bin. No dependency on `all`: never run the CUDA build under sudo.
install:
	@test -x build/gpucc -a -x build/gpucc-client || { echo "run 'make' first"; exit 1; }
	install -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(LIBDIR)/bin" "$(DESTDIR)$(LIBDIR)/include"
	install -m 755 build/gpucc build/gpucc-client "$(DESTDIR)$(LIBDIR)/bin/"
	install -m 644 include/*.h "$(DESTDIR)$(LIBDIR)/include/"
	ln -sf "$(LIBDIR)/bin/gpucc" "$(LIBDIR)/bin/gpucc-client" "$(DESTDIR)$(PREFIX)/bin/"

uninstall:
	rm -f "$(DESTDIR)$(PREFIX)/bin/gpucc" "$(DESTDIR)$(PREFIX)/bin/gpucc-client"
	rm -rf "$(DESTDIR)$(LIBDIR)"

.PHONY: all test clean install uninstall
