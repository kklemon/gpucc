# Optional Kbuild bridge. Run from the repository root.
OUT ?= build/k64
K := src/metal/kernel
CXXFLAGS ?= -O3 -std=c++17
ifeq ($(shell uname),Darwin)
LIB := $(OUT)/kernel.metallib
DRIVER := $(K)/dispatch.mm
LINK := -fobjc-arc -framework Metal -framework Foundation
endif
.PHONY: all import
all: $(OUT)/gpucc-kernel-arm64
import: $(OUT)/import
$(OUT):
	mkdir -p $@
$(OUT)/import: $(K)/import.cpp $(K)/ir.hpp | $(OUT)
	$(CXX) $(CXXFLAGS) $$(llvm-config --cxxflags) -fexceptions $< $$(llvm-config --ldflags --libs core irreader bitwriter) -o $@
$(OUT)/gpucc-kernel-arm64: $(K)/driver.cpp $(K)/ir.hpp $(K)/lower.hpp $(DRIVER) src/metal/arm64_elf.cpp src/metal/arm64_macho.hpp $(LIB) | $(OUT)
	$(CXX) $(CXXFLAGS) $< $(DRIVER) src/metal/arm64_elf.cpp $(LINK) -o $@
$(OUT)/kernel.metallib: $(K)/kernel.metal $(K)/lower.hpp $(K)/ir.hpp | $(OUT)
	xcrun metal -std=metal3.1 -c $< -o $(OUT)/kernel.air
	xcrun metallib $(OUT)/kernel.air -o $@
