# Run from the repository root with make -f src/metal/Makefile
OUT := build/metal
SRC := src/metal
CXXFLAGS ?= -O3 -std=c++17
OBJECTS := $(OUT)/arm64.o $(OUT)/arm64_elf.o $(OUT)/arm64_acle.o $(OUT)/arm64_data.o $(OUT)/arm64_assembly.o $(OUT)/arm64_writer.o $(OUT)/arm64_archive.o $(OUT)/compiler.o $(OUT)/assembly.o $(OUT)/preprocess.o $(OUT)/main.o $(OUT)/daemon.o $(OUT)/clang_driver.o
ifeq ($(shell uname),Darwin)
OBJECTS += $(OUT)/metal.o
LIB := $(OUT)/lexer.metallib
HEADERS := $(OUT)/gpucc-include/tgmath.h
LINK := -framework Metal -framework Foundation -Wl,-sectcreate,__TEXT,__gpucc,$(LIB)
endif
.PHONY: all
all: $(OUT)/gpucc $(OUT)/gpucc-client
$(OUT)/gpucc-client: src/gpucc_client.c | $(OUT)
	$(CC) -O2 -DGPUCC_METAL_CLIENT $< -o $@
$(OUT)/gpucc-include/%.h: $(SRC)/include/%.h | $(OUT)
	mkdir -p $(OUT)/gpucc-include
	cp $< $@
$(OUT)/gpucc: $(OBJECTS) $(LIB) | $(HEADERS)
	$(CXX) $(OBJECTS) $(LINK) -pthread -o $@
$(OUT):
	mkdir -p $@
$(OUT)/%.o: $(SRC)/%.cpp | $(OUT)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@
$(OUT)/metal.o: $(SRC)/metal.mm | $(OUT)
	$(CXX) $(CXXFLAGS) -fobjc-arc -MMD -MP -c $< -o $@
$(OUT)/lexer.metallib: $(SRC)/lexer.metal $(SRC)/index.metal $(SRC)/preprocess.metal $(SRC)/preprocess.hpp $(SRC)/codegen.metal $(SRC)/selection.hpp $(SRC)/arm64.hpp $(SRC)/arm64_ir.hpp $(SRC)/arm64_syntax.hpp $(SRC)/arm64_writer.hpp $(SRC)/arm64_writer.metal $(SRC)/arm64_record.hpp $(SRC)/arm64_asm.hpp $(SRC)/arm64_builtin.hpp $(SRC)/arm64_neon.hpp $(SRC)/arm64_int128.hpp $(SRC)/arm64_complex.hpp $(SRC)/arm64_atomic.hpp $(SRC)/arm64_fp.hpp $(SRC)/arm64_flow.hpp $(SRC)/arm64_stmt.hpp $(SRC)/arm64_blocks.hpp $(SRC)/arm64_tree.metal $(SRC)/arm64_types.hpp $(SRC)/literal.hpp $(SRC)/arm64_decl.hpp src/gpu_x86_enc.cuh src/gpu_ir.cuh src/gpu_types.cuh src/common.cuh src/gpu_lexer.cuh | $(OUT)
	xcrun metal -std=metal3.1 -Wno-c++17-extensions -c $< -o $(OUT)/lexer.air
	xcrun metallib $(OUT)/lexer.air -o $@
-include $(OBJECTS:.o=.d)
