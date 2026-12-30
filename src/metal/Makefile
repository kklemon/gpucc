# Run from the repository root with make -f src/metal/Makefile
OUT := build/metal
SRC := src/metal
CXXFLAGS ?= -O3 -std=c++17
OBJECTS := $(OUT)/compiler.o $(OUT)/main.o
ifeq ($(shell uname),Darwin)
OBJECTS += $(OUT)/metal.o
LIB := $(OUT)/lexer.metallib
LINK := -framework Metal -framework Foundation -Wl,-sectcreate,__TEXT,__gpucc,$(LIB)
endif
$(OUT)/gpucc: $(OBJECTS) $(LIB)
	$(CXX) $(OBJECTS) $(LINK) -pthread -o $@
$(OUT):
	mkdir -p $@
$(OUT)/%.o: $(SRC)/%.cpp | $(OUT)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@
$(OUT)/metal.o: $(SRC)/metal.mm | $(OUT)
	$(CXX) $(CXXFLAGS) -fobjc-arc -MMD -MP -c $< -o $@
$(OUT)/lexer.metallib: $(SRC)/lexer.metal src/common.cuh src/gpu_lexer.cuh | $(OUT)
	xcrun metal -std=metal3.1 -Wno-c++17-extensions -c $< -o $(OUT)/lexer.air
	xcrun metallib $(OUT)/lexer.air -o $@
-include $(OBJECTS:.o=.d)
