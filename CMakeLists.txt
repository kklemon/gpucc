cmake_minimum_required(VERSION 3.20)

# Auto-detect GPU compute capability if CMAKE_CUDA_ARCHITECTURES is not explicitly specified
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _GPU_CC
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    string(REGEX REPLACE "\n.*" "" _GPU_CC "${_GPU_CC}")
    string(REPLACE "." "" _GPU_CC "${_GPU_CC}")
    if(_GPU_CC MATCHES "^[0-9]+$")
        set(CMAKE_CUDA_ARCHITECTURES "${_GPU_CC}" CACHE STRING "CUDA SM architecture" FORCE)
    else()
        set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA SM architecture" FORCE)
    endif()
endif()

project(gpucc LANGUAGES C CXX CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Enforce -rdc=false (no relocatable device code) globally for maximum SASS/register efficiency
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

if(EXISTS "${CMAKE_SOURCE_DIR}/scripts/fast_ccache.py" AND NOT DEFINED ENV{GPUCC_NO_BUILD_CACHE})
    set(CMAKE_C_COMPILER_LAUNCHER "${CMAKE_SOURCE_DIR}/scripts/fast_ccache.py" CACHE STRING "" FORCE)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CMAKE_SOURCE_DIR}/scripts/fast_ccache.py" CACHE STRING "" FORCE)
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CMAKE_SOURCE_DIR}/scripts/fast_ccache.py" CACHE STRING "" FORCE)
endif()

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Zero-CUDA pure-C thin client
add_executable(gpucc-client src/daemon/gpucc_client.c)
target_include_directories(gpucc-client PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_compile_options(gpucc-client PRIVATE -O2 -Wall -Wextra)

# Pure-host C++ modules (compiled natively by g++ -O3 -mavx2, zero nvcc overhead!)
add_library(gpucc_host OBJECT
    src/host/elf/ar_reader.cpp
    src/host/elf/ar_writer.cpp
    src/host/elf/elf_merge.cpp
    src/host/diag/diag_printer.cpp
    src/host/verify/ir_elf_verify.cpp
    src/host/asm/mini_elf_builder.cpp
    src/host/asm/att_expr.cpp
    src/host/asm/att_parser.cpp
    src/host/asm/att_encoder.cpp
    src/host/asm/gas_serialize.cpp
    src/host/asm/inproc_asm.cpp
    src/host/vfs/vfs_cache.cpp
    src/host/vfs/persistent_cache.cpp
    src/host/vfs/vfs_scanner.cpp
    src/host/vfs/pch_planner.cpp
    src/host/vfs/vfs_upload.cpp
    src/frontend/preprocess/pp_driver.cpp
    src/frontend/frontend.cpp
    src/backend/arch_d/hybrid_finalize.cpp
    src/backend/arch_d/multi_pch.cpp
    src/backend/arch_d/arch_d_driver.cpp
    src/backend/dwarf/dwarf_builder.cpp
    src/daemon/compile_manifest.cpp
    src/daemon/daemon_link_cache.cpp
    src/daemon/image_replay_cache.cpp
    src/daemon/daemon_state.cpp
    src/daemon/daemon_ipc.cpp
    src/driver/cli.cpp
    src/driver/output_writer.cpp
    src/driver/linker.cpp
    src/driver/tu_elf_cache.cpp
    src/driver/wave_runner.cpp
)
target_include_directories(gpucc_host PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(gpucc_host PUBLIC CUDA::cudart Threads::Threads)
target_compile_definitions(gpucc_host PUBLIC GPUCC_HAS_GPU_LINKER=1)
target_compile_options(gpucc_host PRIVATE -O3 -mavx2 -Wall -Wextra -Wno-unused-parameter)

# Frontend GPU stages (-O3 --ptxas-options=-O3)
set(GPUCC_FRONTEND_CUDA_SOURCES
    src/frontend/preprocess/pp_pass0.cu
    src/frontend/preprocess/pp_presplit.cu
    src/frontend/preprocess/pp_pass1_fast.cu
    src/frontend/preprocess/pp_pass1_fallback.cu
    src/frontend/preprocess/pp_pass2.cu
    src/frontend/lexer.cu
    src/frontend/struct_index.cu
    src/driver/tu_elf_cache_gpu.cu
)
set_source_files_properties(${GPUCC_FRONTEND_CUDA_SOURCES} PROPERTIES
    COMPILE_OPTIONS "-O3;--ptxas-options=-O3;--threads=4;--split-compile=4"
)

# Backend & shared GPU stages (-O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O2)
set(GPUCC_BACKEND_CUDA_SOURCES
    src/core/gpu_primitives.cu
    src/backend/decl/decl_pass.cu
    src/backend/decl/reach_classify.cu
    src/backend/decl/icf.cu
    src/backend/codegen/parse_lean.cu
    src/backend/codegen/parse_ir.cu
    src/backend/codegen/mini_gas_pack.cu
    src/backend/ir/ir_opt_inline_sroa.cu
    src/backend/ir/ir_opt_unroll.cu
    src/backend/ir/ir_opt_loop_tco.cu
    src/backend/ir/ir_opt_cfg.cu
    src/backend/ir/ir_opt_o3_select.cu
    src/backend/ir/ir_opt_regalloc.cu
    src/backend/ir/ir_opt_simd.cu
    src/backend/ir/ir_lower_x86.cu
    src/backend/elf/elf_emit.cu
)
set_source_files_properties(${GPUCC_BACKEND_CUDA_SOURCES} PROPERTIES
    COMPILE_OPTIONS "-O3;-Xcompiler;-O3,-mavx2;--ptxas-options=-O2;--threads=4;--split-compile=4"
)

# GPU ELF64 Core & User-Space Static/Dynamic Linker
set(GPUCC_LINKER_CUDA_SOURCES
    src/linker/gpu_elf_index.cu
    src/linker/gpu_sym_resolve.cu
    src/linker/gpu_reloc_patch.cu
)
set_source_files_properties(${GPUCC_LINKER_CUDA_SOURCES} PROPERTIES
    COMPILE_OPTIONS "-O3;-Xcompiler;-O3,-mavx2;--ptxas-options=-O2;--threads=4;--split-compile=4"
)
add_library(gpucc_linker STATIC
    src/linker/elf_archive_loader.cpp
    src/linker/userspace_linker.cpp
    ${GPUCC_LINKER_CUDA_SOURCES}
)
target_include_directories(gpucc_linker PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(gpucc_linker PUBLIC CUDA::cudart Threads::Threads)
set_target_properties(gpucc_linker PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
set_source_files_properties(
    src/linker/elf_archive_loader.cpp
    src/linker/userspace_linker.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-Wall;-Wextra;-Wno-unused-parameter"
)

add_executable(gpucc-ld src/linker/gpu_ld_main.cpp)
target_include_directories(gpucc-ld PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(gpucc-ld PRIVATE gpucc_linker CUDA::cudart Threads::Threads)
set_source_files_properties(src/linker/gpu_ld_main.cpp PROPERTIES
    COMPILE_OPTIONS "-O3;-mavx2;-Wall;-Wextra;-Wno-unused-parameter"
)

# GPU-native Linux kernel linker-script engine + GPU kallsyms + GPU sorttable + fast bzImage packager
add_library(gpucc_kernel_linker STATIC
    src/linker/kernel/lds_parser.cpp
    src/linker/kernel/fast_bzimage.cpp
    src/linker/kernel/incremental_kernel_link.cpp
    src/linker/kernel/gpu_kallsyms.cu
    src/linker/kernel/gpu_sorttable.cu
    src/linker/kernel/gpu_kernel_link.cu
)
target_include_directories(gpucc_kernel_linker PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(gpucc_kernel_linker PUBLIC CUDA::cudart Threads::Threads)
set_target_properties(gpucc_kernel_linker PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
set_source_files_properties(
    src/linker/kernel/lds_parser.cpp
    src/linker/kernel/fast_bzimage.cpp
    src/linker/kernel/incremental_kernel_link.cpp
    src/linker/kernel/gpu_kernel_ld_main.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-Wall;-Wextra;-Wno-unused-parameter"
)
set_source_files_properties(
    src/linker/kernel/gpu_kallsyms.cu
    src/linker/kernel/gpu_sorttable.cu
    src/linker/kernel/gpu_kernel_link.cu
    PROPERTIES COMPILE_OPTIONS "-O3;-Xcompiler;-O3,-mavx2;--ptxas-options=-O2;--threads=4;--split-compile=4"
)

add_executable(gpucc-kernel-ld
    src/linker/kernel/gpu_kernel_ld_main.cpp
    src/core/gpu_primitives.cu
)
target_include_directories(gpucc-kernel-ld PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(gpucc-kernel-ld PRIVATE gpucc_kernel_linker CUDA::cudart Threads::Threads)

# Main GPU C compiler
add_executable(gpucc
    $<TARGET_OBJECTS:gpucc_host>
    src/driver/main.cpp
    ${GPUCC_FRONTEND_CUDA_SOURCES}
    ${GPUCC_BACKEND_CUDA_SOURCES}
)
target_include_directories(gpucc PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(gpucc PRIVATE GPUCC_HAS_GPU_LINKER=1)
target_link_libraries(gpucc PRIVATE gpucc_linker gpucc_kernel_linker CUDA::cudart Threads::Threads)
set_target_properties(gpucc PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

set_source_files_properties(src/driver/main.cpp PROPERTIES
    COMPILE_OPTIONS "-O3;-mavx2;-Wall;-Wextra;-Wno-unused-parameter"
)

# Pure-host C++ unit test suite (compiles & runs without launching any CUDA kernels)
add_executable(test_host_modules
    tests/test_host_modules.cpp
    src/host/elf/ar_reader.cpp
    src/host/elf/ar_writer.cpp
    src/host/elf/elf_merge.cpp
    src/host/verify/ir_elf_verify.cpp
    src/backend/dwarf/dwarf_builder.cpp
    src/host/asm/mini_elf_builder.cpp
    src/host/asm/att_expr.cpp
    src/host/asm/att_parser.cpp
    src/host/asm/att_encoder.cpp
    src/driver/cli.cpp
)
target_include_directories(test_host_modules PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_host_modules PRIVATE Threads::Threads)
target_compile_options(test_host_modules PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)

# GPU VRAM Link Arena + Daemon Link Cache unit test suite
add_executable(test_link_driver
    tests/test_link_driver.cpp
    src/host/elf/ar_reader.cpp
    src/host/asm/mini_elf_builder.cpp
    src/host/asm/att_expr.cpp
    src/host/asm/att_parser.cpp
    src/host/asm/att_encoder.cpp
    src/daemon/daemon_link_cache.cpp
    src/driver/cli.cpp
    src/driver/linker.cpp
)
target_include_directories(test_link_driver PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_link_driver PRIVATE CUDA::cudart Threads::Threads)
target_compile_options(test_link_driver PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)

# Direct Compiler-to-Linker VramObjView parity & kernel-link equivalence unit test suite
add_executable(test_vram_views
    tests/test_vram_views.cpp
    src/core/gpu_primitives.cu
)
target_include_directories(test_vram_views PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_vram_views PRIVATE gpucc_kernel_linker CUDA::cudart Threads::Threads)
set_source_files_properties(tests/test_vram_views.cpp PROPERTIES
    COMPILE_OPTIONS "-O2;-Wall;-Wextra;-Wno-unused-parameter"
)

# GPU Compile Manifest + TU Cache Lease + VFS Detailed Validation unit test suite
add_executable(test_compile_manifest_unit
    tests/test_compile_manifest_unit.cpp
    src/daemon/compile_manifest.cpp
    src/driver/cli.cpp
    src/driver/tu_elf_cache.cpp
    src/driver/tu_elf_cache_gpu.cu
    src/host/vfs/vfs_cache.cpp
    src/host/vfs/persistent_cache.cpp
)
target_include_directories(test_compile_manifest_unit PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_compile_manifest_unit PRIVATE CUDA::cudart Threads::Threads)
set_target_properties(test_compile_manifest_unit PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
target_compile_options(test_compile_manifest_unit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2;-Wall;-Wextra;-Wno-unused-parameter>
)

# Completed-Image Replay Cache + BzImageCache Validation + Incremental Kernel Linker test suite
add_executable(test_replay_patch
    tests/test_replay_patch.cpp
    src/host/elf/ar_reader.cpp
    src/daemon/daemon_link_cache.cpp
    src/daemon/image_replay_cache.cpp
    src/driver/cli.cpp
    src/core/gpu_primitives.cu
)
target_include_directories(test_replay_patch PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_replay_patch PRIVATE gpucc_kernel_linker CUDA::cudart Threads::Threads)
target_compile_options(test_replay_patch PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2;-Wall;-Wextra;-Wno-unused-parameter>)

# CTest integration (Fast PR Tier + Custom Thorough/Fuzz Targets)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
enable_testing()

add_test(NAME host_modules COMMAND $<TARGET_FILE:test_host_modules>)
set_tests_properties(host_modules PROPERTIES LABELS "cpu;fast" TIMEOUT 30)

add_test(NAME bench_harness
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_bench_harness.py
)
set_tests_properties(bench_harness PROPERTIES LABELS "cpu;fast" TIMEOUT 60)

add_test(NAME daemon_env_toggle
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_daemon_env_toggle.py
        --gpucc $<TARGET_FILE:gpucc>
        --gpucc-client $<TARGET_FILE:gpucc-client>
)
set_tests_properties(daemon_env_toggle PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 60)

add_test(NAME link_driver COMMAND $<TARGET_FILE:test_link_driver>)
set_tests_properties(link_driver PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 60)

add_test(NAME vram_views COMMAND $<TARGET_FILE:test_vram_views>)
set_tests_properties(vram_views PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 60)

add_test(NAME compile_manifest_unit COMMAND $<TARGET_FILE:test_compile_manifest_unit>)
set_tests_properties(compile_manifest_unit PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 60)

add_test(NAME compile_manifest
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_compile_manifest.py
        --gpucc $<TARGET_FILE:gpucc>
        --gpucc-client $<TARGET_FILE:gpucc-client>
)
set_tests_properties(compile_manifest PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 120)

add_test(NAME o3e_multi_manifest_lean
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_o3e_multi_manifest_lean.py
        --gpucc-bin $<TARGET_FILE:gpucc>
        --gpucc-client-bin $<TARGET_FILE:gpucc-client>
)
set_tests_properties(o3e_multi_manifest_lean PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 120)

add_test(NAME replay_patch COMMAND $<TARGET_FILE:test_replay_patch> $<TARGET_FILE:gpucc> $<TARGET_FILE:gpucc-client>)
set_tests_properties(replay_patch PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 120)

add_test(NAME headers_sharing
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_headers_sharing.py
        --gpucc-bin $<TARGET_FILE:gpucc>
        --client-bin $<TARGET_FILE:gpucc-client>
)
set_tests_properties(headers_sharing PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 120)

add_test(NAME decl_bfs_torture
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_decl_bfs_torture.py
        --gpucc-bin $<TARGET_FILE:gpucc>
)
set_tests_properties(decl_bfs_torture PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 120)

add_test(NAME startup_pipeline
    COMMAND ${CMAKE_COMMAND} -E env
        GPUCC_BIN=$<TARGET_FILE:gpucc>
        GPUCC_CLIENT_BIN=$<TARGET_FILE:gpucc-client>
        ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_startup_pipeline.py
)
set_tests_properties(startup_pipeline PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 120)

add_test(NAME c99_torture
    COMMAND sh -c "$<TARGET_FILE:gpucc> --verify ${CMAKE_SOURCE_DIR}/tests/c99_torture.c -lm -o ${CMAKE_BINARY_DIR}/test_c99_torture && ${CMAKE_BINARY_DIR}/test_c99_torture"
)
add_test(NAME kernel_features
    COMMAND sh -c "$<TARGET_FILE:gpucc> --verify -D__GNUC__=13 -funsigned-char ${CMAKE_SOURCE_DIR}/tests/kernel_features_test.c -o ${CMAKE_BINARY_DIR}/test_kernel_features && ${CMAKE_BINARY_DIR}/test_kernel_features"
)
add_test(NAME asm_torture
    COMMAND sh -c "$<TARGET_FILE:gpucc> --verify ${CMAKE_SOURCE_DIR}/tests/asm_torture.c -o ${CMAKE_BINARY_DIR}/test_asm_torture && ${CMAKE_BINARY_DIR}/test_asm_torture"
)
add_test(NAME regressions
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_regressions.py
        --gpucc $<TARGET_FILE:gpucc>
        --gpucc-client $<TARGET_FILE:gpucc-client>
)
add_test(NAME snapshots
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --suite snapshots --jobs 4 --verify
)
add_test(NAME preprocessor
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --suite preprocessor --jobs 8 --verify
)
add_test(NAME c_testsuite
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --suite c-testsuite --jobs 8 --verify
)
add_test(NAME c11_c23_conformance
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_conformance.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --suite c11-c23 --jobs 8 --verify
)
add_test(NAME abi_static_suite
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/fuzz_abi.py
        --static-suite --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --jobs 8 --verify
)
add_test(NAME diagnostics_source_mapped
    COMMAND sh -c "${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_diag_tests.py --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client> --level diagnostic --require-col --jobs 8 && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_diag_tests.py --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client> --check-valid-guards --jobs 8 && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_diag_tests.py --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client> --batch-check --batch-sample 24 --jobs 8"
)
add_test(NAME depfile_driver_compat
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_depfile_driver_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --jobs 8 --verify
)
add_test(NAME gpu_linker_conformance
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_linker_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --linker-flag=--gpu-ld --verify-elf --jobs 8
)
add_test(NAME cmake_ninja_integration
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_cmake_ninja_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --suite all --jobs 16
)
add_test(NAME dwarf_debug_info
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_dwarf_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --opt-levels O0,O1,O2,O3,Os --jobs 8 --verify
)
add_test(NAME opt_torture_matrix
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_opt_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --opt-levels O0,O1,O2,O3,Os --mixed-opt --batch-check --check-transforms
        --jobs 8 --verify
)
add_test(NAME opt_microbenchmarks_smoke
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/bench_opt_quality.py
        --quick --suite micro --modes gpucc-client:-O0,gpucc-client:-O2,gcc:-O2 --verify
)

set_tests_properties(
    c99_torture kernel_features asm_torture regressions snapshots preprocessor c_testsuite c11_c23_conformance abi_static_suite diagnostics_source_mapped depfile_driver_compat gpu_linker_conformance cmake_ninja_integration dwarf_debug_info opt_torture_matrix opt_microbenchmarks_smoke
    PROPERTIES LABELS "gpu;fast" RESOURCE_LOCK gpu_vram TIMEOUT 180
)

# On-demand thorough & nightly verification targets
add_custom_target(check-torture
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --suite all --jobs 8 --verify --xfail ${CMAKE_SOURCE_DIR}/tests/xfail/gpucc_phase1.txt
    DEPENDS gpucc gpucc-client
    USES_TERMINAL
)
add_custom_target(check-csmith
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/fuzz_csmith.py
        --profile c99-full --seeds 100 --opt-levels O0,O1,O2,O3 --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --jobs 16 --verify
    DEPENDS gpucc gpucc-client
    USES_TERMINAL
)
add_custom_target(check-opt
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_opt_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --opt-levels O0,O1,O2,O3,Os,Ofast --also-suites c11-c23,c-testsuite
        --mixed-opt --batch-check --check-transforms --jobs 8 --verify
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/fuzz_abi.py
        --static-suite --opt-levels O0,O2,O3 --mixed-opt
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client> --jobs 8 --verify
    DEPENDS gpucc gpucc-client
    USES_TERMINAL
)
add_custom_target(bench-opt-quality
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/bench_opt_quality.py
        --suite micro --modes gpucc-client:-O0,gpucc-client:-O1,gpucc-client:-O2,gpucc-client:-O3,gcc:-O0,gcc:-O2,clang:-O2
        --repeats 3 --verify --collect-ir-stats
    DEPENDS gpucc gpucc-client
    USES_TERMINAL
)
add_custom_target(check-benchmarks
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_benchmark_tests.py
        --compiler gpucc-client --compiler-bin $<TARGET_FILE:gpucc-client>
        --bench all --verify
    DEPENDS gpucc gpucc-client
    USES_TERMINAL
)
add_custom_target(check-sanitizer
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run_compute_sanitizer.py
        --gpucc $<TARGET_FILE:gpucc> --tool memcheck --extra-gpucc-arg=--verify --check-exit-code yes
        ${CMAKE_SOURCE_DIR}/tests/c99_torture.c
    DEPENDS gpucc
    USES_TERMINAL
)
add_custom_target(check-thorough
    DEPENDS check-torture check-opt check-csmith check-benchmarks check-sanitizer
)
