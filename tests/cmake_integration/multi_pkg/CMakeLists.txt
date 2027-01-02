cmake_minimum_required(VERSION 3.16)
project(multi_pkg C)

enable_testing()

# 1. Static library with PIC enabled and nested headers
add_library(core STATIC
    src/core_a.c
    src/core_b.c
    src/unrelated.c
)
set_target_properties(core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# 2. Versioned shared library with hidden default visibility and constructor
add_library(mathx SHARED
    src/mathx.c
)
set_target_properties(mathx PROPERTIES
    VERSION 2.1.0
    SOVERSION 2
    C_VISIBILITY_PRESET hidden
)
target_compile_options(mathx PRIVATE -fvisibility=hidden)
target_include_directories(mathx PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mathx PRIVATE core m)

# 3. Dynamically loadable MODULE plugin calling host_plugin_hook() in app_cli
add_library(plug MODULE
    src/plug.c
)
target_include_directories(plug PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# 4. PIE executable exporting symbols (-rdynamic) for plug and linking mathx + dl
add_executable(app_cli
    src/app_cli.c
)
set_target_properties(app_cli PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    ENABLE_EXPORTS ON
)
target_link_options(app_cli PRIVATE -pie)
target_link_libraries(app_cli PRIVATE mathx ${CMAKE_DL_LIBS})

add_test(NAME run_app COMMAND app_cli $<TARGET_FILE:plug>)
