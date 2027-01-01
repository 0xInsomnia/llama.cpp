cmake_minimum_required(VERSION 3.16)
project(kasumi_shinkei LANGUAGES C CXX)

# Build directly against the GGML sources from this checkout.
# Keep the experimental target out of the default llama.cpp build.
option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
add_subdirectory(../../ggml ggml EXCLUDE_FROM_ALL)
if(NOT TARGET ggml-cpu OR GGML_BACKEND_DL)
    message(FATAL_ERROR "Use -DGGML_CPU=ON -DGGML_BACKEND_DL=OFF for the Shinkei CPU check")
endif()

# Compile the local active-bank kernel with the same vector helpers as GDN.
target_sources(ggml-cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/active-banks.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/q6-events.cpp")
add_library(shinkei-ggml STATIC sse-ggml.cpp hybrid.cpp)
target_compile_features(shinkei-ggml PUBLIC cxx_std_17)
target_link_libraries(shinkei-ggml PUBLIC ggml::ggml)

add_executable(shinkei-check check-ggml.cpp sse.cpp)
target_link_libraries(shinkei-check PRIVATE shinkei-ggml)
enable_testing()
add_test(NAME shinkei-ggml-parity COMMAND shinkei-check)

# Host-only fixture uses binary pipes and materializes a full FP32 layer.
if(UNIX AND NOT CMAKE_CROSSCOMPILING)
    add_executable(shinkei-q6 check-q6.cpp)
    target_link_libraries(shinkei-q6 PRIVATE shinkei-ggml)
    add_test(NAME shinkei-q6-parity COMMAND shinkei-q6)
    add_executable(shinkei-active check-active.cpp)
    target_link_libraries(shinkei-active PRIVATE shinkei-ggml)
    add_test(NAME shinkei-active-parity COMMAND shinkei-active)
    add_executable(shinkei-window check-window.cpp)
    target_link_libraries(shinkei-window PRIVATE shinkei-ggml)
    add_test(NAME shinkei-window-parity COMMAND shinkei-window)
    add_executable(shinkei-spikes check-spikes.cpp)
    target_link_libraries(shinkei-spikes PRIVATE shinkei-ggml)
    add_test(NAME shinkei-spikes COMMAND shinkei-spikes)
    add_executable(shinkei-placement check-placement.cpp)
    target_compile_features(shinkei-placement PRIVATE cxx_std_17)
    add_test(NAME shinkei-placement COMMAND shinkei-placement)
    add_executable(shinkei-fixture check-hybrid.cpp)
    target_link_libraries(shinkei-fixture PRIVATE shinkei-ggml)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
                        RESULT_VARIABLE numpy_status ERROR_QUIET)
        if(numpy_status EQUAL 0)
            add_test(NAME shinkei-hybrid-parity
                     COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check-hybrid.py"
                             $<TARGET_FILE:shinkei-fixture>)
        endif()
    endif()
endif()

if(UNIX)
    add_executable(shinkei-decode decode.cpp)
    target_link_libraries(shinkei-decode PRIVATE shinkei-ggml)
endif()

if(ANDROID)
    add_library(shinkei SHARED decode.cpp)
    target_compile_definitions(shinkei PRIVATE SHINKEI_JNI)
    # Match the ARM requirement already selected for GGML in the release build.
    if(ANDROID_ABI STREQUAL "arm64-v8a" AND GGML_CPU_ARM_ARCH STREQUAL "armv8.2-a+dotprod")
        target_compile_options(shinkei PRIVATE "-march=armv8.2-a+dotprod")
        if (NOT BUILD_SHARED_LIBS)
            target_sources(ggml-cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/q4-arm.c")
            target_link_options(shinkei PRIVATE "-Wl,--wrap=ggml_vec_dot_q4_K_q8_K")
        endif()
    endif()
    target_link_libraries(shinkei PRIVATE shinkei-ggml ${CMAKE_DL_LIBS})
    target_link_options(shinkei PRIVATE "-Wl,-z,max-page-size=16384")
endif()

# Host shader compiler, Android system Vulkan loader. CPU-only is the default.
option(SHINKEI_VULKAN "Experimental Q6_K output projection for Android" OFF)
if(ANDROID AND SHINKEI_VULKAN)
    find_program(SHINKEI_GLSLANG glslangValidator NO_CMAKE_FIND_ROOT_PATH)
    if(NOT SHINKEI_GLSLANG)
        message(FATAL_ERROR "Install glslangValidator or set SHINKEI_GLSLANG")
    endif()
    set(SPV_HEADER "${CMAKE_CURRENT_BINARY_DIR}/head-spv.h")
    add_custom_command(OUTPUT "${SPV_HEADER}"
        COMMAND "${SHINKEI_GLSLANG}" -V "${CMAKE_CURRENT_SOURCE_DIR}/head.comp"
                --vn head_spv -o "${SPV_HEADER}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/head.comp" VERBATIM)
    target_sources(shinkei PRIVATE vk-head.cpp "${SPV_HEADER}")
    target_include_directories(shinkei PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(shinkei PRIVATE SHINKEI_VULKAN)
    target_link_libraries(shinkei PRIVATE vulkan)
endif()
