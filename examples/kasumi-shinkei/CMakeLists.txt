cmake_minimum_required(VERSION 3.16)
project(kasumi_shinkei LANGUAGES C CXX)

# Build directly against the GGML sources from this checkout.
# Keep the experimental target out of the default llama.cpp build.
option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
add_subdirectory(../../ggml ggml EXCLUDE_FROM_ALL)
if(NOT TARGET ggml-cpu OR GGML_BACKEND_DL)
    message(FATAL_ERROR "Use -DGGML_CPU=ON -DGGML_BACKEND_DL=OFF for the Shinkei CPU check")
endif()

add_library(shinkei-ggml STATIC sse-ggml.cpp hybrid.cpp)
target_compile_features(shinkei-ggml PUBLIC cxx_std_17)
target_link_libraries(shinkei-ggml PUBLIC ggml::ggml)

add_executable(shinkei-check check-ggml.cpp sse.cpp)
target_link_libraries(shinkei-check PRIVATE shinkei-ggml)
enable_testing()
add_test(NAME shinkei-ggml-parity COMMAND shinkei-check)

# Host-only fixture uses binary pipes and materializes a full FP32 layer.
if(UNIX AND NOT CMAKE_CROSSCOMPILING)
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
    target_link_libraries(shinkei PRIVATE shinkei-ggml)
    target_link_options(shinkei PRIVATE "-Wl,-z,max-page-size=16384")
endif()
