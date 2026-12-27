cmake_minimum_required(VERSION 3.16)
project(kasumi_shinkei LANGUAGES C CXX)

# Build directly against the GGML sources from this checkout.
# Keep the experimental target out of the default llama.cpp build.
option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
add_subdirectory(../../ggml ggml EXCLUDE_FROM_ALL)
if(NOT TARGET ggml-cpu OR GGML_BACKEND_DL)
    message(FATAL_ERROR "Use -DGGML_CPU=ON -DGGML_BACKEND_DL=OFF for the Shinkei CPU check")
endif()

add_library(shinkei-ggml STATIC sse-ggml.cpp)
target_compile_features(shinkei-ggml PUBLIC cxx_std_17)
target_link_libraries(shinkei-ggml PUBLIC ggml::ggml)

add_executable(shinkei-check check-ggml.cpp sse.cpp)
target_link_libraries(shinkei-check PRIVATE shinkei-ggml)
enable_testing()
add_test(NAME shinkei-ggml-parity COMMAND shinkei-check)
