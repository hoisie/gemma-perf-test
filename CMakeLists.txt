cmake_minimum_required(VERSION 3.20)
project(gemma_blue_benchmark CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use the prebuilt llama.cpp shared libraries from the submodule's own build/.
set(LLAMA_DIR "${CMAKE_SOURCE_DIR}/llama.cpp")
set(LLAMA_BUILD "${LLAMA_DIR}/build")

# Google Benchmark (built from the submodule). We disable its tests / gtest
# requirement so we don't need a vendored gtest.
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/benchmark EXCLUDE_FROM_ALL)

add_executable(gemma_blue_benchmark gemma_blue_benchmark.cpp)

target_include_directories(gemma_blue_benchmark PRIVATE
    "${LLAMA_DIR}/include"
    "${LLAMA_DIR}/ggml/include"
    "${LLAMA_DIR}/tools/mtmd")

target_link_directories(gemma_blue_benchmark PRIVATE
    "${LLAMA_BUILD}/bin")

target_link_libraries(gemma_blue_benchmark PRIVATE
    benchmark::benchmark
    mtmd llama ggml ggml-cpu ggml-base)

set_target_properties(gemma_blue_benchmark PROPERTIES
    BUILD_RPATH "${LLAMA_BUILD}/bin"
    INSTALL_RPATH "${LLAMA_BUILD}/bin")

target_compile_options(gemma_blue_benchmark PRIVATE -O3 -march=native)
