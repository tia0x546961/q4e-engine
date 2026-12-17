cmake_minimum_required(VERSION 3.28)
project(q4e LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Blackwell RTX 5060 native architecture (sm_120a enables native FP8/NVFP4/MXFP4 MMA)
set(CMAKE_CUDA_ARCHITECTURES 120a-real)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -mtune=native -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -Xptxas=-v --expt-relaxed-constexpr")

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include)

add_library(q4e_core STATIC
    src/gguf.cpp
    src/packer.cpp
    src/tokenizer.cpp
    src/ple_store.cpp
    src/cpu_moe_avx512.cpp
)
target_link_libraries(q4e_core PUBLIC Threads::Threads)

add_library(q4e_engine STATIC
    src/cuda_kernels.cu
    src/dec_tc_kernels.cu
    src/vhead_kernels.cu
    src/dflash2_kernels.cu
    src/dflash2.cpp
    src/engine.cpp
    src/prefix_cache.cpp
    src/chat_template.cpp
)
target_link_libraries(q4e_engine PUBLIC q4e_core CUDA::cudart)

add_executable(q4e-pack src/q4e_pack_main.cpp)
target_link_libraries(q4e-pack PRIVATE q4e_core)

add_executable(q4e-verify src/q4e_verify_main.cpp)
target_link_libraries(q4e-verify PRIVATE q4e_engine)

add_executable(q4e-server src/q4e_server_main.cpp)
target_link_libraries(q4e-server PRIVATE q4e_engine)

add_executable(build_nvfp4_pack tools/build_nvfp4_pack.cpp)
target_link_libraries(build_nvfp4_pack PRIVATE q4e_engine)

add_executable(build_cold_q3k_mirror tools/build_cold_q3k_mirror.cpp)
target_link_libraries(build_cold_q3k_mirror PRIVATE q4e_core)

add_executable(m0_hw_bench bench/m0_hw_bench.cu)
target_link_libraries(m0_hw_bench PRIVATE CUDA::cudart Threads::Threads)
target_compile_options(m0_hw_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-march=native,-pthread>
)
