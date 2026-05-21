# Copyright (c) 2024-2026 Lux Industries Inc.
# SPDX-License-Identifier: BSD-3-Clause-Eco
#
# Benchmark Suite for Lux GPU
#
# Build:
#   cmake -B build -DLUX_GPU_BUILD_BENCHMARKS=ON
#   cmake --build build
#
# Run:
#   ./build/benchmarks/bench_all

cmake_minimum_required(VERSION 3.20)

# This is meant to be included from parent CMakeLists.txt
# Can also be built standalone:
if(NOT TARGET luxgpu_core)
    project(lux-gpu-benchmarks VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)

    # Find parent library
    find_library(LUXGPU_CORE luxgpu_core HINTS ${CMAKE_CURRENT_SOURCE_DIR}/../build)
    if(NOT LUXGPU_CORE)
        message(FATAL_ERROR "luxgpu_core not found. Build parent project first.")
    endif()

    add_library(luxgpu_core SHARED IMPORTED)
    set_target_properties(luxgpu_core PROPERTIES
        IMPORTED_LOCATION ${LUXGPU_CORE}
    )
    target_include_directories(luxgpu_core INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    )
endif()

# =============================================================================
# Benchmark Executables
# =============================================================================

# Common header
set(BENCH_COMMON_HEADER ${CMAKE_CURRENT_SOURCE_DIR}/bench_common.hpp)

# Tensor benchmarks
add_executable(bench_tensor
    bench_tensor.cpp
    ${BENCH_COMMON_HEADER}
)
target_include_directories(bench_tensor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(bench_tensor PRIVATE luxgpu_core)

# Crypto benchmarks
add_executable(bench_crypto
    bench_crypto.cpp
    ${BENCH_COMMON_HEADER}
)
target_include_directories(bench_crypto PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(bench_crypto PRIVATE luxgpu_core)

# FHE benchmarks
add_executable(bench_fhe
    bench_fhe.cpp
    ${BENCH_COMMON_HEADER}
)
target_include_directories(bench_fhe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(bench_fhe PRIVATE luxgpu_core)

# FHE PBS bench — measures end-to-end TFHE programmable bootstrap latency
# across (CPU, Metal-schoolbook, Metal-NTT-fused) including a bit-exact
# correctness gate against the CPU reference.
add_executable(bench_fhe_pbs
    bench_fhe_pbs.cpp
    ${BENCH_COMMON_HEADER}
)
target_include_directories(bench_fhe_pbs PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(bench_fhe_pbs PRIVATE luxgpu_core)

# Ecrecover benchmark
add_executable(bench_ecrecover
    ${CMAKE_CURRENT_SOURCE_DIR}/../test/bench_ecrecover.cpp
    ${BENCH_COMMON_HEADER}
)
target_include_directories(bench_ecrecover PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(bench_ecrecover PRIVATE luxgpu_core)

# Comprehensive benchmark suite
add_executable(bench_all
    bench_all.cpp
    ${BENCH_COMMON_HEADER}
)
target_include_directories(bench_all PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(bench_all PRIVATE luxgpu_core)

# =============================================================================
# google-benchmark suite (bench_gb_main): luxgpu vs reference libs
#
# Compares luxgpu CPU + Metal against the static-linked reference libraries
# from luxcpp/crypto/build/<algo>/lib<algo>.a + lib<algo>_cpu.a.
#
# Build: cmake -B build -DLUX_GPU_BUILD_BENCHMARKS=ON -DLUX_GPU_BUILD_GB_BENCH=ON
# Run:   ./build/benchmarks/bench_gb_main --benchmark_out=/tmp/bench-gb.json \
#                                        --benchmark_out_format=json
# Render: python3 benchmarks/gb_render_md.py /tmp/bench-gb.json > /tmp/bench.md
# =============================================================================

option(LUX_GPU_BUILD_GB_BENCH "Build google-benchmark suite (bench_gb_main)" OFF)

if(LUX_GPU_BUILD_GB_BENCH)
    # Locate google-benchmark — homebrew installs to /opt/homebrew on Apple
    # Silicon and /usr/local on Intel macOS / Linux. find_package picks up the
    # canonical CMake config file shipped with the brew (or apt) install.
    find_package(benchmark CONFIG REQUIRED)

    # Resolve reference static libs from luxcpp/crypto/build. The parent
    # CMakeLists already populates LUX_CRYPTO_BUILD_DIR; fall back to the
    # sibling default if we're standalone.
    if(NOT DEFINED LUX_CRYPTO_BUILD_DIR)
        set(LUX_CRYPTO_BUILD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../crypto/build)
    endif()

    set(GB_REF_LIBS)
    set(GB_REF_MISSING)
    foreach(algo bls bn254 blake3 keccak poseidon secp256k1 ed25519
                 mldsa mlkem slhdsa ntt)
        # Two static libs per algo:
        #   lib<algo>.a       — extern "C" wrapper (the symbols we call)
        #   lib<algo>_cpu.a   — CPU implementation backing the wrapper
        set(_a_cabi ${LUX_CRYPTO_BUILD_DIR}/${algo}/lib${algo}.a)
        set(_a_cpu  ${LUX_CRYPTO_BUILD_DIR}/${algo}/lib${algo}_cpu.a)
        if(EXISTS ${_a_cabi} AND EXISTS ${_a_cpu})
            list(APPEND GB_REF_LIBS ${_a_cabi} ${_a_cpu})
        else()
            list(APPEND GB_REF_MISSING ${algo})
        endif()
    endforeach()

    # libbls.a forwards bls_* -> bls12_381_* which live in libbls_signature_oracle.a.
    # The oracle in turn depends on libbls_fused_oracle.a (G1/G2 math) and the
    # blst static lib pulled by the crypto build into libbls_cpu.a.
    set(_bls_sig_oracle ${LUX_CRYPTO_BUILD_DIR}/bls/libbls_signature_oracle.a)
    set(_bls_fused      ${LUX_CRYPTO_BUILD_DIR}/bls/libbls_fused_oracle.a)
    if(EXISTS ${_bls_sig_oracle})
        list(APPEND GB_REF_LIBS ${_bls_sig_oracle})
    endif()
    if(EXISTS ${_bls_fused})
        list(APPEND GB_REF_LIBS ${_bls_fused})
    endif()

    # blst (host-side BLS12-381 primitives) ships as a fetched dep. Look at the
    # blst-oracle subbuild layout used by crypto/CMakeLists.txt.
    set(_blst_lib ${LUX_CRYPTO_BUILD_DIR}/blst-oracle/src/blst_oracle/libblst.a)
    if(EXISTS ${_blst_lib})
        list(APPEND GB_REF_LIBS ${_blst_lib})
    endif()

    if(GB_REF_MISSING)
        message(WARNING "bench_gb_main: missing reference libs for: ${GB_REF_MISSING}. "
                "Refs for those ops will return N/A in the report.")
    endif()

    add_executable(bench_gb_main
        bench_gb_main.cpp
        bench_gb_common.hpp
    )
    target_include_directories(bench_gb_main PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    )
    target_link_libraries(bench_gb_main PRIVATE
        luxgpu_core
        benchmark::benchmark
        ${GB_REF_LIBS}
    )

    # -O3 -march=native for the bench harness; the reference libs are already
    # built with their own per-archive optimization flags.
    if(CMAKE_BUILD_TYPE STREQUAL "Release" OR NOT CMAKE_BUILD_TYPE)
        target_compile_options(bench_gb_main PRIVATE -O3 -DNDEBUG)
        # -march=native gives the harness access to NEON / SVE2 / AVX2 etc.
        # without affecting the linked reference impls (they have their own
        # flags). On Apple Silicon, clang accepts -march=native and maps it
        # to the host arch.
        if(NOT MSVC)
            target_compile_options(bench_gb_main PRIVATE -march=native)
        endif()
    endif()

    # Suppress some warnings that the bench fixture triggers when reinterpreting
    # uint8_t* as bool* for the std::vector<bool> workaround.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(bench_gb_main PRIVATE
            -Wno-error=conversion
            -Wno-error=sign-conversion
            -Wno-error=shadow
        )
    endif()

    # Apple-specific framework deps that the static libs reference transitively
    # (Metal backend in libbn254/libsecp256k1 etc. uses CoreFoundation paths).
    if(APPLE)
        target_link_libraries(bench_gb_main PRIVATE
            "-framework Foundation"
        )
    endif()

    install(TARGETS bench_gb_main RUNTIME DESTINATION bin/benchmarks)
endif()

# =============================================================================
# Compiler Flags
# =============================================================================

# Enable optimizations for benchmarks
if(CMAKE_BUILD_TYPE STREQUAL "Release" OR NOT CMAKE_BUILD_TYPE)
    target_compile_options(bench_tensor PRIVATE -O3 -DNDEBUG)
    target_compile_options(bench_crypto PRIVATE -O3 -DNDEBUG)
    target_compile_options(bench_fhe PRIVATE -O3 -DNDEBUG)
    target_compile_options(bench_fhe_pbs PRIVATE -O3 -DNDEBUG)
    target_compile_options(bench_ecrecover PRIVATE -O3 -DNDEBUG)
    target_compile_options(bench_all PRIVATE -O3 -DNDEBUG)
endif()

# Enable warnings
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set(BENCH_WARNINGS -Wall -Wextra -Wpedantic)
    target_compile_options(bench_tensor PRIVATE ${BENCH_WARNINGS})
    target_compile_options(bench_crypto PRIVATE ${BENCH_WARNINGS})
    target_compile_options(bench_fhe PRIVATE ${BENCH_WARNINGS})
    target_compile_options(bench_fhe_pbs PRIVATE ${BENCH_WARNINGS})
    target_compile_options(bench_ecrecover PRIVATE ${BENCH_WARNINGS})
    target_compile_options(bench_all PRIVATE ${BENCH_WARNINGS})
endif()

# =============================================================================
# OpenMP (optional, for CPU reference)
# =============================================================================

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(bench_tensor PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(bench_crypto PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(bench_fhe PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(bench_fhe_pbs PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(bench_ecrecover PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(bench_all PRIVATE OpenMP::OpenMP_CXX)
endif()

# =============================================================================
# Custom Targets
# =============================================================================

# Run all benchmarks
add_custom_target(run_benchmarks
    COMMAND $<TARGET_FILE:bench_all>
    DEPENDS bench_all
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running comprehensive benchmark suite..."
)

# Run individual benchmark suites
add_custom_target(run_tensor_benchmarks
    COMMAND $<TARGET_FILE:bench_tensor>
    DEPENDS bench_tensor
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running tensor benchmarks..."
)

add_custom_target(run_crypto_benchmarks
    COMMAND $<TARGET_FILE:bench_crypto>
    DEPENDS bench_crypto
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running crypto benchmarks..."
)

add_custom_target(run_fhe_benchmarks
    COMMAND $<TARGET_FILE:bench_fhe>
    DEPENDS bench_fhe
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running FHE benchmarks..."
)

add_custom_target(run_fhe_pbs_benchmark
    COMMAND $<TARGET_FILE:bench_fhe_pbs>
    DEPENDS bench_fhe_pbs
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running FHE PBS benchmark (CPU vs Metal schoolbook vs Metal NTT-fused)..."
)

# =============================================================================
# Installation
# =============================================================================

install(TARGETS bench_tensor bench_crypto bench_fhe bench_fhe_pbs bench_ecrecover bench_all
    RUNTIME DESTINATION bin/benchmarks
)

install(FILES ${BENCH_COMMON_HEADER}
    DESTINATION include/lux/gpu/benchmarks
)
