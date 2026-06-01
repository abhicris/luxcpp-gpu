# Copyright (c) 2024-2026 Lux Industries Inc.
# SPDX-License-Identifier: BSD-3-Clause-Eco
#
# Lux GPU Core - Lightweight plugin-based GPU acceleration library
#
# This is the CORE library only. It provides:
#   - Stable ABI (backend_plugin.h)
#   - Plugin loader (dlopen/LoadLibrary)
#   - CPU fallback backend (builtin)
#   - Backend-agnostic tests
#
# Backend plugins live under lux-private/gpu-kernels/backends/ (private moat)
# and are built independently or as subprojects of this tree:
#   - backends/metal  → libluxgpu_backend_metal.dylib   (macOS arm64)
#   - backends/cuda   → libluxgpu_backend_cuda.so       (Linux/Windows)
#   - backends/webgpu → libluxgpu_backend_webgpu.so     (cross-platform)
# Set -DGPU_KERNELS_DIR=<path> to override the sibling-checkout default
# (../../lux-private/gpu-kernels relative to this file).
#
# Usage:
#   cmake -B build
#   cmake --build build

cmake_minimum_required(VERSION 3.20)

project(lux-gpu-core
    VERSION 0.5.0
    DESCRIPTION "Lightweight GPU acceleration core with plugin architecture"
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Shared library settings
set(CMAKE_MACOSX_RPATH ON)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# Set install RPATH to find libraries relative to executable
if(APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path/../lib")
elseif(UNIX)
    set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
endif()

# =============================================================================
# Compiler Warnings (enabled for all builds)
# =============================================================================

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wconversion
        -Wsign-conversion
        -Wformat=2
        -Wdouble-promotion
        -Wnull-dereference
        -Wimplicit-fallthrough
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        add_compile_options(
            -Wduplicated-cond
            -Wduplicated-branches
            -Wlogical-op
        )
    endif()
elseif(MSVC)
    add_compile_options(/W4 /permissive-)
endif()

# =============================================================================
# Options
# =============================================================================

option(LUX_GPU_BUILD_TESTS "Build tests" ON)
option(LUX_GPU_BUILD_BENCHMARKS "Build benchmark harness" OFF)
option(LUX_GPU_CPU_BACKEND "Build CPU fallback backend (recommended)" ON)
option(LUX_GPU_CPU_USE_OPENMP "Use OpenMP for CPU backend parallelization" ON)
option(LUX_GPU_METAL_BACKEND "Build Metal backend plugin (macOS only)" ON)
option(LUX_GPU_CUDA_BACKEND "Build CUDA backend plugin" OFF)
option(LUX_GPU_DAWN_BACKEND "Build Dawn/WebGPU backend plugin" OFF)
option(LUX_GPU_LINK_CRYPTO "Link luxcpp/crypto static libs for PQ/Schnorr batch ops" ON)
option(LUX_GPU_LINK_BLST   "Link blst for the canonical BLS12-381 pairing surface" ON)

# HQC (NIST PQC Round-4 selected code-based KEM). When ON the canonical
# PQClean HQC reference under luxfi/crypto/hqc/pqclean/ is compiled into
# the GPU library as the byte-equal CPU oracle. Default ON because every
# Lux node needs HQC for the family-disjoint KEM surface; can be turned
# off for minimal builds (header-only consumers).
option(LUX_GPU_HQC_KERNELS "Build HQC GPU kernels (CPU oracle from PQClean)" ON)

# Path to the PQClean HQC source tree. The canonical location is
# luxfi/crypto/hqc/pqclean/. Resolution order:
#   1. -DLUX_HQC_PQCLEAN_DIR=/path (explicit override)
#   2. ${CMAKE_CURRENT_SOURCE_DIR}/../crypto/hqc/pqclean (sibling layout)
#   3. ../../lux/crypto/hqc/pqclean (when mlx is a symlinked sibling)
#   4. Disabled with a warning if none of the above resolves.
if(LUX_GPU_HQC_KERNELS)
    if(NOT DEFINED LUX_HQC_PQCLEAN_DIR)
        set(_hqc_candidates
            ${CMAKE_CURRENT_SOURCE_DIR}/../crypto/hqc/pqclean
            ${CMAKE_CURRENT_SOURCE_DIR}/../../lux/crypto/hqc/pqclean
        )
        foreach(_cand ${_hqc_candidates})
            get_filename_component(_cand_abs ${_cand} REALPATH)
            if(EXISTS ${_cand_abs}/common/fips202.c)
                set(LUX_HQC_PQCLEAN_DIR ${_cand_abs})
                break()
            endif()
        endforeach()
    endif()
    if(NOT DEFINED LUX_HQC_PQCLEAN_DIR OR NOT EXISTS ${LUX_HQC_PQCLEAN_DIR}/common/fips202.c)
        set(LUX_GPU_HQC_KERNELS OFF)
        message(WARNING "LUX_GPU_HQC_KERNELS: disabled (no fips202.c at ${LUX_HQC_PQCLEAN_DIR}/common/). Override with -DLUX_HQC_PQCLEAN_DIR=/abs/path.")
    else()
        message(STATUS "LUX_GPU_HQC_KERNELS: enabled (PQClean source at ${LUX_HQC_PQCLEAN_DIR})")
    endif()
endif()

# Auto-detect crypto build dir (sibling layout: ../crypto/build). Caller can
# override with -DLUX_CRYPTO_BUILD_DIR=/path/to/crypto/build.
if(LUX_GPU_LINK_CRYPTO)
    if(NOT DEFINED LUX_CRYPTO_BUILD_DIR)
        set(LUX_CRYPTO_BUILD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../crypto/build)
    endif()
    # bn254 + modexp added 2026-05-25 to back lux_bn254_pairing + lux_modexp
    # public C API (LUX_GPU_BACKEND_ABI_VERSION 6). v7 ABI surface
    # (BLS12-381 EIP-2537 + KZG EIP-4844 + DEX CLOB) does NOT delegate to
    # any luxcpp/crypto c-abi today — those ops return NOT_SUPPORTED on
    # the CPU backend, the cevm wrapper layer falls back to its own
    # blst-backed baseline. When luxcpp/crypto/{bls,kzg}/c-abi grows
    # built artefacts, add them here and the CPU ops in cpu_backend.cpp
    # swap to delegate.
    set(_lux_crypto_algos ed25519 sr25519 mldsa mlkem slhdsa blake3 bn254 modexp)
    set(LUX_CRYPTO_LIBS)
    set(_lux_crypto_missing FALSE)
    foreach(algo ${_lux_crypto_algos})
        # Each algorithm exposes two static libs:
        #   lib<algo>.a       — c-abi wrapper (extern "C" symbols)
        #   lib<algo>_cpu.a   — CPU implementation backing the c-abi
        # Both required because the c-abi forwards to lux::crypto::<algo>::...
        set(_lib_cabi ${LUX_CRYPTO_BUILD_DIR}/${algo}/lib${algo}.a)
        set(_lib_cpu  ${LUX_CRYPTO_BUILD_DIR}/${algo}/lib${algo}_cpu.a)
        foreach(_lib ${_lib_cabi} ${_lib_cpu})
            if(EXISTS ${_lib})
                list(APPEND LUX_CRYPTO_LIBS ${_lib})
            else()
                message(WARNING "LUX_GPU_LINK_CRYPTO: missing ${_lib}")
                set(_lux_crypto_missing TRUE)
            endif()
        endforeach()
    endforeach()
    # Also link the sr25519-crust transitive dep (Rust static lib).
    set(_sr_crust ${LUX_CRYPTO_BUILD_DIR}/_deps/sr25519_crust-build/libsr25519-crust.a)
    if(EXISTS ${_sr_crust})
        list(APPEND LUX_CRYPTO_LIBS ${_sr_crust})
    endif()
    if(_lux_crypto_missing)
        set(LUX_GPU_LINK_CRYPTO OFF)
        message(STATUS "LUX_GPU_LINK_CRYPTO: disabled (some libs missing — run ${LUX_CRYPTO_BUILD_DIR} configure first)")
    else()
        message(STATUS "LUX_GPU_LINK_CRYPTO: enabled (${LUX_CRYPTO_BUILD_DIR})")
    endif()
endif()

# Propagate HAS_CRYPTO + LUX_CRYPTO_DIR to the gpu-kernels backend subprojects
# so their threshold_ops.hpp resolves the secp256k1/cpp/{curve,field} headers.
if(LUX_GPU_LINK_CRYPTO)
    set(HAS_CRYPTO TRUE)
    if(NOT DEFINED LUX_CRYPTO_DIR)
        set(LUX_CRYPTO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../crypto CACHE PATH "luxcpp/crypto source root")
    endif()
endif()

# blst — canonical BLS12-381 pairing implementation. Sourced from the
# crypto/build/blst-oracle/ External-Project mirror that already underwrites
# every Lux consensus surface using BLS. Pulled into the GPU stack so the
# pairing op surface (op_bls12_381_pairing, op_kzg_open, op_kzg_verify, G2
# add/mul) has one canonical algorithm + answer across CPU / Metal / CUDA.
if(LUX_GPU_LINK_BLST)
    if(NOT DEFINED LUX_BLST_LIB)
        set(LUX_BLST_LIB ${CMAKE_CURRENT_SOURCE_DIR}/../crypto/build/blst-oracle/src/blst_oracle/libblst.a)
    endif()
    if(NOT DEFINED LUX_BLST_INCLUDE_DIR)
        set(LUX_BLST_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../crypto/build/blst-oracle/src/blst_oracle/bindings)
    endif()
    if(EXISTS ${LUX_BLST_LIB} AND EXISTS ${LUX_BLST_INCLUDE_DIR}/blst.h)
        message(STATUS "LUX_GPU_LINK_BLST: enabled (lib=${LUX_BLST_LIB})")
    else()
        set(LUX_GPU_LINK_BLST OFF)
        message(STATUS "LUX_GPU_LINK_BLST: disabled (libblst.a or blst.h not found — pairing ops will return NOT_SUPPORTED)")
    endif()
endif()

# =============================================================================
# Core Library (Static + Shared)
# =============================================================================

# Core sources - just the essentials
set(CORE_SOURCES
    src/gpu_core.cpp
    src/kernel_loader.cpp
    src/zk_ops.cpp
    src/zk_groth16.cpp
)

# CPU backend (builtin, optional but recommended)
if(LUX_GPU_CPU_BACKEND)
    list(APPEND CORE_SOURCES src/cpu_backend.cpp)
endif()

# Canonical BLS12-381 pairing surface — single static library that every
# backend (CPU built-in here, Metal/CUDA plugins) links against. Pulling
# the cpp directly into multiple targets would duplicate-symbol; the
# library indirection enforces one and only one definition.
if(LUX_GPU_LINK_BLST)
    add_library(luxgpu_bls12_381_host STATIC src/bls12_381_host.cpp)
    target_include_directories(luxgpu_bls12_381_host
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${LUX_BLST_INCLUDE_DIR}
    )
    target_compile_definitions(luxgpu_bls12_381_host PUBLIC LUX_GPU_LINK_BLST=1)
    # blst lives in libblst.a; consumers transitively pull it through.
    target_link_libraries(luxgpu_bls12_381_host PUBLIC ${LUX_BLST_LIB})
    set_target_properties(luxgpu_bls12_381_host PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME "luxgpu_bls12_381_host"
    )
endif()

# =============================================================================
# HQC PQClean reference object libraries.
#
# Each parameter set is its own translation-unit triplet because the
# PQClean reference uses #define macros (PARAM_N, PARAM_K, etc.) that
# differ between modes. We compile each mode into its own OBJECT
# library with the per-mode include path, then bundle them all into
# the canonical hqc_pqclean static library.
#
# All three modes coexist in one Go binary because PQClean namespaces
# every exported function (PQCLEAN_HQC{128,192,256}_CLEAN_*). Internal
# helpers are static and per-TU so they don't collide either.
# =============================================================================

if(LUX_GPU_HQC_KERNELS)
    # Shared SHAKE/Keccak implementation. PQClean's fips202.c is
    # unnamespaced (the symbols are shake256_inc_*, etc.) but it is
    # compiled once and linked against all three mode sets.
    add_library(luxgpu_hqc_fips202 OBJECT
        ${LUX_HQC_PQCLEAN_DIR}/common/fips202.c
    )
    target_include_directories(luxgpu_hqc_fips202 PRIVATE
        ${LUX_HQC_PQCLEAN_DIR}/common
    )
    set_target_properties(luxgpu_hqc_fips202 PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_STANDARD 99
    )
    if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
        # PQClean code is reference-quality but triggers our maximum
        # warnings (shadowing, sign-conversion). Silence those for the
        # PQClean TUs only — we don't own the source.
        target_compile_options(luxgpu_hqc_fips202 PRIVATE
            -Wno-shadow -Wno-conversion -Wno-sign-conversion
            -Wno-unused-function -Wno-unused-variable
            -Wno-unused-parameter
        )
    endif()

    # Per-mode object libraries. Each consumes its own clean/ tree.
    foreach(mode 128 192 256)
        file(GLOB _hqc_${mode}_srcs
            ${LUX_HQC_PQCLEAN_DIR}/hqc-${mode}/clean/*.c
        )
        add_library(luxgpu_hqc_${mode} OBJECT ${_hqc_${mode}_srcs})
        target_include_directories(luxgpu_hqc_${mode} PRIVATE
            ${LUX_HQC_PQCLEAN_DIR}/hqc-${mode}/clean
            ${LUX_HQC_PQCLEAN_DIR}/common
        )
        set_target_properties(luxgpu_hqc_${mode} PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            C_STANDARD 99
        )
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(luxgpu_hqc_${mode} PRIVATE
                -Wno-shadow -Wno-conversion -Wno-sign-conversion
                -Wno-unused-function -Wno-unused-variable
                -Wno-unused-parameter -Wno-missing-field-initializers
            )
        endif()
    endforeach()

    # The HQC kernel TUs themselves (Lux-owned). These compile against
    # only the lux/gpu/hqc.h public API and the hqc_pqclean_bridge.h
    # forward decls — no PQClean header leakage.
    #
    # NOTE: hqc_seed_rng.c provides lux_hqc_randombytes (the TLS
    # buffer reader), but NOT the unscoped `randombytes` symbol that
    # PQClean calls. The unscoped symbol is supplied by the
    # luxgpu_hqc_standalone_rng static library, which is a separate
    # link unit so that Go bindings (luxfi/crypto/hqc with its own
    # randombytes_shim.c) can omit it cleanly.
    set(LUX_HQC_KERNEL_SOURCES
        src/hqc_seed_rng.c
        src/hqc_gf2_polymul.cpp
        src/hqc_reed_solomon.cpp
        src/hqc_reed_muller.cpp
        src/hqc_host.cpp
    )
    add_library(luxgpu_hqc_kernels OBJECT ${LUX_HQC_KERNEL_SOURCES})
    target_include_directories(luxgpu_hqc_kernels PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    set_target_properties(luxgpu_hqc_kernels PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_STANDARD 99
        CXX_STANDARD 17
    )

    # Standalone `randombytes` shim. Only test binaries / command-
    # line tools link this; Go bindings provide their own strong
    # definition and omit this static library at link time.
    add_library(luxgpu_hqc_standalone_rng STATIC
        src/hqc_standalone_randombytes.c
    )
    set_target_properties(luxgpu_hqc_standalone_rng PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_STANDARD 99
        OUTPUT_NAME "luxgpu_hqc_standalone_rng"
    )

    # Final static library that bundles every HQC object together.
    # This is the artefact the GPU core + accel bindings link against.
    # Does NOT include the standalone randombytes shim (which is in a
    # separate lib above).
    add_library(luxgpu_hqc STATIC
        $<TARGET_OBJECTS:luxgpu_hqc_kernels>
        $<TARGET_OBJECTS:luxgpu_hqc_fips202>
        $<TARGET_OBJECTS:luxgpu_hqc_128>
        $<TARGET_OBJECTS:luxgpu_hqc_192>
        $<TARGET_OBJECTS:luxgpu_hqc_256>
    )
    target_include_directories(luxgpu_hqc PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    set_target_properties(luxgpu_hqc PROPERTIES
        OUTPUT_NAME "luxgpu_hqc"
        POSITION_INDEPENDENT_CODE ON
    )

    # OpenMP for the batch loops.
    if(LUX_GPU_CPU_USE_OPENMP)
        find_package(OpenMP)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(luxgpu_hqc_kernels PRIVATE OpenMP::OpenMP_CXX)
            target_link_libraries(luxgpu_hqc PUBLIC OpenMP::OpenMP_CXX)
        endif()
    endif()
endif()

# =============================================================================
# ML-DSA / Dilithium (FIPS 204) and SLH-DSA / Magnetar (FIPS 205) host wrappers.
#
# Same pattern as luxgpu_bls12_381_host: a single static library that every
# backend (CPU, Metal, CUDA) links against. The cpp translation units use
# libdispatch on Apple and std::thread on Linux to parallelize across the
# batch dimension. Per-element work invokes lux_crypto_mldsa / lux_crypto_slhdsa
# (the PQClean reference wrappers), which the caller must link.
#
# Decomplection: parallelism (here) is decoupled from primitive evaluation
# (in luxcpp/crypto). When a Metal/CUDA kernel substrate lands at
# luxcpp/crypto/{mldsa,slhdsa}/gpu/<backend>/ this library becomes the CPU
# correctness oracle and floor.
# src/dilithium_host.cpp and src/slhdsa_sign_host.cpp are referenced but
# not present in this branch — the .cpp files were not pushed alongside
# the CMakeLists.txt edit that added these targets. Build them only when
# the source files actually exist; otherwise skip cleanly so cross-arch
# CI (Linux/CUDA, macOS/Metal) can still configure.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/dilithium_host.cpp)
    add_library(luxgpu_dilithium_host STATIC src/dilithium_host.cpp)
    target_include_directories(luxgpu_dilithium_host
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_target_properties(luxgpu_dilithium_host PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME "luxgpu_dilithium_host"
    )
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/slhdsa_sign_host.cpp)
    add_library(luxgpu_slhdsa_host STATIC src/slhdsa_sign_host.cpp)
    target_include_directories(luxgpu_slhdsa_host
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_target_properties(luxgpu_slhdsa_host PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME "luxgpu_slhdsa_host"
    )
endif()

# Static library (for embedding in Go/Rust)
add_library(luxgpu_core_static STATIC ${CORE_SOURCES})

target_include_directories(luxgpu_core_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_definitions(luxgpu_core_static PRIVATE
    LUX_GPU_BUILDING_CORE
    $<$<BOOL:${LUX_GPU_CPU_BACKEND}>:LUX_GPU_CPU_BACKEND>
    LUX_GPU_LINK_CRYPTO=$<BOOL:${LUX_GPU_LINK_CRYPTO}>
    LUX_GPU_LINK_BLST=$<BOOL:${LUX_GPU_LINK_BLST}>
)

set_target_properties(luxgpu_core_static PROPERTIES
    OUTPUT_NAME "luxgpu"
    POSITION_INDEPENDENT_CODE ON
)

if(LUX_GPU_LINK_BLST)
    target_include_directories(luxgpu_core_static PRIVATE ${LUX_BLST_INCLUDE_DIR})
endif()

# Shared library (for dynamic linking)
add_library(luxgpu_core SHARED ${CORE_SOURCES})

target_include_directories(luxgpu_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_definitions(luxgpu_core PRIVATE
    LUX_GPU_BUILDING_CORE
    $<$<BOOL:${LUX_GPU_CPU_BACKEND}>:LUX_GPU_CPU_BACKEND>
    LUX_GPU_LINK_CRYPTO=$<BOOL:${LUX_GPU_LINK_CRYPTO}>
    LUX_GPU_LINK_BLST=$<BOOL:${LUX_GPU_LINK_BLST}>
)

if(LUX_GPU_LINK_BLST)
    target_include_directories(luxgpu_core PRIVATE ${LUX_BLST_INCLUDE_DIR})
endif()

# Link dl for plugin loading (Unix)
if(NOT WIN32)
    target_link_libraries(luxgpu_core PRIVATE dl)
    target_link_libraries(luxgpu_core_static INTERFACE dl)
endif()

# Link luxcpp/crypto static libs for PQ/Schnorr batch ops (CPU backend).
if(LUX_GPU_LINK_CRYPTO AND LUX_CRYPTO_LIBS)
    target_link_libraries(luxgpu_core PRIVATE ${LUX_CRYPTO_LIBS})
    target_link_libraries(luxgpu_core_static INTERFACE ${LUX_CRYPTO_LIBS})
endif()

# Link the canonical BLS12-381 pairing static lib (which transitively pulls
# libblst.a). Every backend reaches the same TU via this single entry.
if(LUX_GPU_LINK_BLST)
    target_link_libraries(luxgpu_core PRIVATE luxgpu_bls12_381_host)
    target_link_libraries(luxgpu_core_static PUBLIC luxgpu_bls12_381_host)
endif()

# Link HQC kernels. The static library is PUBLIC so downstream
# consumers (luxfi/accel cgo bindings) reach the same TU through a
# single entry point.
if(LUX_GPU_HQC_KERNELS)
    target_link_libraries(luxgpu_core PUBLIC luxgpu_hqc)
    target_link_libraries(luxgpu_core_static PUBLIC luxgpu_hqc)
    target_compile_definitions(luxgpu_core PUBLIC LUX_GPU_HQC_KERNELS=1)
    target_compile_definitions(luxgpu_core_static PUBLIC LUX_GPU_HQC_KERNELS=1)
endif()

# OpenMP for CPU backend (optional)
if(LUX_GPU_CPU_BACKEND AND LUX_GPU_CPU_USE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(luxgpu_core PRIVATE OpenMP::OpenMP_CXX)
        target_link_libraries(luxgpu_core_static PRIVATE OpenMP::OpenMP_CXX)
        message(STATUS "CPU backend using OpenMP for parallelization")
    endif()
endif()

set_target_properties(luxgpu_core PROPERTIES
    OUTPUT_NAME "luxgpu"
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

# =============================================================================
# Backend plugins live under lux-private/gpu-kernels/backends/ and are built
# as subprojects of this CMake tree when a sibling checkout is present:
#   - backends/metal  → libluxgpu_backend_metal.dylib   (macOS arm64)
#   - backends/cuda   → libluxgpu_backend_cuda.so       (Linux/Windows)
#   - backends/webgpu → libluxgpu_backend_webgpu.so     (cross-platform)
#
# Override the checkout location with -DGPU_KERNELS_DIR=...
# Public-only builds (without lux-private) silently skip plugin subprojects;
# the CPU backend in this repo remains the authoritative reference.
# =============================================================================

if(NOT GPU_KERNELS_DIR)
    # Back-compat: accept the legacy LUX_PRIVATE_GPU_KERNELS_DIR var.
    if(LUX_PRIVATE_GPU_KERNELS_DIR)
        set(GPU_KERNELS_DIR "${LUX_PRIVATE_GPU_KERNELS_DIR}")
    else()
        set(GPU_KERNELS_DIR
            "${CMAKE_CURRENT_SOURCE_DIR}/../../lux-private/gpu-kernels"
            CACHE PATH "Path to lux-private/gpu-kernels checkout (for plugin builds)")
    endif()
endif()

if(APPLE AND LUX_GPU_METAL_BACKEND AND EXISTS ${GPU_KERNELS_DIR}/backends/metal/CMakeLists.txt)
    set(LUX_GPU_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE PATH "Canonical GPU ABI include dir" FORCE)
    add_subdirectory(${GPU_KERNELS_DIR}/backends/metal ${CMAKE_BINARY_DIR}/metal_backend)
    set(HAS_METAL_BACKEND TRUE)
    message(STATUS "Metal backend: ENABLED (built from ${GPU_KERNELS_DIR}/backends/metal)")
    message(STATUS "  Plugin: ${CMAKE_BINARY_DIR}/metal_backend/libluxgpu_backend_metal.dylib")
    message(STATUS "  To use: LUX_GPU_BACKEND_PATH=${CMAKE_BINARY_DIR}/metal_backend")
else()
    set(HAS_METAL_BACKEND FALSE)
endif()

set(HAS_CUDA_BACKEND FALSE)

# WebGPU/Dawn backend plugin. backends/webgpu carries the canonical WGSL
# kernel set + plugin sources; wiring it as a subproject (rather than
# expecting a pre-installed dylib) keeps consumers from juggling two build
# trees. Gating: caller opts in via -DLUX_GPU_DAWN_BACKEND=ON.
if(LUX_GPU_DAWN_BACKEND AND EXISTS ${GPU_KERNELS_DIR}/backends/webgpu/CMakeLists.txt)
    set(LUX_GPU_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE PATH "Canonical GPU ABI include dir" FORCE)
    add_subdirectory(${GPU_KERNELS_DIR}/backends/webgpu ${CMAKE_BINARY_DIR}/webgpu_backend)
    set(HAS_DAWN_BACKEND TRUE)
    message(STATUS "WebGPU/Dawn backend: ENABLED (built from ${GPU_KERNELS_DIR}/backends/webgpu)")
    message(STATUS "  Plugin: ${CMAKE_BINARY_DIR}/webgpu_backend/libluxgpu_backend_webgpu${CMAKE_SHARED_LIBRARY_SUFFIX}")
    message(STATUS "  To use: LUX_GPU_BACKEND_PATH=${CMAKE_BINARY_DIR}/webgpu_backend")
else()
    set(HAS_DAWN_BACKEND FALSE)
endif()

# =============================================================================
# Tests (backend-agnostic)
# =============================================================================

if(LUX_GPU_BUILD_TESTS)
    enable_testing()

    add_executable(test_gpu_core test/test_core.cpp)
    target_link_libraries(test_gpu_core PRIVATE luxgpu_core)
    add_test(NAME test_gpu_core COMMAND test_gpu_core)

    add_executable(test_kernel_loader test/test_kernel_loader.cpp)
    target_link_libraries(test_kernel_loader PRIVATE luxgpu_core)
    add_test(NAME test_kernel_loader COMMAND test_kernel_loader)

    add_executable(test_zk_ops test/test_zk_ops.cpp)
    target_link_libraries(test_zk_ops PRIVATE luxgpu_core)
    add_test(NAME test_zk_ops COMMAND test_zk_ops)

    # ABI v7 smoke: exercises the 9 EIP-2537 / EIP-4844 / DEX CLOB public
    # API functions added at LUX_GPU_BACKEND_ABI_VERSION 7. Asserts vtbl
    # dispatch + NOT_SUPPORTED fallback + argument guards. When a backend
    # plugin specialises an op, the test will start failing — flip the
    # assertion to a positive KAT in this file.
    add_executable(test_abi_v7 test/test_abi_v7.cpp)
    target_link_libraries(test_abi_v7 PRIVATE luxgpu_core)
    add_test(NAME test_abi_v7 COMMAND test_abi_v7)

    # v0.3 LuxBuffer API: sanity over create / destroy / data / write / read
    # across LUX_MEM_SHARED and LUX_MEM_DEVICE. Multichain consumes this
    # surface for zero-copy MvMem SoA storage on UMA backends.
    add_executable(test_buffer_data test/test_buffer_data.cpp)
    target_link_libraries(test_buffer_data PRIVATE luxgpu_core)
    add_test(NAME test_buffer_data COMMAND test_buffer_data)

    # v0.3 Groth16 batch verify (BLS12-381). Real pairing-equation
    # round-trip plus malformed-vk / tampered-proof / mixed-batch coverage.
    # The pairing path needs blst; without it the test asserts the
    # honest NOT_SUPPORTED fallback.
    add_executable(test_zk_groth16 test/test_zk_groth16.cpp)
    target_link_libraries(test_zk_groth16 PRIVATE luxgpu_core)
    if(LUX_GPU_LINK_BLST)
        target_include_directories(test_zk_groth16 PRIVATE ${LUX_BLST_INCLUDE_DIR})
        target_link_libraries(test_zk_groth16 PRIVATE ${LUX_BLST_LIB})
        target_compile_definitions(test_zk_groth16 PRIVATE LUX_GPU_LINK_BLST=1)
    endif()
    add_test(NAME test_zk_groth16 COMMAND test_zk_groth16)

    # ABI v10 ML steel ops parity (gpu_gemm + gpu_attention) — CPU oracle
    # vs whatever backend the runtime resolves. Backends without an
    # op_gemm / op_attention vtbl slot (CPU, Metal, WebGPU today) return
    # NOT_SUPPORTED and the test skips cleanly with exit 0. On hosts where
    # the CUDA plugin is loadable (LUX_GPU_BACKEND_PATH points at a built
    # libluxgpu_backend_cuda.so) and LUX_GPU_BACKEND=cuda is set, the test
    # exercises the real launchers.
    add_executable(test_steel_parity test/test_steel_parity.cpp)
    target_link_libraries(test_steel_parity PRIVATE luxgpu_core)
    target_include_directories(test_steel_parity PRIVATE include)
    add_test(NAME test_steel_parity COMMAND test_steel_parity)
    # Best-effort: if a sibling CUDA plugin build is staged at the standard
    # gpu-kernels location, surface LUX_GPU_BACKEND_PATH so ctest picks it
    # up. Caller can still override at run time.
    set(_steel_cuda_plugin_dir "${GPU_KERNELS_DIR}/backends/cuda/build")
    if(EXISTS ${_steel_cuda_plugin_dir})
        set_tests_properties(test_steel_parity PROPERTIES
            ENVIRONMENT "LUX_GPU_BACKEND_PATH=${_steel_cuda_plugin_dir}")
    endif()

    # HQC kernel tests — exercises params query, low-level kernels
    # (GF(2)^N polymul, Reed-Solomon / Reed-Muller decode), batch
    # keypair / encaps / decaps round-trip, determinism, and implicit
    # rejection across all three NIST parameter sets.
    # Test links directly against libluxgpu_hqc to avoid pulling in
    # the full GPU core (which has unrelated link dependencies like
    # blake3); the HQC surface is self-contained and the GPU core
    # only re-exports it for plugin clients.
    if(LUX_GPU_HQC_KERNELS)
        add_executable(test_hqc test/test_hqc.cpp)
        # Order matters for static-archive resolution: the consumer
        # (luxgpu_hqc) must appear BEFORE the provider
        # (luxgpu_hqc_standalone_rng) so the unresolved `randombytes`
        # reference is on the table when the linker scans the standalone
        # archive. Putting the provider first means no objects get
        # pulled from it (nothing is undefined yet) and the consumer
        # later fails to resolve.
        target_link_libraries(test_hqc PRIVATE
            luxgpu_hqc
            luxgpu_hqc_standalone_rng
        )
        add_test(NAME test_hqc COMMAND test_hqc)
    endif()

    # Comprehensive coverage test (covers all previously untested APIs).
    # Marked RUN_SERIAL: when ctest -j8 schedules this alongside the
    # other Metal-using tests, the parallel Metal-device requests collide
    # and the OS sends SIGBUS. Serializing this single test removes the
    # contention; direct invocation always passes 53/53.
    add_executable(test_coverage_complete test/test_coverage_complete.cpp)
    target_link_libraries(test_coverage_complete PRIVATE luxgpu_core)
    add_test(NAME test_coverage_complete COMMAND test_coverage_complete)
    set_tests_properties(test_coverage_complete PROPERTIES RUN_SERIAL TRUE)

    # Edge cases and error handling tests
    add_executable(test_edge_cases test/test_edge_cases.cpp)
    target_link_libraries(test_edge_cases PRIVATE luxgpu_core)
    add_test(NAME test_edge_cases COMMAND test_edge_cases)

    # Coverage gap tests — drives the wrapper error paths and helper functions
    # that the existing suites don't reach. Links against the static lib so it
    # can see the internal plugin_loader.hpp + gpu_internal.h types it pokes.
    add_executable(test_coverage_gaps test/test_coverage_gaps.cpp)
    target_link_libraries(test_coverage_gaps PRIVATE luxgpu_core_static)
    target_include_directories(test_coverage_gaps PRIVATE include src)
    add_test(NAME test_coverage_gaps COMMAND test_coverage_gaps)

    # Backend integration test
    add_executable(test_backends test/test_backends.cpp)
    target_link_libraries(test_backends PRIVATE luxgpu_core)
    add_test(NAME test_backends COMMAND test_backends)

    # AUTO-backend contract: host-agnostic invariants every consumer relies on
    # (CPU floor, AUTO determinism, name round-trip, no AUTO leak, selected
    # backend is available). Complements test_backends (per-backend parity)
    # and test_plugin_loader (adversarial probes).
    add_executable(test_auto_backend_contract test/test_auto_backend_contract.cpp)
    target_link_libraries(test_auto_backend_contract PRIVATE luxgpu_core)
    add_test(NAME test_auto_backend_contract COMMAND test_auto_backend_contract)

    # FIPS 202 SHA3-256 + SHAKE256 batch tests (ABI v8 surface). Exercises
    # KAT vectors against the canonical PQClean reference, sponge-state
    # squeeze-length invariant for SHAKE, and N=8 batch-vs-single parity.
    # Runs against whichever backend lux_gpu_create() selects (Metal on
    # Apple Silicon, CPU otherwise).
    add_executable(test_sha3_batch test/test_sha3_batch.cpp)
    target_link_libraries(test_sha3_batch PRIVATE luxgpu_core)
    add_test(NAME test_sha3_batch COMMAND test_sha3_batch)

    # --- Adversarial plugin loader tests ---
    # Three malicious shared libraries plus the test harness that drives the
    # private plugin loader through every documented attack class. The libs
    # MUST be plain SHARED targets (not luxgpu_backend_*) so they're not
    # mistaken for a real backend; each carries a unique backend_name.
    set(LUX_TEST_BAD_PLUGIN_DIR ${CMAKE_CURRENT_BINARY_DIR}/test_plugins)
    file(MAKE_DIRECTORY ${LUX_TEST_BAD_PLUGIN_DIR})
    foreach(name bad_abi bad_vtbl_size null_slot init_returns_false no_init_symbol)
        add_library(lux_test_${name} SHARED test/plugins/${name}.cpp)
        target_include_directories(lux_test_${name} PRIVATE include)
        set_target_properties(lux_test_${name} PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY ${LUX_TEST_BAD_PLUGIN_DIR}
            PREFIX "lib"
            OUTPUT_NAME "lux_test_${name}"
        )
    endforeach()

    add_executable(test_plugin_loader test/test_plugin_loader.cpp)
    target_link_libraries(test_plugin_loader PRIVATE luxgpu_core_static)
    target_include_directories(test_plugin_loader PRIVATE include src)
    add_dependencies(test_plugin_loader
        lux_test_bad_abi lux_test_bad_vtbl_size lux_test_null_slot
    )
    # test_coverage_gaps also loads bad plugins via load_backend_from_path
    add_dependencies(test_coverage_gaps
        lux_test_bad_abi lux_test_bad_vtbl_size lux_test_null_slot
        lux_test_init_returns_false lux_test_no_init_symbol
    )
    add_test(NAME test_plugin_loader
             COMMAND test_plugin_loader ${LUX_TEST_BAD_PLUGIN_DIR})
    set_tests_properties(test_plugin_loader PROPERTIES
        ENVIRONMENT "LUX_TEST_BAD_PLUGIN_DIR=${LUX_TEST_BAD_PLUGIN_DIR}"
    )

    # Link Metal backend into test if available
    if(HAS_METAL_BACKEND)
        add_dependencies(test_backends luxgpu_backend_metal)
    endif()

    # Backend parity test — same op, both backends, asserts equality.
    if(HAS_METAL_BACKEND)
        add_executable(test_backend_parity test/test_backend_parity.cpp)
        target_link_libraries(test_backend_parity PRIVATE
            luxgpu_core_static
            luxgpu_metal_static
        )
        target_include_directories(test_backend_parity PRIVATE include src)
        # BLS12-381 KAT block links blst as an INDEPENDENT oracle (not via the
        # plugin path). Without this the bls_*_kat assertions skip cleanly.
        if(LUX_GPU_LINK_BLST)
            target_include_directories(test_backend_parity PRIVATE ${LUX_BLST_INCLUDE_DIR})
            target_link_libraries(test_backend_parity PRIVATE ${LUX_BLST_LIB})
            target_compile_definitions(test_backend_parity PRIVATE LUX_GPU_LINK_BLST=1)
        endif()
        # H-5 from red-replug: define LUXGPU_WEBGPU_ENABLED so the WGSL parity
        # block in test_backend_parity.cpp compiles. Without this the
        # wgsl_* assertions are dead code and we have no CI signal that the
        # WebGPU plugin actually delegates to the canonical helper.
        if(LUX_GPU_DAWN_BACKEND)
            target_compile_definitions(test_backend_parity PRIVATE LUXGPU_WEBGPU_ENABLED=1)
            target_link_libraries(test_backend_parity PRIVATE luxgpu_webgpu_static)
        endif()
        add_test(NAME test_backend_parity COMMAND test_backend_parity)
        set_tests_properties(test_backend_parity PROPERTIES
            ENVIRONMENT "LUX_METAL_KERNEL_PATH=${CMAKE_BINARY_DIR}/metal_backend/shaders;LUX_WGSL_KERNEL_PATH=${CMAKE_BINARY_DIR}/webgpu_backend/shaders"
        )

        # cSHAKE256 NIST SP 800-185 §A KAT — pilot for the ops/ pattern.
        # CPU + Metal both verify against the published expected_hex values.
        add_executable(test_cshake256_kat test/test_cshake256_kat.cpp)
        target_link_libraries(test_cshake256_kat PRIVATE
            luxgpu_core_static
            luxgpu_metal_static
        )
        target_include_directories(test_cshake256_kat PRIVATE include src)
        target_compile_definitions(test_cshake256_kat PRIVATE
            CSHAKE256_KAT_PATH="${GPU_KERNELS_DIR}/ops/crypto/cshake256/tests/kat_sp800_185.json"
            CSHAKE256_KAT_HAS_METAL=1
        )
        add_test(NAME test_cshake256_kat COMMAND test_cshake256_kat)

        # MSM cross-backend determinism — focused parity test for the post-MSM
        # normalize pass that canonicalizes Jacobian projective bytes. Without
        # this normalize step two backends that compute the same MSM via
        # different addition orders return algebraically-equal but byte-
        # different points, which breaks chain consensus on hybrid validator
        # pools. Asserts CPU vs Metal bit-exact for BN254 and GPU determinism
        # for BLS12-381 (no CPU BLS impl to compare against).
        add_executable(test_msm_parity test/test_msm_parity.cpp)
        target_link_libraries(test_msm_parity PRIVATE
            luxgpu_core_static
            luxgpu_metal_static
        )
        target_include_directories(test_msm_parity PRIVATE include src)
        add_test(NAME test_msm_parity COMMAND test_msm_parity)
        set_tests_properties(test_msm_parity PROPERTIES
            ENVIRONMENT "LUX_METAL_KERNEL_PATH=${CMAKE_BINARY_DIR}/metal_backend/shaders"
        )
    endif()

    # Round-trip correctness tests — sign/verify, encap/decap, NTT forward/
    # inverse, algebraic identities. Companion to the Go cgo agent which
    # roundtrips through the Go binding; this binary exercises the C++
    # surface directly (vtbl ops + c-abi reference signers).
    #
    # Needs direct linkage against secp256k1 and keccak c-abi libs (which are
    # NOT in the default LUX_CRYPTO_LIBS list because the GPU backend's CPU
    # path doesn't depend on them — they are referenced by the test only).
    set(LUX_ROUND_TRIP_EXTRA_LIBS)
    if(LUX_GPU_LINK_CRYPTO AND LUX_CRYPTO_LIBS)
        foreach(_extra secp256k1 keccak)
            set(_extra_cabi ${LUX_CRYPTO_BUILD_DIR}/${_extra}/lib${_extra}.a)
            set(_extra_cpu  ${LUX_CRYPTO_BUILD_DIR}/${_extra}/lib${_extra}_cpu.a)
            if(EXISTS ${_extra_cabi} AND EXISTS ${_extra_cpu})
                list(APPEND LUX_ROUND_TRIP_EXTRA_LIBS ${_extra_cabi} ${_extra_cpu})
            endif()
        endforeach()
    endif()
    if(HAS_METAL_BACKEND)
        add_executable(test_round_trips test/test_round_trips.cpp)
        target_link_libraries(test_round_trips PRIVATE
            luxgpu_core_static
            luxgpu_metal_static
            ${LUX_ROUND_TRIP_EXTRA_LIBS}
        )
        target_include_directories(test_round_trips PRIVATE include src)
        add_test(NAME test_round_trips COMMAND test_round_trips)
        set_tests_properties(test_round_trips PROPERTIES
            ENVIRONMENT "LUX_METAL_KERNEL_PATH=${CMAKE_BINARY_DIR}/metal_backend/shaders"
        )
    else()
        # CPU-only build: still run round-trips against the CPU backend.
        # test_round_trips declares lux_gpu_backend_init as a weak symbol
        # so the binary works whether or not a GPU plugin is statically
        # linked. macOS's ld doesn't honour the weak attribute on
        # ordinary executables — needs explicit dynamic_lookup so the
        # symbol stays unresolved at link time and is queried at
        # runtime (yielding NULL when no plugin is present).
        add_executable(test_round_trips test/test_round_trips.cpp)
        target_link_libraries(test_round_trips PRIVATE
            luxgpu_core_static
            ${LUX_ROUND_TRIP_EXTRA_LIBS}
        )
        if(APPLE)
            target_link_options(test_round_trips PRIVATE
                "LINKER:-undefined,dynamic_lookup")
        endif()
        target_include_directories(test_round_trips PRIVATE include src)
        add_test(NAME test_round_trips COMMAND test_round_trips)
    endif()

    # Threshold-signature batch round-trip — exercises the four threshold
    # partial-* vtbl slots end-to-end through the CPU backend. The test
    # builds real ringtail-shaped, FROST-shaped, and CGGMP21-shaped inputs
    # and asserts the algebraic identities of each scheme. Needs
    # secp256k1_verify from the crypto c-abi.
    add_executable(test_threshold_roundtrip test/test_threshold_roundtrip.cpp)
    target_link_libraries(test_threshold_roundtrip PRIVATE
        luxgpu_core_static
        ${LUX_ROUND_TRIP_EXTRA_LIBS}
    )
    # Same weak-symbol dance as test_round_trips (see comment above).
    if(APPLE)
        target_link_options(test_threshold_roundtrip PRIVATE
            "LINKER:-undefined,dynamic_lookup")
    endif()
    target_include_directories(test_threshold_roundtrip PRIVATE include src)
    add_test(NAME test_threshold_roundtrip COMMAND test_threshold_roundtrip)

    # Threshold-op plugin parity (dlopen path). Loads the GPU backend plugin
    # at runtime via LUX_GPU_BACKEND_PATH, calls lux_gpu_backend_init, and
    # asserts byte-equal threshold-op output vs the CPU oracle. SKIPs
    # cleanly when LUX_GPU_BACKEND_PATH is unset (so the CPU-only ctest run
    # is unaffected). On spark we point this at the cuda .so; on dbc at the
    # metal .dylib. Exits 0 on PASS/SKIP, 1 on byte-divergence FAIL.
    add_executable(test_threshold_plugin_dlopen
        test/test_threshold_plugin_dlopen.cpp)
    target_link_libraries(test_threshold_plugin_dlopen PRIVATE
        luxgpu_core_static
        ${CMAKE_DL_LIBS}
    )
    target_include_directories(test_threshold_plugin_dlopen PRIVATE include src)
    add_test(NAME test_threshold_plugin_dlopen
             COMMAND test_threshold_plugin_dlopen)

    # Set library path for tests to find plugins. Tests need:
    #   - LUX_GPU_BACKEND_PATH so gpu_core dlopens the Metal/CUDA/WGPU plugin
    #   - LUX_METAL_KERNEL_PATH so the plugin can resolve .metal shaders
    #   - LUX_WGSL_KERNEL_PATH so the plugin can resolve .wgsl shaders
    # (Shaders are NOT embedded into the plugin .dylib — they are loaded
    # from disk at runtime. Without the kernel paths, get_shader_pipeline
    # fails and crypto ops return NOT_SUPPORTED — tests asserting non-zero
    # output then fail.)
    set(_test_env "LUX_GPU_BACKEND_PATH=${CMAKE_CURRENT_BINARY_DIR}")
    if(HAS_METAL_BACKEND)
        list(APPEND _test_env "LUX_METAL_KERNEL_PATH=${CMAKE_BINARY_DIR}/metal_backend/shaders")
    endif()
    # WGSL kernel sources are staged into ${CMAKE_BINARY_DIR}/webgpu_backend/
    # shaders by lux-private/gpu-kernels/webgpu/CMakeLists. The path is
    # set unconditionally so a WebGPU plugin loaded via the dispatcher can
    # find them. With no WebGPU plugin built, the env var is harmless (the
    # shaders dir simply does not exist).
    list(APPEND _test_env "LUX_WGSL_KERNEL_PATH=${CMAKE_BINARY_DIR}/webgpu_backend/shaders")
    set_tests_properties(test_gpu_core test_kernel_loader test_zk_ops
                        test_coverage_complete test_edge_cases test_backends
                        test_coverage_gaps test_sha3_batch PROPERTIES
        ENVIRONMENT "${_test_env}"
    )
endif()

# =============================================================================
# Benchmarks (backend-agnostic harness)
# =============================================================================

if(LUX_GPU_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# =============================================================================
# pkg-config
# =============================================================================

include(GNUInstallDirs)

# Set private libs for static linking
if(WIN32)
    set(LUX_GPU_PC_PRIVATE_LIBS "")
else()
    set(LUX_GPU_PC_PRIVATE_LIBS "-ldl")
endif()

# Compose the Libs: line from the targets that were actually built.
# Consumers that use `pkg-config --libs lux-gpu` get every library the
# install ships, in link order (-lluxgpu_core first, optional add-ons
# after). The Go cgo bindings rely on this so they can drop hard-coded
# library lists in favour of a single `pkg-config: lux-gpu` directive.
set(LUX_GPU_PC_LIBS "-lluxgpu")
if(TARGET luxgpu_hqc)
    set(LUX_GPU_PC_LIBS "${LUX_GPU_PC_LIBS} -lluxgpu_hqc")
endif()
if(TARGET luxgpu_hqc_standalone_rng)
    set(LUX_GPU_PC_LIBS "${LUX_GPU_PC_LIBS} -lluxgpu_hqc_standalone_rng")
endif()
if(TARGET luxgpu_dilithium_host)
    set(LUX_GPU_PC_LIBS "${LUX_GPU_PC_LIBS} -lluxgpu_dilithium_host")
endif()
if(TARGET luxgpu_slhdsa_host)
    set(LUX_GPU_PC_LIBS "${LUX_GPU_PC_LIBS} -lluxgpu_slhdsa_host")
endif()
if(TARGET luxgpu_bls12_381_host)
    set(LUX_GPU_PC_LIBS "${LUX_GPU_PC_LIBS} -lluxgpu_bls12_381_host")
endif()

# Emit the .pc as `lux-gpu.pc` so callers can `pkg-config lux-gpu` —
# matching the package Name. The legacy `luxgpu.pc` filename is kept
# as a symlink on POSIX installs (handled below in the install block).
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/lux-gpu.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/lux-gpu.pc
    @ONLY
)

# =============================================================================
# Install
# =============================================================================

set(_lux_install_targets luxgpu_core luxgpu_core_static)
if(TARGET luxgpu_bls12_381_host)
    list(APPEND _lux_install_targets luxgpu_bls12_381_host)
endif()
if(TARGET luxgpu_hqc)
    list(APPEND _lux_install_targets luxgpu_hqc)
endif()
if(TARGET luxgpu_dilithium_host)
    list(APPEND _lux_install_targets luxgpu_dilithium_host)
endif()
if(TARGET luxgpu_slhdsa_host)
    list(APPEND _lux_install_targets luxgpu_slhdsa_host)
endif()

install(TARGETS ${_lux_install_targets}
    EXPORT luxgpu-targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# Headers (ABI + public API)
install(DIRECTORY include/lux
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# pkg-config — install the canonical `lux-gpu.pc` and a legacy
# `luxgpu.pc` symlink (for callers still using the older name).
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/lux-gpu.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
if(NOT WIN32)
    install(CODE "
        execute_process(COMMAND \${CMAKE_COMMAND} -E create_symlink
            lux-gpu.pc
            \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/pkgconfig/luxgpu.pc\"
        )
    ")
endif()

# CMake exports
install(EXPORT luxgpu-targets
    FILE luxgpu-targets.cmake
    NAMESPACE lux::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/luxgpu
)

# =============================================================================
# CMake Config Export
# =============================================================================

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/luxgpu-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/luxgpu-config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/luxgpu-config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/luxgpu
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/luxgpu-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/luxgpu-config-version.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/luxgpu
)

# =============================================================================
# Summary
# =============================================================================

# Check OpenMP status for summary
if(LUX_GPU_CPU_BACKEND AND LUX_GPU_CPU_USE_OPENMP)
    set(_openmp_status "${OpenMP_CXX_FOUND}")
else()
    set(_openmp_status "OFF")
endif()

message(STATUS "")
message(STATUS "=== Lux GPU Core Configuration ===")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  CPU Backend: ${LUX_GPU_CPU_BACKEND}")
message(STATUS "  OpenMP: ${_openmp_status}")
message(STATUS "  Metal Backend: ${HAS_METAL_BACKEND}")
message(STATUS "  CUDA Backend: ${HAS_CUDA_BACKEND}")
message(STATUS "  Dawn Backend: ${HAS_DAWN_BACKEND}")
message(STATUS "  Tests: ${LUX_GPU_BUILD_TESTS}")
message(STATUS "  Benchmarks: ${LUX_GPU_BUILD_BENCHMARKS}")
message(STATUS "  Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "")

