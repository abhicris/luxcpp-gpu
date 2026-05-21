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
# Backend plugins are built separately:
#   - luxcpp/metal  → libluxgpu_backend_metal.dylib  (macOS arm64)
#   - luxcpp/cuda   → libluxgpu_backend_cuda.so      (Linux/Windows)
#   - luxcpp/webgpu → libluxgpu_backend_webgpu.so    (cross-platform)
#
# Usage:
#   cmake -B build
#   cmake --build build

cmake_minimum_required(VERSION 3.20)

project(lux-gpu-core
    VERSION 0.2.0
    DESCRIPTION "Lightweight GPU acceleration core with plugin architecture"
    LANGUAGES CXX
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

# Auto-detect crypto build dir (sibling layout: ../crypto/build). Caller can
# override with -DLUX_CRYPTO_BUILD_DIR=/path/to/crypto/build.
if(LUX_GPU_LINK_CRYPTO)
    if(NOT DEFINED LUX_CRYPTO_BUILD_DIR)
        set(LUX_CRYPTO_BUILD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../crypto/build)
    endif()
    set(_lux_crypto_algos ed25519 sr25519 mldsa mlkem slhdsa blake3)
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
# Backend plugins live in sibling repos and are built independently:
#   - luxcpp/metal  → libluxgpu_backend_metal.dylib  (macOS arm64)
#   - luxcpp/cuda   → libluxgpu_backend_cuda.so      (Linux/Windows)
#   - luxcpp/webgpu → libluxgpu_backend_webgpu.so    (cross-platform)
#
# Add the plugin directories as subprojects if present so they pick up the
# canonical headers from this tree.
# =============================================================================

if(APPLE AND LUX_GPU_METAL_BACKEND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../metal/CMakeLists.txt)
    set(LUX_GPU_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE PATH "Canonical GPU ABI include dir" FORCE)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../metal ${CMAKE_BINARY_DIR}/metal_backend)
    set(HAS_METAL_BACKEND TRUE)
    message(STATUS "Metal backend: ENABLED (built from ../metal)")
    message(STATUS "  Plugin: ${CMAKE_BINARY_DIR}/metal_backend/libluxgpu_backend_metal.dylib")
    message(STATUS "  To use: LUX_GPU_BACKEND_PATH=${CMAKE_BINARY_DIR}/metal_backend")
    message(STATUS "          LUX_METAL_KERNEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/../metal/src/shaders")
else()
    set(HAS_METAL_BACKEND FALSE)
endif()

set(HAS_CUDA_BACKEND FALSE)

# WebGPU/Dawn backend plugin. The sibling repo (../webgpu) carries the canonical
# WGSL kernel set + plugin sources; wiring it as a subproject (rather than
# expecting a pre-installed dylib) keeps consumers from juggling two trees.
# Gating: caller opts in via -DLUX_GPU_DAWN_BACKEND=ON. The webgpu CMakeLists
# carries its own Dawn/wgpu-native detect and fails loudly if neither is
# present, so leaving the option off by default avoids breaking minimal builds
# while keeping the wire in place for the WITH_WEBGPU=ON fhe path.
if(LUX_GPU_DAWN_BACKEND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../webgpu/CMakeLists.txt)
    set(LUX_GPU_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE PATH "Canonical GPU ABI include dir" FORCE)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../webgpu ${CMAKE_BINARY_DIR}/webgpu_backend)
    set(HAS_DAWN_BACKEND TRUE)
    message(STATUS "WebGPU/Dawn backend: ENABLED (built from ../webgpu)")
    message(STATUS "  Plugin: ${CMAKE_BINARY_DIR}/webgpu_backend/libluxgpu_backend_webgpu${CMAKE_SHARED_LIBRARY_SUFFIX}")
    message(STATUS "  To use: LUX_GPU_BACKEND_PATH=${CMAKE_BINARY_DIR}/webgpu_backend")
    message(STATUS "          LUX_WGSL_KERNEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/../webgpu/kernels/wgsl")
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

    # Comprehensive coverage test (covers all previously untested APIs)
    add_executable(test_coverage_complete test/test_coverage_complete.cpp)
    target_link_libraries(test_coverage_complete PRIVATE luxgpu_core)
    add_test(NAME test_coverage_complete COMMAND test_coverage_complete)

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
            ENVIRONMENT "LUX_METAL_KERNEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/../metal/src/shaders;LUX_WGSL_KERNEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/../webgpu/kernels/wgsl"
        )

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
            ENVIRONMENT "LUX_METAL_KERNEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/../metal/src/shaders"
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
            ENVIRONMENT "LUX_METAL_KERNEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/../metal/src/shaders"
        )
    else()
        # CPU-only build: still run round-trips against the CPU backend.
        add_executable(test_round_trips test/test_round_trips.cpp)
        target_link_libraries(test_round_trips PRIVATE
            luxgpu_core_static
            ${LUX_ROUND_TRIP_EXTRA_LIBS}
        )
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
    target_include_directories(test_threshold_roundtrip PRIVATE include src)
    add_test(NAME test_threshold_roundtrip COMMAND test_threshold_roundtrip)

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
        list(APPEND _test_env "LUX_METAL_KERNEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/../metal/src/shaders")
    endif()
    # WGSL kernel sources live at webgpu/kernels/wgsl. The path is set
    # unconditionally so a WebGPU plugin loaded via the dispatcher can find
    # them. With no WebGPU plugin built, the env var is harmless.
    list(APPEND _test_env "LUX_WGSL_KERNEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/../webgpu/kernels/wgsl")
    set_tests_properties(test_gpu_core test_kernel_loader test_zk_ops
                        test_coverage_complete test_edge_cases test_backends
                        test_coverage_gaps PROPERTIES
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

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/lux-gpu.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/luxgpu.pc
    @ONLY
)

# =============================================================================
# Install
# =============================================================================

set(_lux_install_targets luxgpu_core luxgpu_core_static)
if(TARGET luxgpu_bls12_381_host)
    list(APPEND _lux_install_targets luxgpu_bls12_381_host)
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

# pkg-config
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/luxgpu.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)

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

