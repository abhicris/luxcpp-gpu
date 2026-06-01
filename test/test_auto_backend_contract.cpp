// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// AUTO Backend Contract
//
// `lux_gpu_create()` requests `LUX_BACKEND_AUTO` and must pick a working
// backend off the host. Five contract assertions, each one a probe against
// a property the rest of the stack assumes:
//
//   C-1  CPU floor.       `lux_backend_available(LUX_BACKEND_CPU)` is
//                          ALWAYS true. The CPU fallback is the contract:
//                          if it ever returns false, every consumer that
//                          treats CPU as guaranteed (gpu_core.cpp's
//                          `cpu_fallback_*` helpers, the test_plugin_loader
//                          probes, the env-path-empty-substrings probe)
//                          is broken at the foundation.
//
//   C-2  Determinism.     Two back-to-back `lux_gpu_create()` calls return
//                          the same `lux_gpu_backend()` value. If selection
//                          races with availability detection, downstream
//                          consumers that capture (vtbl, ctx) at construction
//                          observe drift between sibling LuxGPU handles.
//
//   C-3  Name round-trip. `lux_backend_name(lux_gpu_backend(gpu))` returns
//                          a non-null, non-empty C string for any GPU handle
//                          AUTO actually constructed. Same for every concrete
//                          `LUX_BACKEND_*` enum value.
//
//   C-4  No AUTO leak.    The backend returned by `lux_gpu_backend(gpu)`
//                          after `lux_gpu_create()` is NEVER `LUX_BACKEND_AUTO`.
//                          AUTO is a request; resolution must replace it with
//                          a concrete backend, otherwise consumers branching
//                          on `gpu_backend == LUX_BACKEND_*` mis-classify.
//
//   C-5  Available-only.  Whatever backend AUTO selects MUST report
//                          `lux_backend_available() == true` afterwards.
//                          A selection of an unavailable backend is the
//                          original bug class behind the env-path probes
//                          in test_plugin_loader.
//
// This test does not stress the priority order between Metal/CUDA/WebGPU
// because that order depends on host hardware and on plugin-search-path
// state outside the test process. The priority assertion lives in the
// per-platform CI matrix (see HARDWARE_BRINGUP.md). What we assert here is
// the host-agnostic contract every consumer relies on.

#include "lux/gpu.h"

#include <cstdio>
#include <cstring>

// =============================================================================
// Test harness — same shape as test_backends.cpp / test_plugin_loader.cpp
// =============================================================================

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name)  printf("  %-58s ", name)
#define PASS()      do { printf("[PASS]\n"); tests_passed++; } while (0)
#define FAIL(msg)   do { printf("[FAIL] %s\n", msg); tests_failed++; } while (0)
#define CHECK(cond, msg) do { if (cond) PASS(); else FAIL(msg); } while (0)

// =============================================================================
// C-1: CPU floor. Always available, on every host the test runs on.
// =============================================================================

static void contract_cpu_floor() {
    TEST("C-1: lux_backend_available(CPU) is always true");
    CHECK(lux_backend_available(LUX_BACKEND_CPU),
          "CPU fallback must always be available");
}

// =============================================================================
// C-2: Determinism. Two AUTO calls land on the same backend.
// =============================================================================

static void contract_auto_deterministic() {
    LuxGPU* g1 = lux_gpu_create();
    LuxGPU* g2 = lux_gpu_create();

    TEST("C-2a: lux_gpu_create() #1 returns non-null");
    if (!g1) { FAIL("first AUTO create returned null"); if (g2) lux_gpu_destroy(g2); return; }
    PASS();

    TEST("C-2b: lux_gpu_create() #2 returns non-null");
    if (!g2) { FAIL("second AUTO create returned null"); lux_gpu_destroy(g1); return; }
    PASS();

    const LuxBackend b1 = lux_gpu_backend(g1);
    const LuxBackend b2 = lux_gpu_backend(g2);

    TEST("C-2c: back-to-back AUTO picks the same backend");
    CHECK(b1 == b2, "AUTO selection drifted between sibling handles");

    lux_gpu_destroy(g1);
    lux_gpu_destroy(g2);
}

// =============================================================================
// C-3: Name round-trip. Every concrete enum maps to a non-null name; the
// AUTO-selected backend's name agrees with the per-handle name accessor.
// =============================================================================

static void contract_name_round_trip() {
    const LuxBackend enums[] = {
        LUX_BACKEND_CPU,
        LUX_BACKEND_METAL,
        LUX_BACKEND_CUDA,
        LUX_BACKEND_DAWN,
    };
    for (LuxBackend b : enums) {
        char label[96];
        std::snprintf(label, sizeof(label),
                      "C-3a: lux_backend_name(%d) is non-null and non-empty",
                      static_cast<int>(b));
        TEST(label);
        const char* name = lux_backend_name(b);
        CHECK(name != nullptr && name[0] != '\0',
              "concrete backend name must be a real string");
    }

    LuxGPU* gpu = lux_gpu_create();
    if (!gpu) {
        TEST("C-3b: AUTO handle name agrees with enum name");
        FAIL("AUTO create returned null; cannot check");
        return;
    }
    const LuxBackend b = lux_gpu_backend(gpu);
    const char* via_enum = lux_backend_name(b);
    const char* via_handle = lux_gpu_backend_name(gpu);

    TEST("C-3b: lux_gpu_backend_name(gpu) is non-null and non-empty");
    CHECK(via_handle != nullptr && via_handle[0] != '\0',
          "handle name must be a real string");

    TEST("C-3c: handle name equals enum name for the selected backend");
    CHECK(via_enum != nullptr && via_handle != nullptr
          && std::strcmp(via_enum, via_handle) == 0,
          "lux_gpu_backend_name(gpu) must equal lux_backend_name(lux_gpu_backend(gpu))");

    lux_gpu_destroy(gpu);
}

// =============================================================================
// C-4: No AUTO leak. The handle-level backend is never AUTO after creation.
// =============================================================================

static void contract_no_auto_leak() {
    LuxGPU* gpu = lux_gpu_create();
    TEST("C-4a: AUTO create returned non-null");
    if (!gpu) { FAIL("AUTO create returned null"); return; }
    PASS();

    TEST("C-4b: lux_gpu_backend(gpu) is not LUX_BACKEND_AUTO");
    CHECK(lux_gpu_backend(gpu) != LUX_BACKEND_AUTO,
          "AUTO must resolve to a concrete backend before the handle returns");

    lux_gpu_destroy(gpu);
}

// =============================================================================
// C-5: Available-only. The selected backend reports as available.
// =============================================================================

static void contract_selected_is_available() {
    LuxGPU* gpu = lux_gpu_create();
    TEST("C-5a: AUTO create returned non-null");
    if (!gpu) { FAIL("AUTO create returned null"); return; }
    PASS();

    const LuxBackend b = lux_gpu_backend(gpu);
    TEST("C-5b: lux_backend_available(selected backend) is true");
    CHECK(lux_backend_available(b),
          "AUTO selected a backend that lux_backend_available() denies");

    lux_gpu_destroy(gpu);
}

// =============================================================================
// Main
// =============================================================================

int main() {
    std::printf("=== AUTO Backend Contract ===\n");

    std::printf("\n--- C-1: CPU floor ---\n");
    contract_cpu_floor();

    std::printf("\n--- C-2: AUTO deterministic ---\n");
    contract_auto_deterministic();

    std::printf("\n--- C-3: Name round-trip ---\n");
    contract_name_round_trip();

    std::printf("\n--- C-4: No AUTO leak ---\n");
    contract_no_auto_leak();

    std::printf("\n--- C-5: Selected backend is available ---\n");
    contract_selected_is_available();

    std::printf("\nTotal: %d passed, %d failed\n", tests_passed, tests_failed);
    return tests_failed == 0 ? 0 : 1;
}
