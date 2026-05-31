// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Sanity test for the v0.3 LuxBuffer API:
//   - lux_gpu_buffer_create / destroy
//   - lux_gpu_buffer_data returns a writable host pointer for LUX_MEM_SHARED
//     / LUX_MEM_HOST (the unified-memory zero-copy path multichain uses).
//   - lux_gpu_buffer_data returns NULL for LUX_MEM_DEVICE.
//   - Roundtrip via lux_gpu_buffer_write / lux_gpu_buffer_read.

#include "lux/gpu.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

static int fails = 0;

#define CHECK(cond, msg) do {                                                  \
    if (!(cond)) { ++fails; std::printf("FAIL: %s\n", msg); }                  \
    else         { std::printf("PASS: %s\n", msg); }                           \
} while (0)

int main() {
    LuxGPU* gpu = lux_gpu_create();
    CHECK(gpu != nullptr, "lux_gpu_create");

    constexpr size_t kBytes = 1024;

    // ---- LUX_MEM_SHARED on the active backend ----
    LuxBuffer* shared = lux_gpu_buffer_create(gpu, kBytes, LUX_MEM_SHARED);
    CHECK(shared != nullptr, "lux_gpu_buffer_create(SHARED)");
    CHECK(lux_gpu_buffer_size(shared) == kBytes, "shared.size == 1024");
    CHECK(lux_gpu_buffer_mem_type(shared) == LUX_MEM_SHARED, "shared.mem_type");

    void* p = lux_gpu_buffer_data(shared);
    CHECK(p != nullptr, "lux_gpu_buffer_data(SHARED) non-null on UMA/CPU backend");

    // Write through the host pointer; round-trip via buffer_read.
    if (p) {
        auto* bytes = static_cast<uint8_t*>(p);
        for (size_t i = 0; i < kBytes; ++i) bytes[i] = static_cast<uint8_t>(i & 0xFFu);

        std::vector<uint8_t> readback(kBytes, 0);
        LuxError err = lux_gpu_buffer_read(shared, readback.data(), kBytes);
        CHECK(err == LUX_OK, "lux_gpu_buffer_read(SHARED) OK");

        bool match = true;
        for (size_t i = 0; i < kBytes; ++i) {
            if (readback[i] != static_cast<uint8_t>(i & 0xFFu)) { match = false; break; }
        }
        CHECK(match, "SHARED read returns the bytes written via host pointer");
    }
    lux_gpu_buffer_destroy(shared);

    // ---- LUX_MEM_DEVICE — host pointer MUST be NULL ----
    LuxBuffer* dev = lux_gpu_buffer_create(gpu, kBytes, LUX_MEM_DEVICE);
    CHECK(dev != nullptr, "lux_gpu_buffer_create(DEVICE)");
    CHECK(lux_gpu_buffer_data(dev) == nullptr,
          "lux_gpu_buffer_data(DEVICE) returns NULL (no host access)");

    // write/read still work via the copy path (the documented escape hatch
    // for DEVICE buffers).
    std::vector<uint8_t> in(kBytes), out(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) in[i] = static_cast<uint8_t>((i ^ 0xA5u) & 0xFFu);
    LuxError werr = lux_gpu_buffer_write(dev, in.data(), kBytes);
    CHECK(werr == LUX_OK, "lux_gpu_buffer_write(DEVICE) OK");
    LuxError rerr = lux_gpu_buffer_read(dev, out.data(), kBytes);
    CHECK(rerr == LUX_OK, "lux_gpu_buffer_read(DEVICE) OK");
    CHECK(std::memcmp(in.data(), out.data(), kBytes) == 0,
          "DEVICE write/read round-trip preserves bytes");
    lux_gpu_buffer_destroy(dev);

    // ---- NULL safety ----
    CHECK(lux_gpu_buffer_data(nullptr) == nullptr, "lux_gpu_buffer_data(NULL) -> NULL");
    CHECK(lux_gpu_buffer_size(nullptr) == 0, "lux_gpu_buffer_size(NULL) -> 0");
    CHECK(lux_gpu_buffer_mem_type(nullptr) == LUX_MEM_DEVICE,
          "lux_gpu_buffer_mem_type(NULL) -> DEVICE sentinel");
    lux_gpu_buffer_destroy(nullptr);  // must not crash

    lux_gpu_destroy(gpu);
    std::printf("\n%s\n", fails == 0 ? "ALL PASS" : "FAILURES");
    return fails == 0 ? 0 : 1;
}
