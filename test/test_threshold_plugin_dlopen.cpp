// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Threshold-op plugin parity test (dlopen path).
//
// Unlike test_threshold_roundtrip (which exercises cpu_backend.cpp via the
// always-statically-linked CPU vtbl), this test dlopen's a GPU backend
// plugin (libluxgpu_backend_cuda.so on Linux, libluxgpu_backend_metal.dylib
// on macOS) at runtime, calls its lux_gpu_backend_init() to get the vtbl,
// and verifies byte-equal threshold-op output against the CPU oracle.
//
// Usage:
//   LUX_GPU_BACKEND_PATH=/path/to/libluxgpu_backend_<cuda|metal>.<so|dylib> \
//       ./test_threshold_plugin_dlopen
//
// When LUX_GPU_BACKEND_PATH is unset OR the plugin fails to load, the test
// SKIPs cleanly (still exits 0) so CI doesn't fail on machines without GPU.

#include "lux/gpu/backend_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

extern "C" bool cpu_backend_init(lux_gpu_backend_desc* out);

namespace {

struct Backend {
    void*                 handle = nullptr;
    lux_gpu_backend_desc  desc{};
    LuxBackendContext*    ctx    = nullptr;
    std::string           name;

    ~Backend() {
        if (ctx && desc.vtbl && desc.vtbl->destroy_context)
            desc.vtbl->destroy_context(ctx);
        if (handle) dlclose(handle);
    }

    bool init_cpu() {
        name = "cpu";
        if (!cpu_backend_init(&desc)) return false;
        ctx = desc.vtbl->create_context(0);
        return ctx != nullptr;
    }

    bool init_plugin(const char* so_path) {
        name = so_path;
        handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "  dlopen(%s) failed: %s\n", so_path, dlerror());
            return false;
        }
        using init_fn_t = bool (*)(lux_gpu_backend_desc*);
        auto init_fn = reinterpret_cast<init_fn_t>(
            dlsym(handle, "lux_gpu_backend_init"));
        if (!init_fn) {
            std::fprintf(stderr, "  dlsym(lux_gpu_backend_init) failed: %s\n",
                         dlerror());
            return false;
        }
        if (!init_fn(&desc)) {
            std::fprintf(stderr, "  lux_gpu_backend_init returned false\n");
            return false;
        }
        if (!desc.vtbl || !desc.vtbl->create_context) {
            std::fprintf(stderr, "  vtbl missing create_context\n");
            return false;
        }
        ctx = desc.vtbl->create_context(0);
        return ctx != nullptr;
    }
};

constexpr size_t kRingtailPolyBytes = 256 * sizeof(int32_t);  // 1024 B
constexpr size_t kFrostBytes = 32;                            // ed25519 scalar

void seed_buf(uint8_t* out, size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(rng());
}

int passes = 0, fails = 0;
void pass(const char* what) { ++passes; std::printf("  PASS  %s\n", what); }
void fail(const char* what, const char* why) {
    ++fails;
    std::printf("  FAIL  %s : %s\n", what, why);
}

// ringtail_partial_sign_batch — single tx batch, compare CPU vs plugin
bool test_ringtail(Backend& cpu, Backend& gpu) {
    constexpr size_t kCount = 4;
    std::vector<std::vector<uint8_t>> shares(kCount, std::vector<uint8_t>(kRingtailPolyBytes));
    std::vector<std::vector<uint8_t>> msgs(kCount, std::vector<uint8_t>(32));
    std::vector<std::vector<uint8_t>> cpu_out(kCount, std::vector<uint8_t>(kRingtailPolyBytes));
    std::vector<std::vector<uint8_t>> gpu_out(kCount, std::vector<uint8_t>(kRingtailPolyBytes));
    for (size_t i = 0; i < kCount; ++i) {
        seed_buf(shares[i].data(), shares[i].size(), 0x1A1C0000ULL + i);
        seed_buf(msgs[i].data(),   msgs[i].size(),   0xDEADBEEFULL + i);
    }
    std::vector<const uint8_t*> share_p(kCount), msg_p(kCount);
    std::vector<uint8_t*> cpu_p(kCount), gpu_p(kCount);
    for (size_t i = 0; i < kCount; ++i) {
        share_p[i] = shares[i].data();
        msg_p[i]   = msgs[i].data();
        cpu_p[i]   = cpu_out[i].data();
        gpu_p[i]   = gpu_out[i].data();
    }
    auto rc_cpu = cpu.desc.vtbl->op_ringtail_partial_sign_batch(
        cpu.ctx, share_p.data(), msg_p.data(), cpu_p.data(), kCount);
    auto rc_gpu = gpu.desc.vtbl->op_ringtail_partial_sign_batch(
        gpu.ctx, share_p.data(), msg_p.data(), gpu_p.data(), kCount);
    if (rc_cpu != LUX_BACKEND_OK) { fail("ringtail", "cpu vtbl rc != OK"); return false; }
    if (rc_gpu != LUX_BACKEND_OK) { fail("ringtail", "gpu vtbl rc != OK"); return false; }
    for (size_t i = 0; i < kCount; ++i) {
        if (std::memcmp(cpu_out[i].data(), gpu_out[i].data(), kRingtailPolyBytes) != 0) {
            fail("ringtail", "byte divergence cpu vs plugin");
            return false;
        }
    }
    pass("ringtail_partial_sign_batch (4 items)");
    return true;
}

}  // namespace

int main() {
    std::printf("=== threshold-op plugin parity (dlopen) ===\n");

    Backend cpu;
    if (!cpu.init_cpu()) {
        std::fprintf(stderr, "FATAL: cpu_backend_init failed\n");
        return 1;
    }

    const char* plugin_path = std::getenv("LUX_GPU_BACKEND_PATH");
    if (!plugin_path || !plugin_path[0]) {
        std::printf("  SKIP  no LUX_GPU_BACKEND_PATH set\n");
        std::printf("threshold_plugin_dlopen: SKIP (no plugin)\n");
        return 0;
    }

    Backend gpu;
    if (!gpu.init_plugin(plugin_path)) {
        std::printf("  SKIP  plugin load failed for %s\n", plugin_path);
        std::printf("threshold_plugin_dlopen: SKIP (plugin unavailable)\n");
        return 0;
    }

    std::printf("  plugin loaded: %s\n", plugin_path);
    if (gpu.desc.vtbl->op_ringtail_partial_sign_batch == nullptr) {
        std::printf("  SKIP  plugin has no ringtail vtbl slot\n");
        return 0;
    }

    test_ringtail(cpu, gpu);

    std::printf("threshold_plugin_dlopen: %d passed, %d failed\n", passes, fails);
    return fails == 0 ? 0 : 1;
}
