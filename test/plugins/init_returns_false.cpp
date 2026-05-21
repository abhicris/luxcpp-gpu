// Malicious test plugin: init returns false outright.
//
// Drives load_backend_from_path's "backend reports unavailable" branch
// (line 333 in src/plugin_loader.hpp at the time of writing). The handle
// stays alive (LoadedBackend keeps it), but backend->available stays false.
//
// This plugin is only used by gpu/test/test_coverage_gaps.cpp.

#include "lux/gpu/backend_plugin.h"

extern "C" __attribute__((visibility("default")))
bool lux_gpu_backend_init(lux_gpu_backend_desc* out) {
    if (!out) return false;
    // Pretend we have the right ABI but no GPU is available.
    out->abi_version     = LUX_GPU_BACKEND_ABI_VERSION;
    out->vtbl_size       = sizeof(lux_gpu_backend_vtbl);
    out->backend_name    = "init_returns_false";
    out->backend_version = "0.0.0";
    out->capabilities    = 0;
    out->vtbl            = nullptr;
    return false;  // <— the key contract violation
}
