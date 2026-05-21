// Malicious test plugin: lies about ABI version.
//
// Reports an incompatible abi_version to force the loader through its
// ABI-mismatch error branch. Before Fix 1, that branch dlclose()'d the
// handle while the LoadedBackend destructor also ran dlclose — a double
// close which POSIX leaves undefined.
//
// This plugin is only used by gpu/test/test_plugin_loader.cpp.

#include "lux/gpu/backend_plugin.h"

extern "C" __attribute__((visibility("default")))
bool lux_gpu_backend_init(lux_gpu_backend_desc* out) {
    if (!out) return false;
    // Deliberately wrong ABI version.
    out->abi_version  = LUX_GPU_BACKEND_ABI_VERSION + 99u;
    out->vtbl_size    = sizeof(lux_gpu_backend_vtbl);
    out->backend_name = "bad_abi";
    out->backend_version = "0.0.0";
    out->capabilities = 0;
    out->vtbl = nullptr;
    return true;
}
