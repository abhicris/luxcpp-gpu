// Malicious test plugin: lies about vtbl_size.
//
// Reports the correct abi_version but advertises a vtbl_size that's half of
// the real vtbl size. Without the cookie check (Fix 3), the loader would
// happily accept it and downstream consumers reading through the late slots
// would dispatch through whatever bytes lay past the truncated end of the
// caller's struct.
//
// This plugin is only used by gpu/test/test_plugin_loader.cpp.

#include "lux/gpu/backend_plugin.h"

// A real, fully-populated vtable would normally live here. For this probe
// we don't care about the contents — only the size cookie. A zero-init
// static is enough; the loader must refuse before it ever dispatches
// through any slot.
static const lux_gpu_backend_vtbl bad_vtbl = {};

extern "C" __attribute__((visibility("default")))
bool lux_gpu_backend_init(lux_gpu_backend_desc* out) {
    if (!out) return false;
    out->abi_version  = LUX_GPU_BACKEND_ABI_VERSION;
    // Truncated cookie — loader must reject.
    out->vtbl_size    = static_cast<uint32_t>(sizeof(lux_gpu_backend_vtbl) / 2);
    out->backend_name = "bad_vtbl_size";
    out->backend_version = "0.0.0";
    out->capabilities = 0;
    out->vtbl = &bad_vtbl;
    return true;
}
