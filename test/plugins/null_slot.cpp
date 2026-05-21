// Malicious test plugin: leaves a critical vtbl slot null.
//
// Reports the correct ABI + vtbl_size cookie but omits buffer_alloc. Without
// the critical-slot spot-check (Fix 5), consumer code would null-deref on
// first allocation. With the fix, the loader refuses on load.
//
// This plugin is only used by gpu/test/test_plugin_loader.cpp.

#include "lux/gpu/backend_plugin.h"

// Dummy do-nothing functions so a few non-critical slots are populated.
static LuxBackendContext* fake_create(int) { return nullptr; }
static void               fake_destroy(LuxBackendContext*) {}
// buffer_alloc deliberately NOT set — that's the slot the loader checks.
static void               fake_free(LuxBackendContext*, LuxBackendBuffer*) {}

static const lux_gpu_backend_vtbl null_slot_vtbl = {
    /*create_context  =*/ fake_create,
    /*destroy_context =*/ fake_destroy,
    /*get_device_count=*/ nullptr,
    /*get_device_info =*/ nullptr,
    /*sync            =*/ nullptr,
    /*buffer_alloc    =*/ nullptr,            // <-- critical slot missing
    /*buffer_alloc_with_data=*/ nullptr,
    /*buffer_free     =*/ fake_free,
    // Remaining slots stay zero-init / nullptr. The loader's spot check on
    // buffer_alloc rejects this plugin before any other slot is exercised.
};

extern "C" __attribute__((visibility("default")))
bool lux_gpu_backend_init(lux_gpu_backend_desc* out) {
    if (!out) return false;
    out->abi_version  = LUX_GPU_BACKEND_ABI_VERSION;
    out->vtbl_size    = sizeof(lux_gpu_backend_vtbl);
    out->backend_name = "null_slot";
    out->backend_version = "0.0.0";
    out->capabilities = 0;
    out->vtbl = &null_slot_vtbl;
    return true;
}
