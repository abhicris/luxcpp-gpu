// Malicious test plugin: dylib without the lux_gpu_backend_init symbol.
//
// Drives load_backend_from_path's "no init_fn found" branch
// (line 319 in src/plugin_loader.hpp at the time of writing).
//
// We define a dummy exported symbol so the dylib has at least one symbol
// and isn't optimized away as an empty .dylib.
//
// This plugin is only used by gpu/test/test_coverage_gaps.cpp.

extern "C" __attribute__((visibility("default")))
int lux_test_not_the_init_symbol(void) {
    return 0;
}
