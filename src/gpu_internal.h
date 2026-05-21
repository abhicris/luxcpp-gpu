// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Internal header for LuxGPU struct access
// Used by zk_ops.cpp and other internal files that need backend vtable access

#ifndef LUX_GPU_INTERNAL_H
#define LUX_GPU_INTERNAL_H

#include "lux/gpu.h"
#include "lux/gpu/backend_plugin.h"
#include <string>
#include <mutex>

// LuxGPU struct must match gpu_core.cpp definition exactly.
//
// Concurrency model (R-1):
//   * backend_mu guards every read/write of vtbl, ctx, backend_name AND of
//     outstanding_tensors. The atomic load was a TOCTOU red: a tensor
//     constructor could capture the OLD vtbl/ctx, then lux_gpu_set_backend
//     could swap them, then the constructor bumped the (now stale) refcount.
//     Subsequent tensor ops dispatched through stale pointers — UAF.
//   * lux_gpu_set_backend holds backend_mu across "no live tensors?" check AND
//     the vtbl/ctx swap, so the check+swap is atomic from any caller's POV.
//   * Each tensor constructor holds backend_mu across (vtbl, ctx) capture AND
//     the outstanding_tensors increment, so once the constructor publishes
//     the counter, the backend cannot change underneath it.
//   * outstanding_tensors is plain size_t now; the mutex is the synchronizer.
//   * `mutex` (separate) is reserved for `last_error` mutation and any non-
//     backend-related serialization. Two locks because the error path runs
//     while the backend is read-only; conflating them would force every
//     set_error to block on the backend lock.
struct LuxGPU {
    std::string backend_name;
    const lux_gpu_backend_vtbl* vtbl = nullptr;
    LuxBackendContext* ctx = nullptr;
    std::string last_error;
    std::mutex mutex;
    // Outstanding LuxTensor refcount. Each tensor constructor increments,
    // ~LuxTensor decrements. lux_gpu_set_backend refuses while > 0 to avoid
    // dangling vtbl/ctx pointers in alive tensors after a backend swap.
    size_t outstanding_tensors = 0;
    // Backend-swap serializer. See class-level comment above.
    std::mutex backend_mu;

    ~LuxGPU();

    void set_error(const char* msg);
};

// =============================================================================
// Translate a backend error code (vtbl-internal) to the public LuxError.
//
// A raw static_cast<LuxError>(LuxBackendError) silently mismaps because both
// enums use overlapping integer ranges:
//
//     LUX_BACKEND_ERROR_NOT_SUPPORTED = 3  (vtbl)
//     LUX_ERROR_BACKEND_NOT_AVAILABLE = 3  (public)
//     LUX_ERROR_NOT_SUPPORTED         = 6  (public)
//
// Without translation a backend that returns NOT_SUPPORTED surfaces to
// callers as "backend unavailable" — which masks unimplemented stubs.
//
// (R-7) Lives in this internal header so gpu_core.cpp, zk_ops.cpp, and any
// future file that bridges the vtbl ABI to the public C ABI share a single
// canonical translation table. Inline + static linkage avoids ODR issues.
inline LuxError translate_backend_error(LuxBackendError err) {
    switch (err) {
        case LUX_BACKEND_OK:                     return LUX_OK;
        case LUX_BACKEND_ERROR_INVALID_ARGUMENT: return LUX_ERROR_INVALID_ARGUMENT;
        case LUX_BACKEND_ERROR_OUT_OF_MEMORY:    return LUX_ERROR_OUT_OF_MEMORY;
        case LUX_BACKEND_ERROR_NOT_SUPPORTED:    return LUX_ERROR_NOT_SUPPORTED;
        case LUX_BACKEND_ERROR_DEVICE_LOST:      return LUX_ERROR_DEVICE_NOT_FOUND;
        case LUX_BACKEND_ERROR_INTERNAL:         return LUX_ERROR_KERNEL_FAILED;
    }
    // Unknown backend error: surface as kernel-failed rather than silently
    // returning OK or masquerading as a different semantic.
    return LUX_ERROR_KERNEL_FAILED;
}

#endif // LUX_GPU_INTERNAL_H
