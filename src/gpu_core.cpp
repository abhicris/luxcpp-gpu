// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Core GPU Library - Plugin-based backend management

#include "gpu_internal.h"
#include "plugin_loader.hpp"
#include "cpu_fhe_helpers.hpp"
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

// =============================================================================
// Built-in CPU backend declaration
// =============================================================================

extern "C" bool cpu_backend_init(lux_gpu_backend_desc* out);

// =============================================================================
// LuxGPU Implementation (declared in gpu_internal.h)
// =============================================================================

LuxGPU::~LuxGPU() {
    if (ctx && vtbl && vtbl->destroy_context) {
        vtbl->destroy_context(ctx);
    }
}

void LuxGPU::set_error(const char* msg) {
    std::lock_guard<std::mutex> lock(mutex);
    last_error = msg ? msg : "";
}

// =============================================================================
// CPU fallback contract
// =============================================================================
//
// Every tensor / softmax / norm / reduce dispatcher below tries the loaded
// backend's vtbl slot first. When that slot returns LUX_BACKEND_ERROR_NOT_
// SUPPORTED (a plugin is allowed to legitimately not implement an op, e.g.
// CUDA's reduce_max in the current build), the dispatcher MUST route to the
// canonical CPU implementation via g_cpu_backend.vtbl rather than silently
// returning a zero-filled output. Prior to this contract, axis reductions
// (lux_tensor_sum at line 1090-1112) already host-round-tripped on missing
// slot; scalar reduce_sum/max/min/mean and binary/unary/softmax dispatchers
// did not — they returned 0.0f or zero-filled tensors, byte-diverging from
// CPU.
//
// The fallback helper layout is:
//   1. read each input buffer out of the current vtbl into a host vector
//   2. allocate matching CPU-vtbl buffers, copy host data in
//   3. invoke g_cpu_backend.vtbl->op_X with CPU buffers
//   4. copy the CPU output buffer back to host, then back to the current vtbl
//   5. free the CPU buffers
//
// Real op errors (anything other than NOT_SUPPORTED) propagate unchanged —
// we only synthesize a CPU result for "the plugin doesn't implement this".
//
// Forward declarations follow the LuxTensor struct.

// =============================================================================
// Tensor wrapper (bridges plugin buffers to public API)
// =============================================================================

struct LuxTensor {
    std::vector<int64_t> shape;
    LuxDtype dtype;
    std::vector<uint8_t> host_data;
    LuxBackendBuffer* device_buffer = nullptr;
    const lux_gpu_backend_vtbl* vtbl = nullptr;
    LuxBackendContext* ctx = nullptr;
    // Back-pointer to parent gpu so we can dec the outstanding-tensor refcount
    // on destruction. May be null for transient tensors (constructed only to
    // wrap an op error path); ~LuxTensor handles that.
    LuxGPU* gpu = nullptr;

    // Returns total number of elements, or -1 on overflow
    int64_t size() const {
        int64_t s = 1;
        for (auto d : shape) {
            // Check for overflow before multiplication
            if (d <= 0) return 0;
            if (s > std::numeric_limits<int64_t>::max() / d) {
                return -1;  // Overflow
            }
            s *= d;
        }
        return s;
    }

    // Safe size check - returns false on overflow or invalid size
    bool size_valid() const {
        return size() > 0;
    }

    size_t element_size() const {
        switch (dtype) {
            case LUX_FLOAT32: case LUX_INT32: case LUX_UINT32: return 4;
            case LUX_FLOAT16: case LUX_BFLOAT16: return 2;
            case LUX_INT64: case LUX_UINT64: return 8;
            case LUX_BOOL: return 1;
            default: return 0;
        }
    }

    ~LuxTensor() {
        if (device_buffer && vtbl && vtbl->buffer_free && ctx) {
            vtbl->buffer_free(ctx, device_buffer);
        }
        if (gpu) {
            // Dec under the same lock the constructor incremented under so
            // set_backend's "outstanding == 0" check sees a consistent value
            // without atomic memory ordering games.
            std::lock_guard<std::mutex> lk(gpu->backend_mu);
            if (gpu->outstanding_tensors > 0) {
                --gpu->outstanding_tensors;
            }
        }
    }
};

// =============================================================================
// Global initialization
// =============================================================================

static std::once_flag g_init_flag;
static lux_gpu_backend_desc g_cpu_backend = {};

static void global_init() {
    // Initialize built-in CPU backend
    cpu_backend_init(&g_cpu_backend);

    // Scan for plugins in all search paths
    auto& loader = lux::gpu::PluginLoader::instance();

    // Try to load each backend (will search all paths)
    loader.load_backend("metal");
    loader.load_backend("cuda");
    loader.load_backend("webgpu");
}

// =============================================================================
// CPU-fallback helpers (used by every tensor dispatcher below)
// =============================================================================
//
// These helpers assume global_init() has already run — they are only invoked
// from public-API dispatchers, all of which are reachable only after a
// LuxGPU* exists, and lux_gpu_create_with_device runs std::call_once.
//
// Each helper reads `n*sizeof(float)` bytes from current-vtbl input buffer(s),
// runs the CPU op via g_cpu_backend.vtbl, and writes the result back to the
// current-vtbl output buffer. Allocation failures or copy failures bubble out
// as LUX_BACKEND_ERROR_OUT_OF_MEMORY / LUX_BACKEND_ERROR_INTERNAL respectively.
//
// Reduce-mean accepts n==0 by reading lux_tensor_reduce_mean semantics: the
// CPU implementation rejects n==0 with INVALID_ARGUMENT, and we propagate
// that. Scalar reduces fall back transparently for n>=1.

// Pull one device buffer from the current vtbl into a host vector. Caller
// must size `host` to `bytes` before invocation.
static LuxBackendError pull_buffer_to_host(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* buf, void* host, size_t bytes) {
    if (!vtbl || !vtbl->buffer_copy_to_host) return LUX_BACKEND_ERROR_INTERNAL;
    return vtbl->buffer_copy_to_host(ctx, buf, host, bytes);
}

// Push host bytes into a current-vtbl device buffer.
static LuxBackendError push_buffer_from_host(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* buf, const void* host, size_t bytes) {
    if (!vtbl || !vtbl->buffer_copy_from_host) return LUX_BACKEND_ERROR_INTERNAL;
    return vtbl->buffer_copy_from_host(ctx, buf, host, bytes);
}

// Wraps the cpu vtbl alloc/copy_in pair. Returns a CPU-vtbl buffer pre-filled
// with `host_data`, or nullptr on alloc failure.
static LuxBackendBuffer* cpu_buffer_take_in(const void* host_data, size_t bytes) {
    if (!g_cpu_backend.vtbl || !g_cpu_backend.vtbl->buffer_alloc_with_data) return nullptr;
    return g_cpu_backend.vtbl->buffer_alloc_with_data(nullptr, host_data, bytes);
}

static LuxBackendBuffer* cpu_buffer_take_out(size_t bytes) {
    if (!g_cpu_backend.vtbl || !g_cpu_backend.vtbl->buffer_alloc) return nullptr;
    return g_cpu_backend.vtbl->buffer_alloc(nullptr, bytes);
}

static void cpu_buffer_drop(LuxBackendBuffer* buf) {
    if (buf && g_cpu_backend.vtbl && g_cpu_backend.vtbl->buffer_free) {
        g_cpu_backend.vtbl->buffer_free(nullptr, buf);
    }
}

using CpuBinaryOp = LuxBackendError (*)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, LuxBackendBuffer*, size_t);
using CpuUnaryOp  = LuxBackendError (*)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, size_t);
using CpuMatmulOp = LuxBackendError (*)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, LuxBackendBuffer*, int, int, int);
using CpuReduce1Op= LuxBackendError (*)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, size_t);
using CpuSoftmaxOp= LuxBackendError (*)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, size_t, size_t);
using CpuLayerNormOp = LuxBackendError (*)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, LuxBackendBuffer*, LuxBackendBuffer*, size_t, size_t, float);
using CpuRmsNormOp   = LuxBackendError (*)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, LuxBackendBuffer*, size_t, size_t, float);
using CpuTransposeOp = LuxBackendError (*)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, int, int);

// f32 binary op fallback. Reads n floats from a_dev and b_dev, runs cpu_op on
// CPU-vtbl buffers, writes n floats to out_dev.
static LuxBackendError cpu_fallback_binary_f32(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* a_dev, LuxBackendBuffer* b_dev, LuxBackendBuffer* out_dev,
    size_t n, CpuBinaryOp cpu_op) {
    if (!cpu_op) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    const size_t bytes = n * sizeof(float);
    std::vector<float> ah(n), bh(n), oh(n);
    auto e1 = pull_buffer_to_host(vtbl, ctx, a_dev, ah.data(), bytes);
    if (e1 != LUX_BACKEND_OK) return e1;
    auto e2 = pull_buffer_to_host(vtbl, ctx, b_dev, bh.data(), bytes);
    if (e2 != LUX_BACKEND_OK) return e2;
    auto a_cpu = cpu_buffer_take_in(ah.data(), bytes);
    auto b_cpu = cpu_buffer_take_in(bh.data(), bytes);
    auto o_cpu = cpu_buffer_take_out(bytes);
    LuxBackendError rc = LUX_BACKEND_ERROR_OUT_OF_MEMORY;
    if (a_cpu && b_cpu && o_cpu) {
        rc = cpu_op(nullptr, a_cpu, b_cpu, o_cpu, n);
        if (rc == LUX_BACKEND_OK) {
            rc = g_cpu_backend.vtbl->buffer_copy_to_host(nullptr, o_cpu, oh.data(), bytes);
            if (rc == LUX_BACKEND_OK) {
                rc = push_buffer_from_host(vtbl, ctx, out_dev, oh.data(), bytes);
            }
        }
    }
    cpu_buffer_drop(a_cpu);
    cpu_buffer_drop(b_cpu);
    cpu_buffer_drop(o_cpu);
    return rc;
}

static LuxBackendError cpu_fallback_unary_f32(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* in_dev, LuxBackendBuffer* out_dev,
    size_t n, CpuUnaryOp cpu_op) {
    if (!cpu_op) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    const size_t bytes = n * sizeof(float);
    std::vector<float> ih(n), oh(n);
    auto e1 = pull_buffer_to_host(vtbl, ctx, in_dev, ih.data(), bytes);
    if (e1 != LUX_BACKEND_OK) return e1;
    auto i_cpu = cpu_buffer_take_in(ih.data(), bytes);
    auto o_cpu = cpu_buffer_take_out(bytes);
    LuxBackendError rc = LUX_BACKEND_ERROR_OUT_OF_MEMORY;
    if (i_cpu && o_cpu) {
        rc = cpu_op(nullptr, i_cpu, o_cpu, n);
        if (rc == LUX_BACKEND_OK) {
            rc = g_cpu_backend.vtbl->buffer_copy_to_host(nullptr, o_cpu, oh.data(), bytes);
            if (rc == LUX_BACKEND_OK) {
                rc = push_buffer_from_host(vtbl, ctx, out_dev, oh.data(), bytes);
            }
        }
    }
    cpu_buffer_drop(i_cpu);
    cpu_buffer_drop(o_cpu);
    return rc;
}

static LuxBackendError cpu_fallback_matmul_f32(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* a_dev, LuxBackendBuffer* b_dev, LuxBackendBuffer* out_dev,
    int M, int K, int N, CpuMatmulOp cpu_op) {
    if (!cpu_op) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    const size_t ab = (size_t)M * (size_t)K * sizeof(float);
    const size_t bb = (size_t)K * (size_t)N * sizeof(float);
    const size_t ob = (size_t)M * (size_t)N * sizeof(float);
    std::vector<float> ah((size_t)M * (size_t)K);
    std::vector<float> bh((size_t)K * (size_t)N);
    std::vector<float> oh((size_t)M * (size_t)N);
    auto e1 = pull_buffer_to_host(vtbl, ctx, a_dev, ah.data(), ab);
    if (e1 != LUX_BACKEND_OK) return e1;
    auto e2 = pull_buffer_to_host(vtbl, ctx, b_dev, bh.data(), bb);
    if (e2 != LUX_BACKEND_OK) return e2;
    auto a_cpu = cpu_buffer_take_in(ah.data(), ab);
    auto b_cpu = cpu_buffer_take_in(bh.data(), bb);
    auto o_cpu = cpu_buffer_take_out(ob);
    LuxBackendError rc = LUX_BACKEND_ERROR_OUT_OF_MEMORY;
    if (a_cpu && b_cpu && o_cpu) {
        rc = cpu_op(nullptr, a_cpu, b_cpu, o_cpu, M, K, N);
        if (rc == LUX_BACKEND_OK) {
            rc = g_cpu_backend.vtbl->buffer_copy_to_host(nullptr, o_cpu, oh.data(), ob);
            if (rc == LUX_BACKEND_OK) {
                rc = push_buffer_from_host(vtbl, ctx, out_dev, oh.data(), ob);
            }
        }
    }
    cpu_buffer_drop(a_cpu);
    cpu_buffer_drop(b_cpu);
    cpu_buffer_drop(o_cpu);
    return rc;
}

// Scalar reduce (n→1). Output buffer holds exactly one float.
static LuxBackendError cpu_fallback_reduce1_f32(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* in_dev, LuxBackendBuffer* out_dev,
    size_t n, CpuReduce1Op cpu_op) {
    if (!cpu_op) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    const size_t in_bytes = n * sizeof(float);
    std::vector<float> ih(n);
    float oh = 0.0f;
    auto e1 = pull_buffer_to_host(vtbl, ctx, in_dev, ih.data(), in_bytes);
    if (e1 != LUX_BACKEND_OK) return e1;
    auto i_cpu = cpu_buffer_take_in(ih.data(), in_bytes);
    auto o_cpu = cpu_buffer_take_out(sizeof(float));
    LuxBackendError rc = LUX_BACKEND_ERROR_OUT_OF_MEMORY;
    if (i_cpu && o_cpu) {
        rc = cpu_op(nullptr, i_cpu, o_cpu, n);
        if (rc == LUX_BACKEND_OK) {
            rc = g_cpu_backend.vtbl->buffer_copy_to_host(nullptr, o_cpu, &oh, sizeof(float));
            if (rc == LUX_BACKEND_OK) {
                rc = push_buffer_from_host(vtbl, ctx, out_dev, &oh, sizeof(float));
            }
        }
    }
    cpu_buffer_drop(i_cpu);
    cpu_buffer_drop(o_cpu);
    return rc;
}

// Axis reduce dispatchers (lux_tensor_sum/max/min/mean at line ~1442+)
// already host-round-trip via cpu_reduce_*_axes host helpers when the
// plugin slot is null or non-OK; no fallback helper needed here.

// Softmax-like (rows*cols → rows*cols).
static LuxBackendError cpu_fallback_softmax_like_f32(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* in_dev, LuxBackendBuffer* out_dev,
    size_t rows, size_t cols, CpuSoftmaxOp cpu_op) {
    if (!cpu_op) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    const size_t bytes = rows * cols * sizeof(float);
    std::vector<float> ih(rows * cols), oh(rows * cols);
    auto e1 = pull_buffer_to_host(vtbl, ctx, in_dev, ih.data(), bytes);
    if (e1 != LUX_BACKEND_OK) return e1;
    auto i_cpu = cpu_buffer_take_in(ih.data(), bytes);
    auto o_cpu = cpu_buffer_take_out(bytes);
    LuxBackendError rc = LUX_BACKEND_ERROR_OUT_OF_MEMORY;
    if (i_cpu && o_cpu) {
        rc = cpu_op(nullptr, i_cpu, o_cpu, rows, cols);
        if (rc == LUX_BACKEND_OK) {
            rc = g_cpu_backend.vtbl->buffer_copy_to_host(nullptr, o_cpu, oh.data(), bytes);
            if (rc == LUX_BACKEND_OK) {
                rc = push_buffer_from_host(vtbl, ctx, out_dev, oh.data(), bytes);
            }
        }
    }
    cpu_buffer_drop(i_cpu);
    cpu_buffer_drop(o_cpu);
    return rc;
}

// Layer norm — same I/O shape as softmax_like plus optional gamma/beta dim
// vectors. Caller passes gamma_dev/beta_dev or nullptr for either.
static LuxBackendError cpu_fallback_layer_norm_f32(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* in_dev, LuxBackendBuffer* out_dev,
    LuxBackendBuffer* gamma_dev, LuxBackendBuffer* beta_dev,
    size_t batch, size_t dim, float eps, CpuLayerNormOp cpu_op) {
    if (!cpu_op) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    const size_t bytes    = batch * dim * sizeof(float);
    const size_t weight_b = dim * sizeof(float);
    std::vector<float> ih(batch * dim), oh(batch * dim);
    std::vector<float> gh(dim, 0.0f), bh(dim, 0.0f);
    auto e1 = pull_buffer_to_host(vtbl, ctx, in_dev, ih.data(), bytes);
    if (e1 != LUX_BACKEND_OK) return e1;
    if (gamma_dev) {
        auto e = pull_buffer_to_host(vtbl, ctx, gamma_dev, gh.data(), weight_b);
        if (e != LUX_BACKEND_OK) return e;
    }
    if (beta_dev) {
        auto e = pull_buffer_to_host(vtbl, ctx, beta_dev, bh.data(), weight_b);
        if (e != LUX_BACKEND_OK) return e;
    }
    auto i_cpu = cpu_buffer_take_in(ih.data(), bytes);
    auto o_cpu = cpu_buffer_take_out(bytes);
    auto g_cpu = gamma_dev ? cpu_buffer_take_in(gh.data(), weight_b) : nullptr;
    auto b_cpu = beta_dev  ? cpu_buffer_take_in(bh.data(), weight_b) : nullptr;
    LuxBackendError rc = LUX_BACKEND_ERROR_OUT_OF_MEMORY;
    if (i_cpu && o_cpu && (!gamma_dev || g_cpu) && (!beta_dev || b_cpu)) {
        rc = cpu_op(nullptr, i_cpu, o_cpu, g_cpu, b_cpu, batch, dim, eps);
        if (rc == LUX_BACKEND_OK) {
            rc = g_cpu_backend.vtbl->buffer_copy_to_host(nullptr, o_cpu, oh.data(), bytes);
            if (rc == LUX_BACKEND_OK) {
                rc = push_buffer_from_host(vtbl, ctx, out_dev, oh.data(), bytes);
            }
        }
    }
    cpu_buffer_drop(i_cpu);
    cpu_buffer_drop(o_cpu);
    cpu_buffer_drop(g_cpu);
    cpu_buffer_drop(b_cpu);
    return rc;
}

static LuxBackendError cpu_fallback_rms_norm_f32(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* in_dev, LuxBackendBuffer* out_dev,
    LuxBackendBuffer* weight_dev,
    size_t batch, size_t dim, float eps, CpuRmsNormOp cpu_op) {
    if (!cpu_op) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    const size_t bytes    = batch * dim * sizeof(float);
    const size_t weight_b = dim * sizeof(float);
    std::vector<float> ih(batch * dim), oh(batch * dim);
    std::vector<float> wh(dim, 0.0f);
    auto e1 = pull_buffer_to_host(vtbl, ctx, in_dev, ih.data(), bytes);
    if (e1 != LUX_BACKEND_OK) return e1;
    if (weight_dev) {
        auto e = pull_buffer_to_host(vtbl, ctx, weight_dev, wh.data(), weight_b);
        if (e != LUX_BACKEND_OK) return e;
    }
    auto i_cpu = cpu_buffer_take_in(ih.data(), bytes);
    auto o_cpu = cpu_buffer_take_out(bytes);
    auto w_cpu = weight_dev ? cpu_buffer_take_in(wh.data(), weight_b) : nullptr;
    LuxBackendError rc = LUX_BACKEND_ERROR_OUT_OF_MEMORY;
    if (i_cpu && o_cpu && (!weight_dev || w_cpu)) {
        rc = cpu_op(nullptr, i_cpu, o_cpu, w_cpu, batch, dim, eps);
        if (rc == LUX_BACKEND_OK) {
            rc = g_cpu_backend.vtbl->buffer_copy_to_host(nullptr, o_cpu, oh.data(), bytes);
            if (rc == LUX_BACKEND_OK) {
                rc = push_buffer_from_host(vtbl, ctx, out_dev, oh.data(), bytes);
            }
        }
    }
    cpu_buffer_drop(i_cpu);
    cpu_buffer_drop(o_cpu);
    cpu_buffer_drop(w_cpu);
    return rc;
}

static LuxBackendError cpu_fallback_transpose_f32(
    const lux_gpu_backend_vtbl* vtbl, LuxBackendContext* ctx,
    LuxBackendBuffer* in_dev, LuxBackendBuffer* out_dev,
    int rows, int cols, CpuTransposeOp cpu_op) {
    if (!cpu_op) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    const size_t bytes = (size_t)rows * (size_t)cols * sizeof(float);
    std::vector<float> ih((size_t)rows * (size_t)cols), oh((size_t)rows * (size_t)cols);
    auto e1 = pull_buffer_to_host(vtbl, ctx, in_dev, ih.data(), bytes);
    if (e1 != LUX_BACKEND_OK) return e1;
    auto i_cpu = cpu_buffer_take_in(ih.data(), bytes);
    auto o_cpu = cpu_buffer_take_out(bytes);
    LuxBackendError rc = LUX_BACKEND_ERROR_OUT_OF_MEMORY;
    if (i_cpu && o_cpu) {
        rc = cpu_op(nullptr, i_cpu, o_cpu, rows, cols);
        if (rc == LUX_BACKEND_OK) {
            rc = g_cpu_backend.vtbl->buffer_copy_to_host(nullptr, o_cpu, oh.data(), bytes);
            if (rc == LUX_BACKEND_OK) {
                rc = push_buffer_from_host(vtbl, ctx, out_dev, oh.data(), bytes);
            }
        }
    }
    cpu_buffer_drop(i_cpu);
    cpu_buffer_drop(o_cpu);
    return rc;
}

// =============================================================================
// C API Implementation
// =============================================================================

extern "C" {

LuxGPU* lux_gpu_create(void) {
    return lux_gpu_create_with_backend(LUX_BACKEND_AUTO);
}

LuxGPU* lux_gpu_create_with_backend(LuxBackend backend) {
    return lux_gpu_create_with_device(backend, 0);
}

LuxGPU* lux_gpu_create_with_device(LuxBackend backend, int device_index) {
    std::call_once(g_init_flag, global_init);

    auto gpu = new LuxGPU();
    auto& loader = lux::gpu::PluginLoader::instance();

    const lux_gpu_backend_vtbl* vtbl = nullptr;
    std::string name;

    if (backend == LUX_BACKEND_AUTO) {
        // Try to find the best available backend
        if (auto* best = loader.get_best_backend()) {
            vtbl = best->desc.vtbl;
            name = best->name;
        }
        // Fall back to CPU
        if (!vtbl) {
            vtbl = g_cpu_backend.vtbl;
            name = "cpu";
        }
    } else {
        // Specific backend requested
        switch (backend) {
            case LUX_BACKEND_CPU:
                vtbl = g_cpu_backend.vtbl;
                name = "cpu";
                break;

            case LUX_BACKEND_METAL:
                if (!loader.is_available("metal")) {
                    loader.load_backend("metal");
                }
                if (auto* b = loader.get_backend("metal")) {
                    vtbl = b->desc.vtbl;
                    name = "metal";
                }
                break;

            case LUX_BACKEND_CUDA:
                if (!loader.is_available("cuda")) {
                    loader.load_backend("cuda");
                }
                if (auto* b = loader.get_backend("cuda")) {
                    vtbl = b->desc.vtbl;
                    name = "cuda";
                }
                break;

            case LUX_BACKEND_DAWN:
                if (!loader.is_available("webgpu")) {
                    loader.load_backend("webgpu");
                }
                if (auto* b = loader.get_backend("webgpu")) {
                    vtbl = b->desc.vtbl;
                    name = "webgpu";
                }
                break;

            default:
                break;
        }
    }

    if (!vtbl) {
        // Fall back to CPU
        vtbl = g_cpu_backend.vtbl;
        name = "cpu";
    }

    gpu->vtbl = vtbl;
    gpu->backend_name = name;

    // Create context
    if (vtbl && vtbl->create_context) {
        gpu->ctx = vtbl->create_context(device_index);
        if (!gpu->ctx) {
            gpu->set_error("Failed to create backend context");
            // Fall back to CPU
            gpu->vtbl = g_cpu_backend.vtbl;
            gpu->backend_name = "cpu";
            gpu->ctx = g_cpu_backend.vtbl->create_context(0);
        }
    }

    return gpu;
}

void lux_gpu_destroy(LuxGPU* gpu) {
    delete gpu;
}

// translate_backend_error is declared in gpu_internal.h (R-7) so zk_ops.cpp
// and any future file that bridges the vtbl ABI to the public C ABI share
// the single canonical translation table.

LuxBackend lux_gpu_backend(LuxGPU* gpu) {
    if (!gpu) return LUX_BACKEND_CPU;
    if (gpu->backend_name == "cpu") return LUX_BACKEND_CPU;
    if (gpu->backend_name == "metal") return LUX_BACKEND_METAL;
    if (gpu->backend_name == "cuda") return LUX_BACKEND_CUDA;
    if (gpu->backend_name == "webgpu") return LUX_BACKEND_DAWN;
    return LUX_BACKEND_CPU;
}

const char* lux_gpu_backend_name(LuxGPU* gpu) {
    return gpu ? gpu->backend_name.c_str() : "cpu";
}

LuxError lux_gpu_set_backend(LuxGPU* gpu, LuxBackend backend) {
    if (!gpu) return LUX_ERROR_INVALID_ARGUMENT;

    // Create new context BEFORE taking backend_mu. Backend creation may dlopen
    // a plugin and call into driver init which can be slow. Doing it under
    // the lock would serialize every tensor constructor against a backend
    // that might fail to load anyway. The created LuxGPU is owned locally
    // here; the lock guards only the (vtbl, ctx, backend_name, counter) tuple.
    auto* new_gpu = lux_gpu_create_with_backend(backend);
    if (!new_gpu || (new_gpu->backend_name == "cpu" && backend != LUX_BACKEND_CPU && backend != LUX_BACKEND_AUTO)) {
        delete new_gpu;
        return LUX_ERROR_BACKEND_NOT_AVAILABLE;
    }

    // Atomic check + swap under backend_mu. Tensor constructors block on this
    // same lock so once we observe outstanding_tensors == 0 no new tensor can
    // arrive in flight against the old backend.
    bool swapped = false;
    {
        std::lock_guard<std::mutex> lk(gpu->backend_mu);
        if (gpu->outstanding_tensors == 0) {
            // Swap internals under the lock. Tensor constructors blocked on
            // backend_mu will observe the NEW vtbl/ctx once we release.
            std::swap(gpu->vtbl, new_gpu->vtbl);
            std::swap(gpu->ctx, new_gpu->ctx);
            std::swap(gpu->backend_name, new_gpu->backend_name);
            swapped = true;
        } else {
            // Refuse: record the error. backend_mu and gpu->mutex are
            // independent locks; no path acquires them in opposite order so
            // taking gpu->mutex under backend_mu is deadlock-free.
            std::lock_guard<std::mutex> err_lk(gpu->mutex);
            gpu->last_error = "cannot switch backend while tensors are alive";
        }
    }

    // new_gpu owns the unused backend either way (the just-installed-old on
    // swap, or the rejected-new on refusal). Free it AFTER releasing
    // backend_mu so we don't hold the hot lock across ~LuxGPU's
    // destroy_context.
    delete new_gpu;
    return swapped ? LUX_OK : LUX_ERROR_INVALID_ARGUMENT;
}

LuxError lux_gpu_device_info(LuxGPU* gpu, LuxDeviceInfo* info) {
    if (!gpu || !gpu->vtbl || !info) return LUX_ERROR_INVALID_ARGUMENT;

    LuxBackendDeviceInfo binfo = {};
    LuxBackendError err = gpu->vtbl->get_device_info(gpu->ctx, &binfo);
    if (err != LUX_BACKEND_OK) return translate_backend_error(err);

    info->backend = lux_gpu_backend(gpu);
    info->index = 0;
    info->name = binfo.name;
    info->vendor = binfo.vendor;
    info->memory_total = binfo.memory_total;
    info->memory_available = binfo.memory_available;
    info->compute_units = binfo.compute_units;
    info->max_workgroup_size = binfo.max_workgroup_size;
    info->is_discrete = binfo.is_discrete;
    info->is_unified_memory = binfo.is_unified_memory;

    return LUX_OK;
}

LuxError lux_gpu_sync(LuxGPU* gpu) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    return translate_backend_error(gpu->vtbl->sync(gpu->ctx));
}

const char* lux_gpu_error(LuxGPU* gpu) {
    return gpu ? gpu->last_error.c_str() : "null gpu";
}

// Backend query
int lux_backend_count(void) {
    std::call_once(g_init_flag, global_init);
    return static_cast<int>(lux::gpu::PluginLoader::instance().available_backends().size());
}

bool lux_backend_available(LuxBackend backend) {
    std::call_once(g_init_flag, global_init);
    auto& loader = lux::gpu::PluginLoader::instance();

    switch (backend) {
        case LUX_BACKEND_CPU: return true;
        case LUX_BACKEND_METAL: return loader.is_available("metal") || loader.load_backend("metal");
        case LUX_BACKEND_CUDA: return loader.is_available("cuda") || loader.load_backend("cuda");
        case LUX_BACKEND_DAWN: return loader.is_available("webgpu") || loader.load_backend("webgpu");
        default: return false;
    }
}

const char* lux_backend_name(LuxBackend backend) {
    switch (backend) {
        case LUX_BACKEND_AUTO: return "auto";
        case LUX_BACKEND_CPU: return "cpu";
        case LUX_BACKEND_METAL: return "metal";
        case LUX_BACKEND_CUDA: return "cuda";
        case LUX_BACKEND_DAWN: return "webgpu";
        default: return "unknown";
    }
}

int lux_device_count(LuxBackend backend) {
    std::call_once(g_init_flag, global_init);
    auto& loader = lux::gpu::PluginLoader::instance();

    if (backend == LUX_BACKEND_CPU) {
        return 1;  // CPU always has one "device"
    }
    // Plugin lookup is keyed by the canonical name string. Reuse lux_backend_name
    // so the enum→name mapping has one source of truth.
    const char* name = lux_backend_name(backend);
    if (!name || backend == LUX_BACKEND_AUTO) return 0;

    if (!loader.is_available(name)) {
        if (!loader.load_backend(name)) {
            return 0;
        }
    }

    const auto* b = loader.get_backend(name);
    if (!b || !b->desc.vtbl || !b->desc.vtbl->get_device_count) {
        return 0;
    }

    int count = 0;
    if (b->desc.vtbl->get_device_count(&count) == LUX_BACKEND_OK) {
        return count;
    }
    return 0;
}

LuxError lux_device_info(LuxBackend backend, int index, LuxDeviceInfo* info) {
    if (!info) return LUX_ERROR_INVALID_ARGUMENT;

    std::call_once(g_init_flag, global_init);
    auto& loader = lux::gpu::PluginLoader::instance();

    if (backend == LUX_BACKEND_CPU) {
        // CPU backend info
        info->backend = LUX_BACKEND_CPU;
        info->index = 0;
        info->name = "CPU";
        info->vendor = "Host";
        info->memory_total = 0;
        info->memory_available = 0;
        info->is_discrete = false;
        info->is_unified_memory = true;
        info->compute_units = 1;
        info->max_workgroup_size = 1;
        return LUX_OK;
    }

    const char* name = lux_backend_name(backend);
    if (!name || backend == LUX_BACKEND_AUTO) {
        return LUX_ERROR_BACKEND_NOT_AVAILABLE;
    }

    if (!loader.is_available(name)) {
        if (!loader.load_backend(name)) {
            return LUX_ERROR_BACKEND_NOT_AVAILABLE;
        }
    }

    const auto* b = loader.get_backend(name);
    if (!b || !b->desc.vtbl) {
        return LUX_ERROR_BACKEND_NOT_AVAILABLE;
    }

    // Create temporary context for device info query
    // NOTE: The returned name/vendor pointers must be static strings in the backend.
    // Backend implementations must not return pointers to context-owned memory.
    if (!b->desc.vtbl->create_context) {
        return LUX_ERROR_NOT_SUPPORTED;
    }

    LuxBackendContext* ctx = b->desc.vtbl->create_context(index);
    if (!ctx) {
        return LUX_ERROR_DEVICE_NOT_FOUND;
    }

    LuxBackendDeviceInfo binfo = {};
    LuxBackendError err = LUX_BACKEND_OK;
    if (b->desc.vtbl->get_device_info) {
        err = b->desc.vtbl->get_device_info(ctx, &binfo);
    }

    // Copy string data before destroying context (in case backend returns
    // context-owned strings - backends should return static strings per contract)
    const char* saved_name = binfo.name;
    const char* saved_vendor = binfo.vendor;

    if (b->desc.vtbl->destroy_context) {
        b->desc.vtbl->destroy_context(ctx);
    }

    if (err != LUX_BACKEND_OK) {
        return translate_backend_error(err);
    }

    info->backend = backend;
    info->index = index;
    info->name = saved_name;
    info->vendor = saved_vendor;
    info->memory_total = binfo.memory_total;
    info->memory_available = binfo.memory_available;
    info->compute_units = binfo.compute_units;
    info->max_workgroup_size = binfo.max_workgroup_size;
    info->is_discrete = binfo.is_discrete;
    info->is_unified_memory = binfo.is_unified_memory;

    return LUX_OK;
}

// =============================================================================
// Tensor Operations
// =============================================================================

LuxTensor* lux_tensor_zeros(LuxGPU* gpu, const int64_t* shape, int ndim, LuxDtype dtype) {
    if (!gpu || !shape || ndim <= 0) return nullptr;

    auto t = new LuxTensor();
    t->shape.assign(shape, shape + ndim);
    t->dtype = dtype;
    t->gpu = gpu;
    // R-1: capture (vtbl, ctx) AND bump outstanding_tensors under the SAME
    // lock acquisition. Without this, a concurrent set_backend can swap the
    // backend out from between the capture and the bump — the new tensor
    // then dispatches through stale pointers (UAF) while the refcount
    // protects nothing. Match cached vtbl/ctx with the counter.
    const lux_gpu_backend_vtbl* vtbl;
    LuxBackendContext* ctx;
    {
        std::lock_guard<std::mutex> lk(gpu->backend_mu);
        if (!gpu->vtbl) {
            delete t;
            return nullptr;
        }
        vtbl = gpu->vtbl;
        ctx  = gpu->ctx;
        t->vtbl = vtbl;
        t->ctx  = ctx;
        ++gpu->outstanding_tensors;
    }

    // Check for size overflow
    int64_t total = t->size();
    if (total <= 0) {
        delete t;
        return nullptr;
    }

    size_t elem_size = t->element_size();
    // Check for byte count overflow
    if (static_cast<uint64_t>(total) > std::numeric_limits<size_t>::max() / elem_size) {
        delete t;
        return nullptr;
    }
    size_t bytes = static_cast<size_t>(total) * elem_size;
    t->host_data.resize(bytes, 0);

    if (vtbl->buffer_alloc_with_data) {
        t->device_buffer = vtbl->buffer_alloc_with_data(ctx, t->host_data.data(), bytes);
    } else if (vtbl->buffer_alloc) {
        t->device_buffer = vtbl->buffer_alloc(ctx, bytes);
    }

    return t;
}

LuxTensor* lux_tensor_ones(LuxGPU* gpu, const int64_t* shape, int ndim, LuxDtype dtype) {
    return lux_tensor_full(gpu, shape, ndim, dtype, 1.0);
}

LuxTensor* lux_tensor_full(LuxGPU* gpu, const int64_t* shape, int ndim, LuxDtype dtype, double value) {
    if (!gpu || !shape || ndim <= 0) return nullptr;

    auto t = new LuxTensor();
    t->shape.assign(shape, shape + ndim);
    t->dtype = dtype;
    t->gpu = gpu;
    // R-1: same single-lock capture+increment pattern as lux_tensor_zeros.
    const lux_gpu_backend_vtbl* vtbl;
    LuxBackendContext* ctx;
    {
        std::lock_guard<std::mutex> lk(gpu->backend_mu);
        if (!gpu->vtbl) {
            delete t;
            return nullptr;
        }
        vtbl = gpu->vtbl;
        ctx  = gpu->ctx;
        t->vtbl = vtbl;
        t->ctx  = ctx;
        ++gpu->outstanding_tensors;
    }

    // Check for size overflow
    int64_t total = t->size();
    if (total <= 0) {
        delete t;
        return nullptr;
    }

    size_t elem_size = t->element_size();
    if (static_cast<uint64_t>(total) > std::numeric_limits<size_t>::max() / elem_size) {
        delete t;
        return nullptr;
    }
    size_t bytes = static_cast<size_t>(total) * elem_size;
    t->host_data.resize(bytes);

    // Fill host data
    if (dtype == LUX_FLOAT32) {
        float v = static_cast<float>(value);
        float* ptr = reinterpret_cast<float*>(t->host_data.data());
        for (int64_t i = 0; i < t->size(); i++) ptr[i] = v;
    }

    // Copy to device
    if (vtbl->buffer_alloc_with_data) {
        t->device_buffer = vtbl->buffer_alloc_with_data(ctx, t->host_data.data(), bytes);
    }

    return t;
}

LuxTensor* lux_tensor_from_data(LuxGPU* gpu, const void* data, const int64_t* shape, int ndim, LuxDtype dtype) {
    if (!gpu || !data || !shape || ndim <= 0) return nullptr;

    auto t = new LuxTensor();
    t->shape.assign(shape, shape + ndim);
    t->dtype = dtype;
    t->gpu = gpu;
    // R-1: same single-lock capture+increment pattern as lux_tensor_zeros.
    const lux_gpu_backend_vtbl* vtbl;
    LuxBackendContext* ctx;
    {
        std::lock_guard<std::mutex> lk(gpu->backend_mu);
        if (!gpu->vtbl) {
            delete t;
            return nullptr;
        }
        vtbl = gpu->vtbl;
        ctx  = gpu->ctx;
        t->vtbl = vtbl;
        t->ctx  = ctx;
        ++gpu->outstanding_tensors;
    }

    // Check for size overflow
    int64_t total = t->size();
    if (total <= 0) {
        delete t;
        return nullptr;
    }

    size_t elem_size = t->element_size();
    if (static_cast<uint64_t>(total) > std::numeric_limits<size_t>::max() / elem_size) {
        delete t;
        return nullptr;
    }
    size_t bytes = static_cast<size_t>(total) * elem_size;
    t->host_data.resize(bytes);
    std::memcpy(t->host_data.data(), data, bytes);

    if (vtbl->buffer_alloc_with_data) {
        t->device_buffer = vtbl->buffer_alloc_with_data(ctx, data, bytes);
    }

    return t;
}

void lux_tensor_destroy(LuxTensor* tensor) {
    delete tensor;
}

// =============================================================================
// LuxBuffer — raw byte buffer with explicit memory class.
//
// Public surface introduced in v0.3 for callers (multichain, FHE state) that
// want zero-copy access on UMA backends without paying for LuxTensor's
// typed wrapper. The implementation reuses the existing vtbl buffer_alloc /
// buffer_free / buffer_get_host_ptr triplet so every backend already
// supports it; the LuxBuffer struct just records the memtype the caller
// chose so lux_gpu_buffer_data can return NULL for LUX_MEM_DEVICE without
// dispatching down to the backend (which has no notion of memtype).
//
// LUX_MEM_SHARED behavior is backend-defined:
//   - Metal (Apple UMA): buffer_get_host_ptr → [mtlBuffer contents]; the
//     pointer IS the device-readable memory.
//   - CUDA managed: buffer_get_host_ptr → cudaMallocManaged pointer.
//   - Dawn/WebGPU: buffer_get_host_ptr → mappedAtCreation getMappedRange,
//     or NULL if the backend didn't allocate a mapped buffer.
//   - CPU backend: buffer_get_host_ptr → underlying malloc pointer.
//
// LUX_MEM_HOST always returns a valid host pointer (same as SHARED on
// CPU/Metal; on CUDA/Dawn it allocates a discrete host staging buffer).
// =============================================================================

struct LuxBuffer {
    LuxBackendBuffer* backend_buffer = nullptr;
    const lux_gpu_backend_vtbl* vtbl = nullptr;
    LuxBackendContext* ctx = nullptr;
    size_t bytes = 0;
    LuxMemType mem_type = LUX_MEM_DEVICE;

    ~LuxBuffer() {
        if (backend_buffer && vtbl && vtbl->buffer_free && ctx) {
            vtbl->buffer_free(ctx, backend_buffer);
        }
    }
};

LuxBuffer* lux_gpu_buffer_create(LuxGPU* gpu, size_t bytes, LuxMemType mem_type) {
    if (!gpu || bytes == 0) return nullptr;

    const lux_gpu_backend_vtbl* vtbl = nullptr;
    LuxBackendContext* ctx = nullptr;
    {
        std::lock_guard<std::mutex> lk(gpu->backend_mu);
        vtbl = gpu->vtbl;
        ctx = gpu->ctx;
    }
    if (!vtbl || !vtbl->buffer_alloc) {
        gpu->set_error("buffer_alloc not supported by active backend");
        return nullptr;
    }

    LuxBackendBuffer* bb = vtbl->buffer_alloc(ctx, bytes);
    if (!bb) {
        gpu->set_error("buffer_alloc returned NULL (out of memory)");
        return nullptr;
    }

    auto* buf = new LuxBuffer();
    buf->backend_buffer = bb;
    buf->vtbl = vtbl;
    buf->ctx = ctx;
    buf->bytes = bytes;
    buf->mem_type = mem_type;
    return buf;
}

void lux_gpu_buffer_destroy(LuxBuffer* buf) {
    delete buf;
}

size_t lux_gpu_buffer_size(LuxBuffer* buf) {
    return buf ? buf->bytes : 0;
}

LuxMemType lux_gpu_buffer_mem_type(LuxBuffer* buf) {
    return buf ? buf->mem_type : LUX_MEM_DEVICE;
}

void* lux_gpu_buffer_data(LuxBuffer* buf) {
    // LUX_MEM_DEVICE has no host pointer by definition. Returning NULL is
    // the documented contract — callers route through buffer_write/read.
    if (!buf || buf->mem_type == LUX_MEM_DEVICE) return nullptr;
    if (!buf->vtbl || !buf->vtbl->buffer_get_host_ptr) return nullptr;
    // For LUX_MEM_SHARED / LUX_MEM_HOST: backends that don't support host
    // mapping return NULL from buffer_get_host_ptr; callers must check and
    // either recreate with copy-in/out or accept the NULL.
    return buf->vtbl->buffer_get_host_ptr(buf->ctx, buf->backend_buffer);
}

LuxError lux_gpu_buffer_write(LuxBuffer* buf, const void* src, size_t bytes) {
    if (!buf || !src) return LUX_ERROR_INVALID_ARGUMENT;
    if (bytes > buf->bytes) return LUX_ERROR_INVALID_ARGUMENT;
    if (!buf->vtbl || !buf->vtbl->buffer_copy_from_host) {
        return LUX_ERROR_NOT_SUPPORTED;
    }
    LuxBackendError err = buf->vtbl->buffer_copy_from_host(
        buf->ctx, buf->backend_buffer, src, bytes);
    return translate_backend_error(err);
}

LuxError lux_gpu_buffer_read(LuxBuffer* buf, void* dst, size_t bytes) {
    if (!buf || !dst) return LUX_ERROR_INVALID_ARGUMENT;
    if (bytes > buf->bytes) return LUX_ERROR_INVALID_ARGUMENT;
    if (!buf->vtbl || !buf->vtbl->buffer_copy_to_host) {
        return LUX_ERROR_NOT_SUPPORTED;
    }
    LuxBackendError err = buf->vtbl->buffer_copy_to_host(
        buf->ctx, buf->backend_buffer, dst, bytes);
    return translate_backend_error(err);
}

int lux_tensor_ndim(LuxTensor* tensor) {
    return tensor ? static_cast<int>(tensor->shape.size()) : 0;
}

int64_t lux_tensor_shape(LuxTensor* tensor, int dim) {
    return (tensor && dim >= 0 && dim < static_cast<int>(tensor->shape.size()))
        ? tensor->shape[static_cast<size_t>(dim)] : 0;
}

int64_t lux_tensor_size(LuxTensor* tensor) {
    return tensor ? tensor->size() : 0;
}

LuxDtype lux_tensor_dtype(LuxTensor* tensor) {
    return tensor ? tensor->dtype : LUX_FLOAT32;
}

LuxError lux_tensor_to_host(LuxTensor* tensor, void* data, size_t size) {
    if (!tensor || !data) return LUX_ERROR_INVALID_ARGUMENT;

    size_t bytes = static_cast<size_t>(tensor->size()) * tensor->element_size();
    if (size < bytes) return LUX_ERROR_INVALID_ARGUMENT;

    // If we have device buffer, sync from it
    if (tensor->device_buffer && tensor->vtbl && tensor->vtbl->buffer_copy_to_host) {
        LuxBackendError err = tensor->vtbl->buffer_copy_to_host(
            tensor->ctx, tensor->device_buffer, data, bytes
        );
        return translate_backend_error(err);
    }

    // Otherwise copy from host data
    std::memcpy(data, tensor->host_data.data(), bytes);
    return LUX_OK;
}

// Binary operations helper. `op` is the loaded backend's slot (may be null).
// `cpu_op` is g_cpu_backend.vtbl's slot — always non-null, used as fallback
// when the plugin returns NOT_SUPPORTED or the slot is null. Real op errors
// (anything other than LUX_BACKEND_ERROR_NOT_SUPPORTED) bubble out unchanged.
static LuxTensor* binary_op(LuxGPU* gpu, LuxTensor* a, LuxTensor* b,
                            LuxBackendError (*op)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, LuxBackendBuffer*, size_t),
                            CpuBinaryOp cpu_op) {
    if (!gpu || !a || !b || a->shape != b->shape) return nullptr;

    auto out = lux_tensor_zeros(gpu, a->shape.data(), static_cast<int>(a->shape.size()), a->dtype);
    if (!out) return nullptr;

    if (!(a->device_buffer && b->device_buffer && out->device_buffer)) return out;

    const size_t n = static_cast<size_t>(a->size());
    LuxBackendError err = op
        ? op(gpu->ctx, a->device_buffer, b->device_buffer, out->device_buffer, n)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_binary_f32(gpu->vtbl, gpu->ctx, a->device_buffer, b->device_buffer, out->device_buffer, n, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

LuxTensor* lux_tensor_add(LuxGPU* gpu, LuxTensor* a, LuxTensor* b) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return binary_op(gpu, a, b, gpu->vtbl->op_add_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_add_f32 : nullptr);
}

LuxTensor* lux_tensor_sub(LuxGPU* gpu, LuxTensor* a, LuxTensor* b) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return binary_op(gpu, a, b, gpu->vtbl->op_sub_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_sub_f32 : nullptr);
}

LuxTensor* lux_tensor_mul(LuxGPU* gpu, LuxTensor* a, LuxTensor* b) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return binary_op(gpu, a, b, gpu->vtbl->op_mul_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_mul_f32 : nullptr);
}

LuxTensor* lux_tensor_div(LuxGPU* gpu, LuxTensor* a, LuxTensor* b) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return binary_op(gpu, a, b, gpu->vtbl->op_div_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_div_f32 : nullptr);
}

LuxTensor* lux_tensor_matmul(LuxGPU* gpu, LuxTensor* a, LuxTensor* b) {
    if (!gpu || !gpu->vtbl || !a || !b) return nullptr;
    if (a->shape.size() != 2 || b->shape.size() != 2) return nullptr;
    if (a->shape[1] != b->shape[0]) return nullptr;

    int M = static_cast<int>(a->shape[0]);
    int K = static_cast<int>(a->shape[1]);
    int N = static_cast<int>(b->shape[1]);

    int64_t out_shape[2] = {M, N};
    auto out = lux_tensor_zeros(gpu, out_shape, 2, a->dtype);
    if (!out) return nullptr;

    if (!(a->device_buffer && b->device_buffer && out->device_buffer)) return out;

    auto cpu_op = g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_matmul_f32 : nullptr;
    LuxBackendError err = gpu->vtbl->op_matmul_f32
        ? gpu->vtbl->op_matmul_f32(gpu->ctx, a->device_buffer, b->device_buffer, out->device_buffer, M, K, N)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_matmul_f32(gpu->vtbl, gpu->ctx, a->device_buffer, b->device_buffer, out->device_buffer, M, K, N, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

// =============================================================================
// Unary operations helper
// =============================================================================

static LuxTensor* unary_op(LuxGPU* gpu, LuxTensor* t,
                           LuxBackendError (*op)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, size_t),
                           CpuUnaryOp cpu_op) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;

    auto out = lux_tensor_zeros(gpu, t->shape.data(), static_cast<int>(t->shape.size()), t->dtype);
    if (!out) return nullptr;

    if (!(t->device_buffer && out->device_buffer)) return out;

    const size_t n = static_cast<size_t>(t->size());
    LuxBackendError err = op
        ? op(gpu->ctx, t->device_buffer, out->device_buffer, n)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_unary_f32(gpu->vtbl, gpu->ctx, t->device_buffer, out->device_buffer, n, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

LuxTensor* lux_tensor_neg(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_neg_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_neg_f32 : nullptr);
}

LuxTensor* lux_tensor_exp(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_exp_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_exp_f32 : nullptr);
}

LuxTensor* lux_tensor_log(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_log_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_log_f32 : nullptr);
}

LuxTensor* lux_tensor_sqrt(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_sqrt_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_sqrt_f32 : nullptr);
}

LuxTensor* lux_tensor_abs(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_abs_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_abs_f32 : nullptr);
}

LuxTensor* lux_tensor_tanh(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_tanh_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_tanh_f32 : nullptr);
}

LuxTensor* lux_tensor_sigmoid(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_sigmoid_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_sigmoid_f32 : nullptr);
}

LuxTensor* lux_tensor_relu(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_relu_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_relu_f32 : nullptr);
}

LuxTensor* lux_tensor_gelu(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return nullptr;
    return unary_op(gpu, t, gpu->vtbl->op_gelu_f32, g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_gelu_f32 : nullptr);
}

// =============================================================================
// Scalar reductions
// =============================================================================

// Shared scalar reduce helper. Honours the plugin's op return code: on
// NOT_SUPPORTED, route to g_cpu_backend.vtbl. On any real backend error,
// return 0.0f (legacy callers can't surface an error code from a scalar
// return; the host-side `result` stays at its zero default). All scalar
// reduces share this path so the silent-zero bug Red found in the CUDA
// path closes uniformly across CUDA / Metal / WebGPU.
static float scalar_reduce(LuxGPU* gpu, LuxTensor* t,
                           LuxBackendError (*op)(LuxBackendContext*, LuxBackendBuffer*, LuxBackendBuffer*, size_t),
                           CpuReduce1Op cpu_op) {
    if (!gpu || !gpu->vtbl || !t) return 0.0f;

    int64_t one = 1;
    auto out = lux_tensor_zeros(gpu, &one, 1, LUX_FLOAT32);
    if (!out) return 0.0f;

    float result = 0.0f;
    if (t->device_buffer && out->device_buffer) {
        const size_t n = static_cast<size_t>(t->size());
        LuxBackendError err = op
            ? op(gpu->ctx, t->device_buffer, out->device_buffer, n)
            : LUX_BACKEND_ERROR_NOT_SUPPORTED;
        if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
            err = cpu_fallback_reduce1_f32(gpu->vtbl, gpu->ctx, t->device_buffer, out->device_buffer, n, cpu_op);
        }
        if (err == LUX_BACKEND_OK) {
            lux_tensor_to_host(out, &result, sizeof(float));
        }
    }
    lux_tensor_destroy(out);
    return result;
}

float lux_tensor_reduce_sum(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return 0.0f;
    return scalar_reduce(gpu, t, gpu->vtbl->op_reduce_sum_f32,
                         g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_reduce_sum_f32 : nullptr);
}

float lux_tensor_reduce_max(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return 0.0f;
    return scalar_reduce(gpu, t, gpu->vtbl->op_reduce_max_f32,
                         g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_reduce_max_f32 : nullptr);
}

float lux_tensor_reduce_min(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return 0.0f;
    return scalar_reduce(gpu, t, gpu->vtbl->op_reduce_min_f32,
                         g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_reduce_min_f32 : nullptr);
}

float lux_tensor_reduce_mean(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl) return 0.0f;
    return scalar_reduce(gpu, t, gpu->vtbl->op_reduce_mean_f32,
                         g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_reduce_mean_f32 : nullptr);
}

// =============================================================================
// Axis Reduction Helpers
// =============================================================================

// Compute output shape after reducing along specified axes
static std::vector<int64_t> compute_reduced_shape(const std::vector<int64_t>& shape, const int* axes, int naxes) {
    std::vector<bool> reduce_axis(shape.size(), false);
    for (int i = 0; i < naxes; i++) {
        int ax = axes[i];
        if (ax < 0) ax += static_cast<int>(shape.size());
        if (ax >= 0 && ax < static_cast<int>(shape.size())) {
            reduce_axis[static_cast<size_t>(ax)] = true;
        }
    }

    std::vector<int64_t> out_shape;
    for (size_t i = 0; i < shape.size(); i++) {
        if (!reduce_axis[i]) {
            out_shape.push_back(shape[i]);
        }
    }
    if (out_shape.empty()) {
        out_shape.push_back(1);  // Scalar result
    }
    return out_shape;
}

// Compute outer_size and inner_size for contiguous last-axis reduction
// Returns true if reduction can be expressed as (outer_size, inner_size) -> outer_size
static bool can_use_axis_reduction(const std::vector<int64_t>& shape, const int* axes, int naxes,
                                    size_t* outer_size, size_t* inner_size) {
    if (naxes != 1 || shape.empty()) return false;

    int ax = axes[0];
    if (ax < 0) ax += static_cast<int>(shape.size());
    if (ax < 0 || ax >= static_cast<int>(shape.size())) return false;

    // Only support reduction along last axis for backend dispatch
    if (ax != static_cast<int>(shape.size()) - 1) return false;

    *inner_size = static_cast<size_t>(shape.back());
    *outer_size = 1;
    for (size_t i = 0; i < shape.size() - 1; i++) {
        *outer_size *= static_cast<size_t>(shape[i]);
    }
    return true;
}

// CPU fallback for sum reduction along axes
static void cpu_reduce_sum_axes(const float* in, float* out, const std::vector<int64_t>& shape,
                                 const int* axes, int naxes, const std::vector<int64_t>& out_shape) {
    std::vector<bool> reduce_axis(shape.size(), false);
    for (int i = 0; i < naxes; i++) {
        int ax = axes[i];
        if (ax < 0) ax += static_cast<int>(shape.size());
        if (ax >= 0 && ax < static_cast<int>(shape.size())) {
            reduce_axis[static_cast<size_t>(ax)] = true;
        }
    }

    // Compute strides for input
    std::vector<size_t> strides(shape.size());
    size_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; i--) {
        strides[static_cast<size_t>(i)] = stride;
        stride *= static_cast<size_t>(shape[static_cast<size_t>(i)]);
    }

    // Compute output size
    size_t out_size = 1;
    for (auto d : out_shape) out_size *= static_cast<size_t>(d);
    std::memset(out, 0, out_size * sizeof(float));

    // Iterate over input and accumulate
    size_t in_size = stride;
    for (size_t idx = 0; idx < in_size; idx++) {
        // Decompose linear index into multi-index
        size_t tmp = idx;
        size_t out_idx = 0;
        for (int d = static_cast<int>(shape.size()) - 1; d >= 0; d--) {
            size_t coord = tmp % static_cast<size_t>(shape[static_cast<size_t>(d)]);
            tmp /= static_cast<size_t>(shape[static_cast<size_t>(d)]);
            if (!reduce_axis[static_cast<size_t>(d)]) {
                // Find position in output
                int out_d = 0;
                for (int k = 0; k < d; k++) {
                    if (!reduce_axis[static_cast<size_t>(k)]) out_d++;
                }
                // Compute contribution to out_idx
                size_t os = 1;
                for (size_t k = static_cast<size_t>(out_d) + 1; k < out_shape.size(); k++) {
                    os *= static_cast<size_t>(out_shape[k]);
                }
                out_idx += coord * os;
            }
        }
        out[out_idx] += in[idx];
    }
}

// CPU fallback for max reduction along axes
static void cpu_reduce_max_axes(const float* in, float* out, const std::vector<int64_t>& shape,
                                 const int* axes, int naxes, const std::vector<int64_t>& out_shape) {
    std::vector<bool> reduce_axis(shape.size(), false);
    for (int i = 0; i < naxes; i++) {
        int ax = axes[i];
        if (ax < 0) ax += static_cast<int>(shape.size());
        if (ax >= 0 && ax < static_cast<int>(shape.size())) {
            reduce_axis[static_cast<size_t>(ax)] = true;
        }
    }

    std::vector<size_t> strides(shape.size());
    size_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; i--) {
        strides[static_cast<size_t>(i)] = stride;
        stride *= static_cast<size_t>(shape[static_cast<size_t>(i)]);
    }

    size_t out_size = 1;
    for (auto d : out_shape) out_size *= static_cast<size_t>(d);

    // Initialize with -inf
    for (size_t i = 0; i < out_size; i++) {
        out[i] = -std::numeric_limits<float>::infinity();
    }

    size_t in_size = stride;
    for (size_t idx = 0; idx < in_size; idx++) {
        size_t tmp = idx;
        size_t out_idx = 0;
        for (int d = static_cast<int>(shape.size()) - 1; d >= 0; d--) {
            size_t coord = tmp % static_cast<size_t>(shape[static_cast<size_t>(d)]);
            tmp /= static_cast<size_t>(shape[static_cast<size_t>(d)]);
            if (!reduce_axis[static_cast<size_t>(d)]) {
                int out_d = 0;
                for (int k = 0; k < d; k++) {
                    if (!reduce_axis[static_cast<size_t>(k)]) out_d++;
                }
                size_t os = 1;
                for (size_t k = static_cast<size_t>(out_d) + 1; k < out_shape.size(); k++) {
                    os *= static_cast<size_t>(out_shape[k]);
                }
                out_idx += coord * os;
            }
        }
        if (in[idx] > out[out_idx]) {
            out[out_idx] = in[idx];
        }
    }
}

// CPU fallback for min reduction along axes
static void cpu_reduce_min_axes(const float* in, float* out, const std::vector<int64_t>& shape,
                                 const int* axes, int naxes, const std::vector<int64_t>& out_shape) {
    std::vector<bool> reduce_axis(shape.size(), false);
    for (int i = 0; i < naxes; i++) {
        int ax = axes[i];
        if (ax < 0) ax += static_cast<int>(shape.size());
        if (ax >= 0 && ax < static_cast<int>(shape.size())) {
            reduce_axis[static_cast<size_t>(ax)] = true;
        }
    }

    std::vector<size_t> strides(shape.size());
    size_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; i--) {
        strides[static_cast<size_t>(i)] = stride;
        stride *= static_cast<size_t>(shape[static_cast<size_t>(i)]);
    }

    size_t out_size = 1;
    for (auto d : out_shape) out_size *= static_cast<size_t>(d);

    for (size_t i = 0; i < out_size; i++) {
        out[i] = std::numeric_limits<float>::infinity();
    }

    size_t in_size = stride;
    for (size_t idx = 0; idx < in_size; idx++) {
        size_t tmp = idx;
        size_t out_idx = 0;
        for (int d = static_cast<int>(shape.size()) - 1; d >= 0; d--) {
            size_t coord = tmp % static_cast<size_t>(shape[static_cast<size_t>(d)]);
            tmp /= static_cast<size_t>(shape[static_cast<size_t>(d)]);
            if (!reduce_axis[static_cast<size_t>(d)]) {
                int out_d = 0;
                for (int k = 0; k < d; k++) {
                    if (!reduce_axis[static_cast<size_t>(k)]) out_d++;
                }
                size_t os = 1;
                for (size_t k = static_cast<size_t>(out_d) + 1; k < out_shape.size(); k++) {
                    os *= static_cast<size_t>(out_shape[k]);
                }
                out_idx += coord * os;
            }
        }
        if (in[idx] < out[out_idx]) {
            out[out_idx] = in[idx];
        }
    }
}

// =============================================================================
// Axis Reduction API
// =============================================================================

LuxTensor* lux_tensor_sum(LuxGPU* gpu, LuxTensor* t, const int* axes, int naxes) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;

    // Global reduction: axes=null && naxes=0
    if (axes == nullptr || naxes <= 0) {
        // Return scalar with global sum
        float sum = lux_tensor_reduce_sum(gpu, t);
        int64_t one = 1;
        auto out = lux_tensor_zeros(gpu, &one, 1, t->dtype);
        if (!out) return nullptr;

        // Set the scalar value
        float* data = &sum;
        out->host_data.resize(sizeof(float));
        std::memcpy(out->host_data.data(), data, sizeof(float));
        if (out->device_buffer && gpu->vtbl->buffer_copy_from_host) {
            gpu->vtbl->buffer_copy_from_host(gpu->ctx, out->device_buffer, data, sizeof(float));
        }
        return out;
    }

    std::vector<int64_t> out_shape = compute_reduced_shape(t->shape, axes, naxes);
    auto out = lux_tensor_zeros(gpu, out_shape.data(), static_cast<int>(out_shape.size()), t->dtype);
    if (!out) return nullptr;

    // Try backend dispatch for single last-axis reduction
    size_t outer_size, inner_size;
    if (gpu->vtbl->op_reduce_sum_axis_f32 &&
        can_use_axis_reduction(t->shape, axes, naxes, &outer_size, &inner_size) &&
        t->device_buffer && out->device_buffer) {
        LuxBackendError err = gpu->vtbl->op_reduce_sum_axis_f32(
            gpu->ctx, t->device_buffer, out->device_buffer, outer_size, inner_size);
        if (err == LUX_BACKEND_OK) return out;
    }

    // CPU fallback: sync input to host, compute, sync output to device
    std::vector<float> in_data(static_cast<size_t>(t->size()));
    lux_tensor_to_host(t, in_data.data(), in_data.size() * sizeof(float));

    std::vector<float> out_data(static_cast<size_t>(out->size()));
    cpu_reduce_sum_axes(in_data.data(), out_data.data(), t->shape, axes, naxes, out_shape);

    // Copy result to output tensor host_data and device
    std::memcpy(out->host_data.data(), out_data.data(), out_data.size() * sizeof(float));
    if (out->device_buffer && gpu->vtbl->buffer_copy_from_host) {
        gpu->vtbl->buffer_copy_from_host(gpu->ctx, out->device_buffer,
                                          out_data.data(), out_data.size() * sizeof(float));
    }

    return out;
}

LuxTensor* lux_tensor_mean(LuxGPU* gpu, LuxTensor* t, const int* axes, int naxes) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;

    // Global reduction: axes=null && naxes=0
    if (axes == nullptr || naxes <= 0) {
        float mean = lux_tensor_reduce_mean(gpu, t);
        int64_t one = 1;
        auto out = lux_tensor_zeros(gpu, &one, 1, t->dtype);
        if (!out) return nullptr;

        float* data = &mean;
        out->host_data.resize(sizeof(float));
        std::memcpy(out->host_data.data(), data, sizeof(float));
        if (out->device_buffer && gpu->vtbl->buffer_copy_from_host) {
            gpu->vtbl->buffer_copy_from_host(gpu->ctx, out->device_buffer, data, sizeof(float));
        }
        return out;
    }

    // Compute sum first
    LuxTensor* sum_tensor = lux_tensor_sum(gpu, t, axes, naxes);
    if (!sum_tensor) return nullptr;

    // Compute reduction factor
    int64_t reduce_count = 1;
    for (int i = 0; i < naxes; i++) {
        int ax = axes[i];
        if (ax < 0) ax += static_cast<int>(t->shape.size());
        if (ax >= 0 && ax < static_cast<int>(t->shape.size())) {
            reduce_count *= t->shape[static_cast<size_t>(ax)];
        }
    }

    // Divide by reduction count (in-place on host data)
    std::vector<float> data(static_cast<size_t>(sum_tensor->size()));
    lux_tensor_to_host(sum_tensor, data.data(), data.size() * sizeof(float));

    float scale = 1.0f / static_cast<float>(reduce_count);
    for (size_t i = 0; i < data.size(); i++) {
        data[i] *= scale;
    }

    std::memcpy(sum_tensor->host_data.data(), data.data(), data.size() * sizeof(float));
    if (sum_tensor->device_buffer && gpu->vtbl->buffer_copy_from_host) {
        gpu->vtbl->buffer_copy_from_host(gpu->ctx, sum_tensor->device_buffer,
                                          data.data(), data.size() * sizeof(float));
    }

    return sum_tensor;
}

LuxTensor* lux_tensor_max(LuxGPU* gpu, LuxTensor* t, const int* axes, int naxes) {
    if (!gpu || !gpu->vtbl || !t || !axes || naxes <= 0) return nullptr;

    std::vector<int64_t> out_shape = compute_reduced_shape(t->shape, axes, naxes);
    auto out = lux_tensor_zeros(gpu, out_shape.data(), static_cast<int>(out_shape.size()), t->dtype);
    if (!out) return nullptr;

    // Try backend dispatch for single last-axis reduction
    size_t outer_size, inner_size;
    if (gpu->vtbl->op_reduce_max_axis_f32 &&
        can_use_axis_reduction(t->shape, axes, naxes, &outer_size, &inner_size) &&
        t->device_buffer && out->device_buffer) {
        LuxBackendError err = gpu->vtbl->op_reduce_max_axis_f32(
            gpu->ctx, t->device_buffer, out->device_buffer, outer_size, inner_size);
        if (err == LUX_BACKEND_OK) return out;
    }

    // CPU fallback
    std::vector<float> in_data(static_cast<size_t>(t->size()));
    lux_tensor_to_host(t, in_data.data(), in_data.size() * sizeof(float));

    std::vector<float> out_data(static_cast<size_t>(out->size()));
    cpu_reduce_max_axes(in_data.data(), out_data.data(), t->shape, axes, naxes, out_shape);

    std::memcpy(out->host_data.data(), out_data.data(), out_data.size() * sizeof(float));
    if (out->device_buffer && gpu->vtbl->buffer_copy_from_host) {
        gpu->vtbl->buffer_copy_from_host(gpu->ctx, out->device_buffer,
                                          out_data.data(), out_data.size() * sizeof(float));
    }

    return out;
}

LuxTensor* lux_tensor_min(LuxGPU* gpu, LuxTensor* t, const int* axes, int naxes) {
    if (!gpu || !gpu->vtbl || !t || !axes || naxes <= 0) return nullptr;

    std::vector<int64_t> out_shape = compute_reduced_shape(t->shape, axes, naxes);
    auto out = lux_tensor_zeros(gpu, out_shape.data(), static_cast<int>(out_shape.size()), t->dtype);
    if (!out) return nullptr;

    // CPU fallback (no backend op_reduce_min_axis_f32 in vtable)
    std::vector<float> in_data(static_cast<size_t>(t->size()));
    lux_tensor_to_host(t, in_data.data(), in_data.size() * sizeof(float));

    std::vector<float> out_data(static_cast<size_t>(out->size()));
    cpu_reduce_min_axes(in_data.data(), out_data.data(), t->shape, axes, naxes, out_shape);

    std::memcpy(out->host_data.data(), out_data.data(), out_data.size() * sizeof(float));
    if (out->device_buffer && gpu->vtbl->buffer_copy_from_host) {
        gpu->vtbl->buffer_copy_from_host(gpu->ctx, out->device_buffer,
                                          out_data.data(), out_data.size() * sizeof(float));
    }

    return out;
}

// =============================================================================
// Softmax and normalization
// =============================================================================

LuxTensor* lux_tensor_softmax(LuxGPU* gpu, LuxTensor* t, int axis) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;
    if (t->shape.size() < 1) return nullptr;

    // For now, only support last axis softmax
    (void)axis;
    size_t cols = static_cast<size_t>(t->shape.back());
    size_t rows = static_cast<size_t>(t->size()) / cols;

    auto out = lux_tensor_zeros(gpu, t->shape.data(), static_cast<int>(t->shape.size()), t->dtype);
    if (!out) return nullptr;

    if (!(t->device_buffer && out->device_buffer)) return out;

    auto cpu_op = g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_softmax_f32 : nullptr;
    LuxBackendError err = gpu->vtbl->op_softmax_f32
        ? gpu->vtbl->op_softmax_f32(gpu->ctx, t->device_buffer, out->device_buffer, rows, cols)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_softmax_like_f32(gpu->vtbl, gpu->ctx, t->device_buffer, out->device_buffer, rows, cols, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

LuxTensor* lux_tensor_log_softmax(LuxGPU* gpu, LuxTensor* t, int axis) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;
    if (t->shape.size() < 1) return nullptr;

    (void)axis;
    size_t cols = static_cast<size_t>(t->shape.back());
    size_t rows = static_cast<size_t>(t->size()) / cols;

    auto out = lux_tensor_zeros(gpu, t->shape.data(), static_cast<int>(t->shape.size()), t->dtype);
    if (!out) return nullptr;

    if (!(t->device_buffer && out->device_buffer)) return out;

    auto cpu_op = g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_log_softmax_f32 : nullptr;
    LuxBackendError err = gpu->vtbl->op_log_softmax_f32
        ? gpu->vtbl->op_log_softmax_f32(gpu->ctx, t->device_buffer, out->device_buffer, rows, cols)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_softmax_like_f32(gpu->vtbl, gpu->ctx, t->device_buffer, out->device_buffer, rows, cols, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

LuxTensor* lux_tensor_layer_norm(LuxGPU* gpu, LuxTensor* t, LuxTensor* gamma, LuxTensor* beta, float eps) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;
    if (t->shape.size() < 1) return nullptr;

    size_t dim = static_cast<size_t>(t->shape.back());
    size_t batch_size = static_cast<size_t>(t->size()) / dim;

    auto out = lux_tensor_zeros(gpu, t->shape.data(), static_cast<int>(t->shape.size()), t->dtype);
    if (!out) return nullptr;

    LuxBackendBuffer* gamma_buf = gamma ? gamma->device_buffer : nullptr;
    LuxBackendBuffer* beta_buf = beta ? beta->device_buffer : nullptr;

    if (!(t->device_buffer && out->device_buffer)) return out;

    auto cpu_op = g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_layer_norm_f32 : nullptr;
    LuxBackendError err = gpu->vtbl->op_layer_norm_f32
        ? gpu->vtbl->op_layer_norm_f32(gpu->ctx, t->device_buffer, out->device_buffer, gamma_buf, beta_buf, batch_size, dim, eps)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_layer_norm_f32(gpu->vtbl, gpu->ctx, t->device_buffer, out->device_buffer, gamma_buf, beta_buf, batch_size, dim, eps, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

LuxTensor* lux_tensor_rms_norm(LuxGPU* gpu, LuxTensor* t, LuxTensor* weight, float eps) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;
    if (t->shape.size() < 1) return nullptr;

    size_t dim = static_cast<size_t>(t->shape.back());
    size_t batch_size = static_cast<size_t>(t->size()) / dim;

    auto out = lux_tensor_zeros(gpu, t->shape.data(), static_cast<int>(t->shape.size()), t->dtype);
    if (!out) return nullptr;

    LuxBackendBuffer* weight_buf = weight ? weight->device_buffer : nullptr;

    if (!(t->device_buffer && out->device_buffer)) return out;

    auto cpu_op = g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_rms_norm_f32 : nullptr;
    LuxBackendError err = gpu->vtbl->op_rms_norm_f32
        ? gpu->vtbl->op_rms_norm_f32(gpu->ctx, t->device_buffer, out->device_buffer, weight_buf, batch_size, dim, eps)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_rms_norm_f32(gpu->vtbl, gpu->ctx, t->device_buffer, out->device_buffer, weight_buf, batch_size, dim, eps, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

// =============================================================================
// Transpose and copy
// =============================================================================

LuxTensor* lux_tensor_transpose(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;
    if (t->shape.size() != 2) return nullptr;

    int rows = static_cast<int>(t->shape[0]);
    int cols = static_cast<int>(t->shape[1]);

    int64_t out_shape[2] = {cols, rows};
    auto out = lux_tensor_zeros(gpu, out_shape, 2, t->dtype);
    if (!out) return nullptr;

    if (!(t->device_buffer && out->device_buffer)) return out;

    auto cpu_op = g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_transpose_f32 : nullptr;
    LuxBackendError err = gpu->vtbl->op_transpose_f32
        ? gpu->vtbl->op_transpose_f32(gpu->ctx, t->device_buffer, out->device_buffer, rows, cols)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_transpose_f32(gpu->vtbl, gpu->ctx, t->device_buffer, out->device_buffer, rows, cols, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

LuxTensor* lux_tensor_copy(LuxGPU* gpu, LuxTensor* t) {
    if (!gpu || !gpu->vtbl || !t) return nullptr;

    auto out = lux_tensor_zeros(gpu, t->shape.data(), static_cast<int>(t->shape.size()), t->dtype);
    if (!out) return nullptr;

    if (!(t->device_buffer && out->device_buffer)) return out;

    const size_t n = static_cast<size_t>(t->size());
    auto cpu_op = g_cpu_backend.vtbl ? g_cpu_backend.vtbl->op_copy_f32 : nullptr;
    LuxBackendError err = gpu->vtbl->op_copy_f32
        ? gpu->vtbl->op_copy_f32(gpu->ctx, t->device_buffer, out->device_buffer, n)
        : LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (err == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
        err = cpu_fallback_unary_f32(gpu->vtbl, gpu->ctx, t->device_buffer, out->device_buffer, n, cpu_op);
    }
    if (err != LUX_BACKEND_OK) {
        delete out;
        return nullptr;
    }

    return out;
}

// =============================================================================
// Stream/Event Management
// =============================================================================
//
// Streams provide ordered execution queues. For CPU backend, operations are
// synchronous so streams are lightweight handles that track parent context.
// Events mark points in stream execution for synchronization and timing.

struct LuxStream {
    LuxGPU* gpu;
    bool valid;

    explicit LuxStream(LuxGPU* g) : gpu(g), valid(true) {}
};

struct LuxEvent {
    LuxGPU* gpu;
    bool recorded;
    std::chrono::steady_clock::time_point timestamp;

    explicit LuxEvent(LuxGPU* g) : gpu(g), recorded(false), timestamp() {}
};

LuxStream* lux_stream_create(LuxGPU* gpu) {
    if (!gpu) return nullptr;
    return new LuxStream(gpu);
}

void lux_stream_destroy(LuxStream* stream) {
    delete stream;
}

LuxError lux_stream_sync(LuxStream* stream) {
    if (!stream || !stream->valid) return LUX_ERROR_INVALID_ARGUMENT;
    // For CPU backend, all operations are synchronous - nothing to wait for
    // For GPU backends, this would dispatch to backend sync
    if (stream->gpu && stream->gpu->vtbl && stream->gpu->vtbl->sync) {
        return translate_backend_error(stream->gpu->vtbl->sync(stream->gpu->ctx));
    }
    return LUX_OK;
}

LuxEvent* lux_event_create(LuxGPU* gpu) {
    if (!gpu) return nullptr;
    return new LuxEvent(gpu);
}

void lux_event_destroy(LuxEvent* event) {
    delete event;
}

LuxError lux_event_record(LuxEvent* event, LuxStream* /*stream*/) {
    if (!event) return LUX_ERROR_INVALID_ARGUMENT;
    event->timestamp = std::chrono::steady_clock::now();
    event->recorded = true;
    return LUX_OK;
}

LuxError lux_event_wait(LuxEvent* event, LuxStream* /*stream*/) {
    if (!event || !event->recorded) return LUX_ERROR_INVALID_ARGUMENT;
    return LUX_OK;
}

float lux_event_elapsed(LuxEvent* start, LuxEvent* end) {
    if (!start || !end || !start->recorded || !end->recorded) return 0.0f;

    auto duration = end->timestamp - start->timestamp;
    // Return elapsed time in milliseconds
    return std::chrono::duration<float, std::milli>(duration).count();
}

// NTT Operations
LuxError lux_ntt_forward(LuxGPU* gpu, uint64_t* data, size_t n, uint64_t modulus) {
    if (!gpu || !gpu->vtbl || !data) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_ntt_forward) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_ntt_forward(gpu->ctx, data, n, modulus));
}

LuxError lux_ntt_inverse(LuxGPU* gpu, uint64_t* data, size_t n, uint64_t modulus) {
    if (!gpu || !gpu->vtbl || !data) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_ntt_inverse) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_ntt_inverse(gpu->ctx, data, n, modulus));
}

LuxError lux_ntt_batch(LuxGPU* gpu, uint64_t** polys, size_t count, size_t n, uint64_t modulus) {
    if (!gpu || !gpu->vtbl || !polys) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_ntt_forward) return LUX_ERROR_NOT_SUPPORTED;

    // Process each polynomial in sequence
    for (size_t i = 0; i < count; i++) {
        LuxBackendError err = gpu->vtbl->op_ntt_forward(gpu->ctx, polys[i], n, modulus);
        if (err != LUX_BACKEND_OK) return translate_backend_error(err);
    }
    return LUX_OK;
}

// =============================================================================
// Polynomial Arithmetic
// =============================================================================

LuxError lux_poly_mul(LuxGPU* gpu, const uint64_t* a, const uint64_t* b, uint64_t* result, size_t n, uint64_t modulus) {
    if (!gpu || !gpu->vtbl || !a || !b || !result) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_poly_mul) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_poly_mul(gpu->ctx, a, b, result, n, modulus));
}

// =============================================================================
// TFHE Operations
// =============================================================================

LuxError lux_tfhe_bootstrap(LuxGPU* gpu,
                            const uint64_t* lwe_in, uint64_t* lwe_out,
                            const uint64_t* bsk, const uint64_t* test_poly,
                            uint32_t n_lwe, uint32_t N, uint32_t k, uint32_t l,
                            uint32_t base_log, uint64_t q) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!lwe_in || !lwe_out || !bsk || !test_poly) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_tfhe_bootstrap) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_tfhe_bootstrap(gpu->ctx, lwe_in, lwe_out, bsk, test_poly, n_lwe, N, k, l, base_log, q));
}

LuxError lux_tfhe_keyswitch(LuxGPU* gpu,
                            const uint64_t* lwe_in, uint64_t* lwe_out,
                            const uint64_t* ksk,
                            uint32_t n_in, uint32_t n_out, uint32_t l, uint32_t base_log, uint64_t q) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!lwe_in || !lwe_out || !ksk) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_tfhe_keyswitch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_tfhe_keyswitch(gpu->ctx, lwe_in, lwe_out, ksk, n_in, n_out, l, base_log, q));
}

LuxError lux_blind_rotate(LuxGPU* gpu,
                          uint64_t* acc, const uint64_t* bsk, const uint64_t* lwe_a,
                          uint32_t n_lwe, uint32_t N, uint32_t k, uint32_t l,
                          uint32_t base_log, uint64_t q) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!acc || !bsk || !lwe_a) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_blind_rotate) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_blind_rotate(gpu->ctx, acc, bsk, lwe_a, n_lwe, N, k, l, base_log, q));
}

// =============================================================================
// FHE Helpers — pure inspectors / validators, no GPU dispatch. Mirror the
// validation logic in cpu_fhe_helpers.hpp so callers can pre-check inputs.
// =============================================================================

bool lux_fhe_is_valid_N(uint32_t N) {
    return N > 0u && N <= (1u << 20) && (N & (N - 1u)) == 0u;
}

bool lux_fhe_is_valid_gadget(uint32_t l, uint32_t base_log) {
    // R-3/R-4: tighten individual bounds to STRICT to match the canonical
    // validators (cpu_fhe_helpers.hpp::validate_pbs_params,
    // validate_keyswitch_params). They use `>= 64u`; mirror that here so a
    // probe via the public predicate reaches the same verdict as the engine.
    if (l == 0u || l >= 64u) return false;
    if (base_log == 0u || base_log >= 64u) return false;
    // R-6: STRICT (`>=`) on the product — gadget[l-1] = q >> (l * base_log)
    // collapses to zero on equality, so the bottom level encodes nothing
    // and the gadget reconstruction loses precision.
    if ((uint64_t)l * base_log >= 64u) return false;
    return true;
}

bool lux_fhe_is_valid_pbs(uint32_t n_lwe, uint32_t N, uint32_t k,
                          uint32_t l, uint32_t base_log, uint64_t q) {
    // Mirror the canonical lux::fhe::validate_pbs_params bounds (red-3 R-6):
    //   n_lwe ≤ 2^12, k ≤ 2^10, N power-of-two in [2, 2^15], l ≤ 8.
    if (q == 0) return false;
    if (k == 0u || k > (1u << 10)) return false;
    if (n_lwe > (1u << 12)) return false;
    if (!lux_fhe_is_valid_N(N) || N < 2 || N > (1u << 15)) return false;
    if (!lux_fhe_is_valid_gadget(l, base_log)) return false;
    if (l > 8u) return false;
    return true;
}

size_t lux_fhe_bsk_words(uint32_t n_lwe, uint32_t N, uint32_t k, uint32_t l) {
    if (k == 0u || l == 0u || !lux_fhe_is_valid_N(N)) return 0u;
    // n_lwe * (k+1) * l * (k+1) * N
    const size_t per_bit = (size_t)(k + 1u) * l * (size_t)(k + 1u) * N;
    if (n_lwe != 0 && per_bit > std::numeric_limits<size_t>::max() / n_lwe) return 0;
    return (size_t)n_lwe * per_bit;
}

size_t lux_fhe_ksk_words(uint32_t n_in, uint32_t n_out,
                          uint32_t l, uint32_t base_log) {
    if (!lux_fhe_is_valid_gadget(l, base_log)) return 0u;
    if (n_in == 0u) return 0u;
    return (size_t)n_in * l * (size_t)(n_out + 1u);
}

size_t lux_fhe_lwe_out_words(uint32_t N, uint32_t k) {
    if (k == 0u || !lux_fhe_is_valid_N(N)) return 0u;
    return (size_t)k * N + 1u;
}

size_t lux_fhe_acc_words(uint32_t N, uint32_t k) {
    if (k == 0u || !lux_fhe_is_valid_N(N)) return 0u;
    return (size_t)(k + 1u) * N;
}

uint32_t lux_fhe_suggest_base_log(uint32_t l, uint64_t q) {
    if (l == 0u || q == 0) return 0u;
    // log2(q) rounded down
    uint32_t log2q = 0;
    uint64_t v = q;
    while (v > 1u) { ++log2q; v >>= 1; }
    uint32_t bl = log2q / l;
    if (bl < 1u) bl = 1u;
    if (bl > 64u) bl = 64u;
    return bl;
}

int64_t lux_fhe_signed_decomp_digit(uint64_t value,
                                     uint32_t level, uint32_t base_log) {
    // R-6: STRICT bound. (level + 1) * base_log == 64 produces shift == 0
    // and base == 1ULL << 64 → UB shift-by-bit-count. Match the strict
    // gadget bound `>= 64u` used in the internal validator
    // (cpu_fhe_helpers.hpp:263, ::277, ::599) and lux_fhe_is_valid_gadget.
    if (base_log == 0u || base_log >= 64u) return 0;
    if (((uint64_t)(level + 1u)) * base_log >= 64u) return 0;
    const uint64_t base = 1ULL << base_log;
    const uint64_t half = base >> 1;
    const uint64_t mask = base - 1ULL;
    const uint32_t shift = 64u - (level + 1u) * base_log;
    const uint64_t digit = ((value >> shift) + half) & mask;
    return (int64_t)digit - (int64_t)half;
}

bool lux_fhe_signed_decomp_all(uint64_t value, uint32_t l, uint32_t base_log,
                                int64_t* out) {
    if (!out) return false;
    if (!lux_fhe_is_valid_gadget(l, base_log)) return false;
    lux::fhe::signed_decomp_all(value, l, base_log, out);
    return true;
}

uint32_t lux_fhe_compute_a_tilde(uint64_t a, uint32_t N, uint64_t q) {
    // Strict N validation: power-of-two ≤ 2^20. Without this the final
    // `% (2u * N)` is a uint32_t modulus that wraps to 0 once N >= 2^31,
    // turning the modulo into UB (mod-by-0). lux_fhe_is_valid_N rejects
    // N == 0 and any non-power-of-two too, so this is the only validator
    // we need at the entry.
    if (!lux_fhe_is_valid_N(N) || q == 0) return 0u;
    return (uint32_t)(((__uint128_t)a * 2u * N + (q >> 1)) / q) % (2u * N);
}

uint64_t lux_fhe_encode_message(uint64_t m, uint64_t modulus, uint64_t q) {
    if (q == 0u || modulus == 0u) return 0u;
    const uint64_t Delta = q / modulus;
    return (uint64_t)(((__uint128_t)Delta * (m % modulus)) % q);
}

uint64_t lux_fhe_decode_phase(uint64_t phase, uint64_t modulus, uint64_t q) {
    if (q == 0u || modulus == 0u) return 0u;
    const uint64_t Delta = q / modulus;
    if (Delta == 0u) return 0u;
    // Round to nearest multiple of Δ and reduce mod `modulus`.
    const __uint128_t snapped = ((__uint128_t)phase + (Delta >> 1)) / Delta;
    return (uint64_t)(snapped % (__uint128_t)modulus);
}

bool lux_fhe_test_poly_plateau(uint32_t N, uint64_t Delta, uint64_t* out) {
    if (!out || !lux_fhe_is_valid_N(N) || N < 4u) return false;
    const uint32_t lo = N / 4u;
    const uint32_t hi = (N * 3u) / 4u;
    for (uint32_t i = 0; i < N; ++i) out[i] = (i >= lo && i < hi) ? Delta : 0ULL;
    return true;
}

bool lux_fhe_test_poly_half(uint32_t N, uint64_t Delta, uint64_t* out) {
    if (!out || !lux_fhe_is_valid_N(N) || N < 2u) return false;
    const uint32_t half = N >> 1;
    for (uint32_t i = 0; i < N; ++i) out[i] = (i >= half) ? Delta : 0ULL;
    return true;
}

uint64_t lux_fhe_gadget_value(uint32_t level, uint32_t base_log, uint64_t q) {
    if (base_log == 0u || base_log > 63u) return 0u;
    const uint64_t shift = (uint64_t)(level + 1u) * base_log;
    if (shift >= 64u) return 0u;
    return q >> (uint32_t)shift;
}

uint64_t lux_fhe_gadget_reconstruct(const int64_t* digits, uint32_t l,
                                     uint32_t base_log, uint64_t q) {
    if (!digits || !lux_fhe_is_valid_gadget(l, base_log) || q == 0u) return 0u;
    uint64_t acc = 0u;
    for (uint32_t lvl = 0; lvl < l; ++lvl) {
        const uint64_t gadget = q >> ((lvl + 1u) * base_log);
        const int64_t d = digits[lvl];
        const uint64_t sign_mask = (uint64_t)0 - ((uint64_t)d >> 63);
        const uint64_t abs_d     = ((uint64_t)d + sign_mask) ^ sign_mask;
        const uint64_t prod      = lux::fhe::mod_mul_q(abs_d % q, gadget, q);
        const uint64_t prod_neg  = lux::fhe::mod_neg_q(prod, q);
        const uint64_t signed_prod = (sign_mask & prod_neg) | (~sign_mask & prod);
        acc = lux::fhe::mod_add_q(acc, signed_prod, q);
    }
    return acc;
}

size_t lux_fhe_decomp_words(uint32_t N, uint32_t k, uint32_t l) {
    if (k == 0u || l == 0u || !lux_fhe_is_valid_N(N)) return 0u;
    return (size_t)(k + 1u) * l * N;
}

bool lux_fhe_is_valid_keyswitch(uint32_t n_in, uint32_t n_out, uint32_t l,
                                 uint32_t base_log, uint64_t q) {
    if (q == 0u) return false;
    if (n_in == 0u || n_in > (1u << 16)) return false;
    if (n_out == 0u || n_out > (1u << 16)) return false;
    return lux_fhe_is_valid_gadget(l, base_log);
}

size_t lux_fhe_keyswitch_in_words(uint32_t n_in) {
    if (n_in == 0u || n_in > (1u << 16)) return 0u;
    return (size_t)n_in + 1u;
}

size_t lux_fhe_keyswitch_out_words(uint32_t n_out) {
    if (n_out == 0u || n_out > (1u << 16)) return 0u;
    return (size_t)n_out + 1u;
}

uint32_t lux_fhe_abi_revision(void) {
    return (uint32_t)LUX_GPU_BACKEND_ABI_VERSION;
}

// =============================================================================
// Crypto: Hash Functions
// =============================================================================

LuxError lux_poseidon2_hash(LuxGPU* gpu, const uint64_t* inputs, uint64_t* outputs, size_t rate, size_t num_hashes) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!inputs || !outputs) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_poseidon2_hash) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_poseidon2_hash(gpu->ctx, inputs, outputs, rate, num_hashes));
}

LuxError lux_blake3_hash(LuxGPU* gpu, const uint8_t* inputs, uint8_t* outputs, const size_t* input_lens, size_t num_hashes) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!inputs || !outputs || !input_lens) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_blake3_hash) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_blake3_hash(gpu->ctx, inputs, outputs, input_lens, num_hashes));
}

LuxError lux_gpu_keccak256_batch(LuxGPU* gpu, const uint8_t* inputs, uint8_t* outputs, const size_t* input_lens, size_t num_inputs) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!inputs || !outputs || !input_lens) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_keccak256_hash) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_keccak256_hash(gpu->ctx, inputs, outputs, input_lens, num_inputs));
}

LuxError lux_gpu_sha3_256_batch(LuxGPU* gpu, const uint8_t* inputs, uint8_t* outputs, const size_t* input_lens, size_t num_inputs) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!inputs || !outputs || !input_lens) return LUX_ERROR_INVALID_ARGUMENT;
    if (num_inputs == 0) return LUX_OK;
    if (!gpu->vtbl->op_sha3_256_hash) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_sha3_256_hash(gpu->ctx, inputs, outputs, input_lens, num_inputs));
}

LuxError lux_gpu_shake256_batch(LuxGPU* gpu, const uint8_t* inputs, uint8_t* outputs, const size_t* input_lens, const size_t* output_lens, size_t num_inputs) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!inputs || !outputs || !input_lens || !output_lens) return LUX_ERROR_INVALID_ARGUMENT;
    if (num_inputs == 0) return LUX_OK;
    if (!gpu->vtbl->op_shake256_hash) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_shake256_hash(gpu->ctx, inputs, outputs, input_lens, output_lens, num_inputs));
}

// gpu_cshake256_batch: NIST SP 800-185 §3.3 cSHAKE256.
// Brand-neutral surface (no lux_ prefix). Empty (N, S) degenerates to
// SHAKE256 per the spec — backend handles both cases via op_cshake256_hash.
LuxError gpu_cshake256_batch(LuxGPU* gpu,
                             const uint8_t* function_name, size_t function_name_len,
                             const uint8_t* customisation, size_t customisation_len,
                             const uint8_t* inputs, uint8_t* outputs,
                             const size_t* input_lens, const size_t* output_lens,
                             size_t num_inputs) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!inputs || !outputs || !input_lens || !output_lens) return LUX_ERROR_INVALID_ARGUMENT;
    if (function_name_len > 0 && !function_name) return LUX_ERROR_INVALID_ARGUMENT;
    if (customisation_len > 0 && !customisation) return LUX_ERROR_INVALID_ARGUMENT;
    if (num_inputs == 0) return LUX_OK;
    if (!gpu->vtbl->op_cshake256_hash) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_cshake256_hash(
        gpu->ctx,
        function_name, function_name_len,
        customisation, customisation_len,
        inputs, outputs,
        input_lens, output_lens,
        num_inputs));
}

// =============================================================================
// Crypto: secp256k1 ECDSA Recovery (Ethereum ecrecover)
// =============================================================================

LuxError lux_gpu_ecrecover_batch(LuxGPU* gpu, const LuxEcrecoverInput* signatures, LuxEcrecoverOutput* addresses, size_t num_signatures) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!signatures || !addresses) return LUX_ERROR_INVALID_ARGUMENT;
    if (num_signatures == 0) return LUX_OK;
    if (!gpu->vtbl->op_ecrecover_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_ecrecover_batch(gpu->ctx, signatures, addresses, num_signatures));
}

// =============================================================================
// Crypto: Post-quantum signatures (FIPS 203/204/205) and threshold signers.
//
// Each wrapper follows the ecrecover_batch shape: validate, short-circuit on
// count==0, dispatch through the backend vtbl. NOT_SUPPORTED bubbles up
// honestly when the active plugin does not wire the slot.
// =============================================================================

LuxError lux_gpu_mldsa_verify_batch(LuxGPU* gpu,
                                    const uint8_t* const* pubkeys,
                                    const uint8_t* const* messages,
                                    const uint8_t* const* signatures,
                                    bool* results,
                                    size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!pubkeys || !messages || !signatures || !results) return LUX_ERROR_INVALID_ARGUMENT;
    if (count == 0) return LUX_OK;
    if (!gpu->vtbl->op_mldsa_verify_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_mldsa_verify_batch(
        gpu->ctx, pubkeys, messages, signatures, results, count));
}

LuxError lux_gpu_mlkem_decapsulate_batch(LuxGPU* gpu,
                                         const uint8_t* const* secret_keys,
                                         const uint8_t* const* ciphertexts,
                                         uint8_t** shared_secrets,
                                         size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!secret_keys || !ciphertexts || !shared_secrets) return LUX_ERROR_INVALID_ARGUMENT;
    if (count == 0) return LUX_OK;
    if (!gpu->vtbl->op_mlkem_decapsulate_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_mlkem_decapsulate_batch(
        gpu->ctx, secret_keys, ciphertexts, shared_secrets, count));
}

LuxError lux_gpu_slhdsa_verify_batch(LuxGPU* gpu,
                                     const uint8_t* const* pubkeys,
                                     const uint8_t* const* messages,
                                     const uint8_t* const* signatures,
                                     bool* results,
                                     size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!pubkeys || !messages || !signatures || !results) return LUX_ERROR_INVALID_ARGUMENT;
    if (count == 0) return LUX_OK;
    if (!gpu->vtbl->op_slhdsa_verify_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_slhdsa_verify_batch(
        gpu->ctx, pubkeys, messages, signatures, results, count));
}

LuxError lux_gpu_ringtail_partial_sign_batch(LuxGPU* gpu,
                                             const uint8_t* const* shares,
                                             const uint8_t* const* messages,
                                             uint8_t** partial_sigs,
                                             size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!shares || !messages || !partial_sigs) return LUX_ERROR_INVALID_ARGUMENT;
    if (count == 0) return LUX_OK;
    if (!gpu->vtbl->op_ringtail_partial_sign_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_ringtail_partial_sign_batch(
        gpu->ctx, shares, messages, partial_sigs, count));
}

LuxError lux_gpu_ringtail_combine_batch(LuxGPU* gpu,
                                        const uint8_t* const* partial_sigs,
                                        const int32_t* lagrange_coeffs,
                                        uint8_t** combined_sigs,
                                        size_t threshold,
                                        size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!partial_sigs || !lagrange_coeffs || !combined_sigs) return LUX_ERROR_INVALID_ARGUMENT;
    if (threshold == 0 || count == 0) return LUX_OK;
    if (!gpu->vtbl->op_ringtail_combine_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_ringtail_combine_batch(
        gpu->ctx, partial_sigs, lagrange_coeffs, combined_sigs, threshold, count));
}

LuxError lux_gpu_frost_partial_verify_batch(LuxGPU* gpu,
                                            const uint8_t* const* commitments,
                                            const uint8_t* const* signatures,
                                            const uint8_t* const* pubkeys,
                                            const uint8_t* const* challenges,
                                            bool* results,
                                            size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!commitments || !signatures || !pubkeys || !challenges || !results) return LUX_ERROR_INVALID_ARGUMENT;
    if (count == 0) return LUX_OK;
    if (!gpu->vtbl->op_frost_partial_verify_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_frost_partial_verify_batch(
        gpu->ctx, commitments, signatures, pubkeys, challenges, results, count));
}

LuxError lux_gpu_cggmp21_partial_sign_batch(LuxGPU* gpu,
                                            const uint8_t* const* inputs,
                                            const uint8_t* r_x,
                                            uint8_t** partial_sigs,
                                            size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!inputs || !r_x || !partial_sigs) return LUX_ERROR_INVALID_ARGUMENT;
    if (count == 0) return LUX_OK;
    if (!gpu->vtbl->op_cggmp21_partial_sign_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_cggmp21_partial_sign_batch(
        gpu->ctx, inputs, r_x, partial_sigs, count));
}

LuxError lux_gpu_ed25519_verify_batch(LuxGPU* gpu,
                                      const uint8_t* const* pubkeys,
                                      const uint8_t* const* messages,
                                      const uint8_t* const* signatures,
                                      bool* results,
                                      size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!pubkeys || !messages || !signatures || !results) return LUX_ERROR_INVALID_ARGUMENT;
    if (count == 0) return LUX_OK;
    if (!gpu->vtbl->op_ed25519_verify_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_ed25519_verify_batch(
        gpu->ctx, pubkeys, messages, signatures, results, count));
}

LuxError lux_gpu_sr25519_verify_batch(LuxGPU* gpu,
                                      const uint8_t* const* pubkeys,
                                      const uint8_t* const* messages,
                                      const uint8_t* const* signatures,
                                      bool* results,
                                      size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!pubkeys || !messages || !signatures || !results) return LUX_ERROR_INVALID_ARGUMENT;
    if (count == 0) return LUX_OK;
    if (!gpu->vtbl->op_sr25519_verify_batch) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_sr25519_verify_batch(
        gpu->ctx, pubkeys, messages, signatures, results, count));
}

// =============================================================================
// Crypto: MSM
// =============================================================================

LuxError lux_msm(LuxGPU* gpu, const void* scalars, const void* points, void* result, size_t count, LuxCurve curve) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!scalars || !points || !result) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_msm) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_msm(gpu->ctx, scalars, points, result, count, static_cast<int>(curve)));
}

// =============================================================================
// Crypto: BLS12-381 Curve
// =============================================================================

LuxError lux_bls12_381_add(LuxGPU* gpu, const void* a, const void* b, void* out, size_t count, bool is_g2) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!a || !b || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_add) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_bls12_381_add(gpu->ctx, a, b, out, count, is_g2));
}

LuxError lux_bls12_381_mul(LuxGPU* gpu, const void* points, const void* scalars, void* out, size_t count, bool is_g2) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!points || !scalars || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_mul) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_bls12_381_mul(gpu->ctx, points, scalars, out, count, is_g2));
}

LuxError lux_bls12_381_pairing(LuxGPU* gpu, const void* g1_points, const void* g2_points, void* out, size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!g1_points || !g2_points || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_pairing) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_bls12_381_pairing(gpu->ctx, g1_points, g2_points, out, count));
}

// =============================================================================
// Crypto: BN254 Curve
// =============================================================================

LuxError lux_bn254_add(LuxGPU* gpu, const void* a, const void* b, void* out, size_t count, bool is_g2) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!a || !b || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bn254_add) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_bn254_add(gpu->ctx, a, b, out, count, is_g2));
}

LuxError lux_bn254_mul(LuxGPU* gpu, const void* points, const void* scalars, void* out, size_t count, bool is_g2) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!points || !scalars || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bn254_mul) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_bn254_mul(gpu->ctx, points, scalars, out, count, is_g2));
}

// =============================================================================
// BN254 pairing + MODEXP — public C API
//
// Both ops route through the vtbl when the backend specializes the slot.
// When the slot is NULL (every plugin today), the public API falls back to
// the canonical CPU c-abi (lux_crypto bn254/modexp) so callers always get a
// correct, consensus-safe answer. This was added in ABI v6 alongside the
// cevm precompile wrappers at addresses 0x05 (MODEXP) and 0x08 (BN256_PAIRING).
// =============================================================================

// Forward decls for the canonical c-abi (libbn254.a + libmodexp.a, linked via
// LUX_GPU_LINK_CRYPTO). Symbols are stable extern "C".
extern "C" int bn254_pairing(const uint8_t* pairs, size_t n_pairs, uint8_t out[32]);
extern "C" int modexp(const uint8_t* base, size_t base_len,
                      const uint8_t* exp,  size_t exp_len,
                      const uint8_t* mod,  size_t mod_len,
                      uint8_t* out);

LuxError lux_bn254_pairing(LuxGPU* gpu, const void* pairs, uint8_t out_result[32], size_t count) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!out_result) return LUX_ERROR_INVALID_ARGUMENT;
    if (count > 0 && !pairs) return LUX_ERROR_INVALID_ARGUMENT;
    if (gpu->vtbl->op_bn254_pairing) {
        // Backend dispatch. NOT_SUPPORTED falls back to the canonical CPU
        // oracle — this is how a backend signals "I can't handle this call
        // shape" (e.g. n_pairs > LUX_BN254_MAX_PAIRS_PER_BATCH, or Apple's
        // MTLCompilerService refuses the heavy Fp12 PSO). Every legal
        // EIP-197 input therefore produces the same 32-byte answer
        // regardless of LUX_GPU_BACKEND — consensus-safe by construction.
        // INVALID_ARGUMENT remains a real "input violates contract" signal
        // and propagates to the caller.
        const LuxBackendError be = gpu->vtbl->op_bn254_pairing(gpu->ctx, pairs, out_result, count);
        if (be == LUX_BACKEND_ERROR_NOT_SUPPORTED) {
            const int rc = ::bn254_pairing(static_cast<const uint8_t*>(pairs), count, out_result);
            return (rc == 0) ? LUX_OK : LUX_ERROR_INVALID_ARGUMENT;
        }
        return translate_backend_error(be);
    }
    // CPU fallback via canonical c-abi.
    const int rc = ::bn254_pairing(static_cast<const uint8_t*>(pairs), count, out_result);
    return (rc == 0) ? LUX_OK : LUX_ERROR_INVALID_ARGUMENT;
}

LuxError lux_modexp(LuxGPU* gpu,
                    const uint8_t* base, size_t base_len,
                    const uint8_t* exp,  size_t exp_len,
                    const uint8_t* mod,  size_t mod_len,
                    uint8_t* out) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (mod_len > 0 && !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (gpu->vtbl->op_modexp) {
        return translate_backend_error(gpu->vtbl->op_modexp(gpu->ctx,
            base, base_len, exp, exp_len, mod, mod_len, out));
    }
    const int rc = ::modexp(base, base_len, exp, exp_len, mod, mod_len, out);
    return (rc == 0) ? LUX_OK : LUX_ERROR_INVALID_ARGUMENT;
}

// =============================================================================
// ABI v7 additions — BLS12-381 EIP-2537 + KZG EIP-4844 + DEX CLOB matcher
// =============================================================================
//
// Each public lux_* function dispatches to its op_* vtbl slot when
// specialised. The CPU vtbl (cpu_backend.cpp) provides every slot —
// delegating to the canonical c-abi in luxcpp/crypto/{bls,kzg} where one
// exists. op_dex_match_clob has no CPU c-abi today, so cpu_op_dex_match_clob
// returns NOT_SUPPORTED and the cevm wrapper falls back to dex_match_cpu.
//
// Wrong-shape input checks live at the public-API boundary so the vtbl
// path never sees nullptr — backend plugins can assume buffers are valid.

LuxError lux_bls12_381_g1add_eip2537(LuxGPU* gpu,
                                     const uint8_t in[256], uint8_t out[128]) {
    if (!gpu || !gpu->vtbl || !in || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_g1add_eip2537) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_bls12_381_g1add_eip2537(gpu->ctx, in, out));
}

LuxError lux_bls12_381_g1msm_eip2537(LuxGPU* gpu,
                                     const uint8_t* in, size_t in_len, uint8_t out[128]) {
    if (!gpu || !gpu->vtbl || !in || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_g1msm_eip2537) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_bls12_381_g1msm_eip2537(gpu->ctx, in, in_len, out));
}

LuxError lux_bls12_381_g2add_eip2537(LuxGPU* gpu,
                                     const uint8_t in[512], uint8_t out[256]) {
    if (!gpu || !gpu->vtbl || !in || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_g2add_eip2537) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_bls12_381_g2add_eip2537(gpu->ctx, in, out));
}

LuxError lux_bls12_381_g2msm_eip2537(LuxGPU* gpu,
                                     const uint8_t* in, size_t in_len, uint8_t out[256]) {
    if (!gpu || !gpu->vtbl || !in || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_g2msm_eip2537) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_bls12_381_g2msm_eip2537(gpu->ctx, in, in_len, out));
}

LuxError lux_bls12_381_pairing_eip2537(LuxGPU* gpu,
                                       const uint8_t* in, size_t in_len, uint8_t out[32]) {
    if (!gpu || !gpu->vtbl || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (in_len > 0 && !in) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_pairing_eip2537) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_bls12_381_pairing_eip2537(gpu->ctx, in, in_len, out));
}

LuxError lux_bls12_381_map_fp_to_g1_eip2537(LuxGPU* gpu,
                                            const uint8_t in[64], uint8_t out[128]) {
    if (!gpu || !gpu->vtbl || !in || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_map_fp_to_g1_eip2537) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_bls12_381_map_fp_to_g1_eip2537(gpu->ctx, in, out));
}

LuxError lux_bls12_381_map_fp2_to_g2_eip2537(LuxGPU* gpu,
                                             const uint8_t in[128], uint8_t out[256]) {
    if (!gpu || !gpu->vtbl || !in || !out) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_bls12_381_map_fp2_to_g2_eip2537) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_bls12_381_map_fp2_to_g2_eip2537(gpu->ctx, in, out));
}

LuxError lux_kzg_verify_eip4844(LuxGPU* gpu,
                                const uint8_t commit[48], const uint8_t z[32],
                                const uint8_t y[32],      const uint8_t proof[48],
                                bool* out_valid) {
    if (!gpu || !gpu->vtbl || !commit || !z || !y || !proof || !out_valid)
        return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_kzg_verify_eip4844) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_kzg_verify_eip4844(gpu->ctx, commit, z, y, proof, out_valid));
}

LuxError lux_dex_match_clob(LuxGPU* gpu,
                            const uint8_t* in, size_t in_len,
                            uint8_t* out, size_t out_cap, size_t* out_len) {
    if (!gpu || !gpu->vtbl || !out_len) return LUX_ERROR_INVALID_ARGUMENT;
    if (in_len > 0 && !in) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_dex_match_clob) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(
        gpu->vtbl->op_dex_match_clob(gpu->ctx, in, in_len, out, out_cap, out_len));
}

// =============================================================================
// Crypto: KZG Polynomial Commitments
// =============================================================================

LuxError lux_kzg_commit(LuxGPU* gpu, const void* coeffs, const void* srs, void* commitment, size_t degree, LuxCurve curve) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!coeffs || !srs || !commitment) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_kzg_commit) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_kzg_commit(gpu->ctx, coeffs, srs, commitment, degree, static_cast<int>(curve)));
}

LuxError lux_kzg_open(LuxGPU* gpu, const void* coeffs, const void* srs, const void* point, void* proof, size_t degree, LuxCurve curve) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!coeffs || !srs || !point || !proof) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_kzg_open) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_kzg_open(gpu->ctx, coeffs, srs, point, proof, degree, static_cast<int>(curve)));
}

LuxError lux_kzg_verify(LuxGPU* gpu, const void* commitment, const void* proof, const void* point, const void* value, const void* srs_g2, bool* result, LuxCurve curve) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!commitment || !proof || !point || !value || !srs_g2 || !result) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_kzg_verify) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_kzg_verify(gpu->ctx, commitment, proof, point, value, srs_g2, result, static_cast<int>(curve)));
}

// =============================================================================
// BLS Signature Operations
// =============================================================================
//
// BLS signatures use BLS12-381 curve with:
// - G1: 48-byte compressed points (public keys)
// - G2: 96-byte compressed points (signatures)
// - Verification: e(pubkey, H(msg)) == e(G1_generator, sig)
//
// These functions require the backend to support BLS12-381 pairing operations.
// Without backend support, they return LUX_ERROR_NOT_SUPPORTED.

// BLS12-381 constants
static constexpr size_t BLS_G1_COMPRESSED_SIZE = 48;
static constexpr size_t BLS_G2_COMPRESSED_SIZE = 96;
static constexpr size_t BLS_G1_UNCOMPRESSED_SIZE = 96;
static constexpr size_t BLS_G2_UNCOMPRESSED_SIZE = 192;

LuxError lux_bls_verify(LuxGPU* gpu,
                        const uint8_t* sig, size_t sig_len,
                        const uint8_t* msg, size_t msg_len,
                        const uint8_t* pubkey, size_t pubkey_len,
                        bool* result) {
    // Validate inputs
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!sig || !msg || !pubkey || !result) return LUX_ERROR_INVALID_ARGUMENT;
    if (sig_len < 48 || pubkey_len < BLS_G1_UNCOMPRESSED_SIZE || msg_len == 0)
        return LUX_ERROR_INVALID_ARGUMENT;

    // Check backend supports required operations
    if (!gpu->vtbl->op_bls12_381_pairing) {
        gpu->set_error("BLS verify requires BLS12-381 pairing support");
        return LUX_ERROR_NOT_SUPPORTED;
    }

    // Validate point sizes
    // Accept both compressed (48/96) and uncompressed (96/192) formats
    bool pubkey_compressed = (pubkey_len == BLS_G1_COMPRESSED_SIZE);
    bool sig_compressed = (sig_len == BLS_G2_COMPRESSED_SIZE);

    if (!pubkey_compressed && pubkey_len != BLS_G1_UNCOMPRESSED_SIZE) {
        gpu->set_error("Invalid public key size: expected 48 or 96 bytes");
        return LUX_ERROR_INVALID_ARGUMENT;
    }
    if (!sig_compressed && sig_len != BLS_G2_UNCOMPRESSED_SIZE) {
        gpu->set_error("Invalid signature size: expected 96 or 192 bytes");
        return LUX_ERROR_INVALID_ARGUMENT;
    }

    // BLS verification requires hash-to-curve (H(msg) -> G2) and pairing check
    // Full implementation requires:
    // 1. Decompress pubkey to G1 point
    // 2. Hash message to G2 point (hash_to_curve per RFC 9380)
    // 3. Decompress sig to G2 point
    // 4. Verify: e(pubkey, H(msg)) == e(G1_generator, sig)
    //
    // The backend's pairing operation handles the pairing math.
    // Hash-to-curve (RFC 9380) requires field arithmetic that is intentionally
    // not part of the GPU vtbl — host code must integrate a CPU-side crypto
    // library (blst, supranational, etc.) and only call into the GPU for the
    // pairing step. Surface NOT_SUPPORTED so callers know to do this.

    gpu->set_error("BLS verify requires hash-to-curve; integrate blst or similar");
    return LUX_ERROR_NOT_SUPPORTED;
}

LuxError lux_bls_verify_batch(LuxGPU* gpu,
                              const uint8_t* const* sigs, const size_t* sig_lens,
                              const uint8_t* const* msgs, const size_t* msg_lens,
                              const uint8_t* const* pubkeys, const size_t* pubkey_lens,
                              int count, bool* results) {
    // Validate inputs
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!sigs || !sig_lens || !msgs || !msg_lens) return LUX_ERROR_INVALID_ARGUMENT;
    if (!pubkeys || !pubkey_lens || !results) return LUX_ERROR_INVALID_ARGUMENT;
    if (count <= 0) return LUX_ERROR_INVALID_ARGUMENT;

    // Check backend supports required operations
    if (!gpu->vtbl->op_bls12_381_pairing) {
        gpu->set_error("BLS batch verify requires BLS12-381 pairing support");
        return LUX_ERROR_NOT_SUPPORTED;
    }

    // Batch verification uses randomized linear combination for efficiency:
    // Instead of n independent pairing checks, verify:
    // e(sum(r_i * pubkey_i), H(msg_i)) == e(G1, sum(r_i * sig_i))
    // where r_i are random scalars.
    //
    // This requires the same primitives as single verify plus:
    // - Scalar multiplication on G1 and G2
    // - Point addition on G1 and G2
    //
    // For now, fall back to sequential verification.
    for (int i = 0; i < count; i++) {
        LuxError err = lux_bls_verify(gpu, sigs[i], sig_lens[i],
                                       msgs[i], msg_lens[i],
                                       pubkeys[i], pubkey_lens[i],
                                       &results[i]);
        if (err != LUX_OK && err != LUX_ERROR_NOT_SUPPORTED) {
            return err;
        }
        // If single verify is not supported, all results are indeterminate
        if (err == LUX_ERROR_NOT_SUPPORTED) {
            return err;
        }
    }
    return LUX_OK;
}

LuxError lux_bls_aggregate(LuxGPU* gpu,
                           const uint8_t* const* sigs, const size_t* sig_lens,
                           int count, uint8_t* out, size_t* out_len) {
    // Validate inputs
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!sigs || !sig_lens || !out || !out_len) return LUX_ERROR_INVALID_ARGUMENT;
    if (count <= 0) return LUX_ERROR_INVALID_ARGUMENT;

    // Check backend supports required operations
    if (!gpu->vtbl->op_bls12_381_add) {
        gpu->set_error("BLS aggregate requires BLS12-381 point addition");
        return LUX_ERROR_NOT_SUPPORTED;
    }

    // Validate all signatures have consistent size
    size_t first_len = sig_lens[0];
    bool compressed = (first_len == BLS_G2_COMPRESSED_SIZE);
    if (!compressed && first_len != BLS_G2_UNCOMPRESSED_SIZE) {
        gpu->set_error("Invalid signature size");
        return LUX_ERROR_INVALID_ARGUMENT;
    }

    for (int i = 1; i < count; i++) {
        if (sig_lens[i] != first_len) {
            gpu->set_error("All signatures must have same size for aggregation");
            return LUX_ERROR_INVALID_ARGUMENT;
        }
    }

    // Aggregation: agg_sig = sig_1 + sig_2 + ... + sig_n (G2 point addition)
    // For compressed points, we need to decompress, add, recompress.
    // The backend add operation works on uncompressed points.

    if (compressed) {
        // Compressed BLS aggregation requires a G2 decompression routine that
        // is not part of the backend vtbl. Callers must pass uncompressed G2
        // points; the gateway-side librelic/blst can decompress before calling.
        gpu->set_error("Compressed signature aggregation requires point decompression");
        return LUX_ERROR_NOT_SUPPORTED;
    }

    // Uncompressed format: direct G2 addition
    // Allocate working buffer for accumulator
    std::vector<uint8_t> acc(BLS_G2_UNCOMPRESSED_SIZE);
    std::memcpy(acc.data(), sigs[0], BLS_G2_UNCOMPRESSED_SIZE);

    for (int i = 1; i < count; i++) {
        std::vector<uint8_t> result(BLS_G2_UNCOMPRESSED_SIZE);
        LuxBackendError err = gpu->vtbl->op_bls12_381_add(
            gpu->ctx,
            acc.data(),      // a
            sigs[i],         // b
            result.data(),   // out
            1,               // count
            true             // is_g2
        );
        if (err != LUX_BACKEND_OK) {
            gpu->set_error("G2 point addition failed during aggregation");
            return translate_backend_error(err);
        }
        acc = std::move(result);
    }

    // Copy result
    if (*out_len < BLS_G2_UNCOMPRESSED_SIZE) {
        gpu->set_error("Output buffer too small");
        return LUX_ERROR_INVALID_ARGUMENT;
    }
    std::memcpy(out, acc.data(), BLS_G2_UNCOMPRESSED_SIZE);
    *out_len = BLS_G2_UNCOMPRESSED_SIZE;

    return LUX_OK;
}

// =============================================================================
// ML steel primitives (ABI v10): GEMM / FlashAttention / Conv2D
// =============================================================================
//
// Same dispatch shape as gpu_cshake256_batch: validate, short-circuit on
// zero work, return NOT_SUPPORTED when the slot is unwired, otherwise
// translate the backend error code. Buffers are host pointers — the
// backend stages H2D/D2H itself (mirror of op_modexp / op_tfhe_*).

// Overflow guard: returns true iff a * b would not fit in size_t.
static inline bool gpu_steel_mul_overflows(size_t a, size_t b) {
    if (a == 0 || b == 0) return false;
    return a > (std::numeric_limits<size_t>::max() / b);
}

LuxError gpu_gemm(LuxGPU* gpu,
                  const float* a, const float* b, float* c,
                  float alpha, float beta,
                  uint32_t M, uint32_t N, uint32_t K) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!a || !b || !c) return LUX_ERROR_INVALID_ARGUMENT;
    if (M == 0 || N == 0 || K == 0) return LUX_OK;
    // Each of the three buffers must fit in size_t element-count terms.
    if (gpu_steel_mul_overflows((size_t)M, (size_t)K)) return LUX_ERROR_INVALID_ARGUMENT;
    if (gpu_steel_mul_overflows((size_t)K, (size_t)N)) return LUX_ERROR_INVALID_ARGUMENT;
    if (gpu_steel_mul_overflows((size_t)M, (size_t)N)) return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_gemm) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_gemm(
        gpu->ctx, a, b, c, alpha, beta, M, N, K));
}

LuxError gpu_attention(LuxGPU* gpu,
                       const float* q, const float* k, const float* v,
                       float* output, float* lse,
                       float scale,
                       uint32_t batch_size, uint32_t num_heads,
                       uint32_t seq_len, uint32_t head_dim,
                       bool is_causal) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!q || !k || !v || !output) return LUX_ERROR_INVALID_ARGUMENT;
    // lse is optional — caller passes NULL when not training.
    if (batch_size == 0 || num_heads == 0 || seq_len == 0 || head_dim == 0)
        return LUX_OK;
    // [B, H, S, D] must fit in size_t.
    size_t bh = (size_t)batch_size * (size_t)num_heads;
    if (gpu_steel_mul_overflows((size_t)batch_size, (size_t)num_heads))
        return LUX_ERROR_INVALID_ARGUMENT;
    if (gpu_steel_mul_overflows(bh, (size_t)seq_len)) return LUX_ERROR_INVALID_ARGUMENT;
    if (gpu_steel_mul_overflows(bh * (size_t)seq_len, (size_t)head_dim))
        return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_attention) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_attention(
        gpu->ctx, q, k, v, output, lse, scale,
        batch_size, num_heads, seq_len, head_dim, is_causal));
}

LuxError gpu_conv2d(LuxGPU* gpu,
                    const float* input, const float* weight, const float* bias,
                    float* output,
                    uint32_t batch_size,
                    uint32_t in_channels, uint32_t out_channels,
                    uint32_t in_height, uint32_t in_width,
                    uint32_t kernel_h, uint32_t kernel_w,
                    uint32_t stride_h, uint32_t stride_w,
                    uint32_t pad_h, uint32_t pad_w,
                    uint32_t dilation_h, uint32_t dilation_w) {
    if (!gpu || !gpu->vtbl) return LUX_ERROR_INVALID_ARGUMENT;
    if (!input || !weight || !output) return LUX_ERROR_INVALID_ARGUMENT;
    // bias is optional (may be NULL).
    if (batch_size == 0 || in_channels == 0 || out_channels == 0 ||
        in_height == 0 || in_width == 0 ||
        kernel_h == 0 || kernel_w == 0 ||
        stride_h == 0 || stride_w == 0 ||
        dilation_h == 0 || dilation_w == 0) {
        return LUX_ERROR_INVALID_ARGUMENT;
    }
    // Per-launcher output-shape contract: the lux_cuda_steel_conv2d_tiled
    // host launcher recomputes out_h / out_w from the same formula, so we
    // only need to bound-check the input dims here.
    size_t in_spatial = (size_t)in_height * (size_t)in_width;
    if (gpu_steel_mul_overflows((size_t)in_height, (size_t)in_width))
        return LUX_ERROR_INVALID_ARGUMENT;
    if (gpu_steel_mul_overflows((size_t)in_channels, in_spatial))
        return LUX_ERROR_INVALID_ARGUMENT;
    if (gpu_steel_mul_overflows((size_t)batch_size,
                                 (size_t)in_channels * in_spatial))
        return LUX_ERROR_INVALID_ARGUMENT;
    if (!gpu->vtbl->op_conv) return LUX_ERROR_NOT_SUPPORTED;
    return translate_backend_error(gpu->vtbl->op_conv(
        gpu->ctx, input, weight, bias, output,
        batch_size,
        in_channels, out_channels,
        in_height, in_width,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w));
}

} // extern "C"
