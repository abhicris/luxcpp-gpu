// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Lux GPU ZK Surface — batched zero-knowledge verification primitives.
//
// Public C ABI for GPU-accelerated ZK proof verification. Today the
// implementation is a host-side blst-backed Groth16 verifier with the
// batching shape required by the CUDA / Metal MSM path; future revisions
// will gain a GPU dispatch behind the same interface without breaking
// existing consumers.
//
// The contract is:
//   - All inputs are wire-format bytes (no internal blst types leak).
//   - Batch results are per-proof (results[i] true iff proof i verifies).
//   - The function only fails (returns non-OK) on argument errors; a
//     single bad proof returns LUX_OK with results[i]=false.
//
// vs <lux/gpu.h>:
//   * <lux/gpu.h> exposes per-pairing primitives (op_bls12_381_pairing,
//     kzg_verify, ...). Useful when assembling a custom proof system.
//   * <lux/gpu/zk.h> exposes "whole proof systems" (Groth16, ...). A
//     caller doing standard SNARK verification stays at this level and
//     gets the batching wins automatically.

#ifndef LUX_GPU_ZK_H
#define LUX_GPU_ZK_H

#include "../gpu.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Version
//
// LUX_GPU_ZK_ABI_VERSION bumps on any breaking change to this header. The
// public LUX_GPU_VERSION_* macros in <lux/gpu.h> cover the library as a
// whole; this constant lets a consumer that only links the ZK surface
// version-gate independently.
// =============================================================================

#define LUX_GPU_ZK_ABI_VERSION 1

// =============================================================================
// Context
//
// LuxZKContext is an opaque handle that holds the chosen backend +
// scratch state shared across calls. Today it wraps a LuxGPU* (the same
// dispatch the public C API uses); the indirection exists so a future
// GPU MSM optimization can attach per-batch device state without
// changing call sites.
// =============================================================================

typedef struct LuxZKContext LuxZKContext;

// Create a ZK context using the auto-selected backend (LUX_BACKEND_AUTO).
LuxZKContext* lux_zk_create(void);

// Create a ZK context bound to the given LuxGPU. The context borrows the
// LuxGPU; the caller retains ownership.
LuxZKContext* lux_zk_create_with_gpu(LuxGPU* gpu);

// Destroy a context. Safe with NULL.
void lux_zk_destroy(LuxZKContext* ctx);

// Return the active backend for diagnostics.
LuxBackend lux_zk_backend(const LuxZKContext* ctx);

// Return the active backend name for diagnostics.
const char* lux_zk_backend_name(const LuxZKContext* ctx);

// =============================================================================
// Groth16 batch verify (BLS12-381)
//
// Each proof is 192 bytes (compressed encoding):
//   proof[0..48]    : A   (compressed G1)
//   proof[48..144]  : B   (compressed G2)
//   proof[144..192] : C   (compressed G1)
//
// vk_bytes is the serialized verifying key, packed as:
//   alpha_g1   [48]    compressed G1
//   beta_g2    [96]    compressed G2
//   gamma_g2   [96]    compressed G2
//   delta_g2   [96]    compressed G2
//   ic_count   [4]     uint32 little-endian, total IC point count
//   ic[0..n]   [48*n]  compressed G1 each
//
// Total vk_len = 48 + 96 + 96 + 96 + 4 + 48*ic_count.
//
// public_inputs_per_proof[i] is a flat byte buffer of pi_count*32 scalars,
// each a 32-byte big-endian BLS12-381 scalar (< field order). The caller
// MUST size each buffer so that pi_count == ic_count - 1 (one IC point
// is the constant term IC[0]).
//
// results[i] is set to true iff proof i passes the Groth16 pairing
// equation against the supplied vk. Returns LUX_OK if the batch was
// dispatched (per-proof acceptance is in `results`). Returns
// LUX_ERROR_INVALID_ARGUMENT on null pointers, malformed vk_bytes,
// or per-proof public-input length not matching ic_count-1.
//
// GPU path: the win is batching the constant-cost portion
// (e(α,β)·e(C,δ)·e(L,γ)) across all proofs (only e(A_i, B_i) is
// proof-specific). On CUDA / Metal with batched MSM this is ~5-10×
// over per-proof verify. Today this runs host-side via blst with the
// VK pre-decoded once per batch; the future GPU MSM path lands behind
// this interface without changing callers.
LuxError lux_zk_groth16_verify_batch(
    LuxZKContext* ctx,
    const uint8_t* const* proofs,             // n × 192 bytes
    const uint8_t* vk_bytes, size_t vk_len,
    const uint8_t* const* public_inputs_per_proof,
    const size_t* public_input_byte_lens,     // n × (pi_count * 32)
    size_t n_proofs,
    bool* results);

// Single-proof convenience wrapper. Same arguments as the batch form with
// n_proofs=1; returns LUX_OK with *result set to the verdict.
LuxError lux_zk_groth16_verify(
    LuxZKContext* ctx,
    const uint8_t proof[192],
    const uint8_t* vk_bytes, size_t vk_len,
    const uint8_t* public_inputs, size_t public_inputs_len,
    bool* result);

#ifdef __cplusplus
}
#endif

#endif // LUX_GPU_ZK_H
