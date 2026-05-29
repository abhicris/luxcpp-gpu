// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Lux GPU HQC Kernels — Public C API
//
// HQC (Hamming Quasi-Cyclic) is the NIST PQC Round-4 selected code-based
// KEM (NIST IR 8528, March 2025). Family-disjoint from ML-KEM: a
// structural break against MLWE does NOT compromise HQC, and vice-versa.
//
// This header exposes the canonical kernels used by every backend
// (CPU/Metal/CUDA/WebGPU). The CPU implementation in src/hqc_*.cpp is
// the byte-equal oracle against PQClean's HQC reference under
// crypto_kem/hqc-{128,192,256}/clean/. GPU backends implement the same
// kernels in their native shading language; cross-backend results MUST
// match byte-for-byte.
//
// Design contract
// ----------------
// Every entry point is:
//   * Constant-time. No data-dependent branches on secret material.
//   * Byte-equal to PQClean reference. Validators on chain reach
//     consensus on ciphertext bytes, so any divergence is a consensus
//     fork.
//   * Batch-friendly. The KEM operations accept N inputs in one call
//     to amortise device dispatch and allow GPU parallelisation across
//     independent encapsulations.
//
// Layout
// ------
// HQC parameter sets (all NIST-fixed, do not change):
//
//   HQC-128:  PARAM_N=17669, PARAM_N1=46,  PARAM_N2=384,  PARAM_K=16
//   HQC-192:  PARAM_N=35851, PARAM_N1=56,  PARAM_N2=640,  PARAM_K=24
//   HQC-256:  PARAM_N=57637, PARAM_N1=90,  PARAM_N2=640,  PARAM_K=32
//
// All parameters live behind LuxHQCParams so callers never hardcode
// sizes. Kernel implementations switch on mode at the top.

#ifndef LUX_GPU_HQC_H
#define LUX_GPU_HQC_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// HQC Parameter Modes
// =============================================================================

typedef enum {
    LUX_HQC_128 = 0,  // NIST PQ Category 1 (~AES-128)
    LUX_HQC_192 = 1,  // NIST PQ Category 3 (~AES-192)
    LUX_HQC_256 = 2,  // NIST PQ Category 5 (~AES-256)
} LuxHQCMode;

// Sizes for a single parameter set. Returned by lux_hqc_params().
typedef struct {
    uint32_t public_key_bytes;
    uint32_t secret_key_bytes;
    uint32_t ciphertext_bytes;
    uint32_t shared_secret_bytes;
    // Internal layout for the GF(2)^N polymul and code stages.
    uint32_t param_n;          // ring size in bits
    uint32_t param_n1;         // Reed-Solomon code length (bytes)
    uint32_t param_n2;         // RM code length per RS-symbol (bits)
    uint32_t param_k;          // message length (bytes)
    uint32_t param_delta;      // RS correcting capacity
    uint32_t param_fft;        // additive FFT degree
    uint32_t vec_n_size_64;    // CEIL(PARAM_N / 64)
    uint32_t vec_n1n2_size_64; // CEIL(PARAM_N1*PARAM_N2 / 64)
} LuxHQCParams;

// =============================================================================
// Error Codes
// =============================================================================

typedef enum {
    LUX_HQC_OK                   = 0,
    LUX_HQC_ERROR_INVALID_ARG    = 1,
    LUX_HQC_ERROR_INVALID_MODE   = 2,
    LUX_HQC_ERROR_INVALID_LENGTH = 3,
    LUX_HQC_ERROR_OOM            = 4,
    LUX_HQC_ERROR_DEVICE_ERROR   = 5,
    LUX_HQC_ERROR_NOT_SUPPORTED  = 6,
    LUX_HQC_ERROR_RNG_FAILED     = 7,
} LuxHQCError;

// =============================================================================
// Parameter Query
// =============================================================================

// lux_hqc_params returns the canonical sizes for `mode`. Returns
// LUX_HQC_ERROR_INVALID_MODE if mode is out of range.
LuxHQCError lux_hqc_params(LuxHQCMode mode, LuxHQCParams* out);

// =============================================================================
// Low-Level Kernels (canonical CPU oracles for every backend)
// =============================================================================

// lux_hqc_gf2_polymul computes c(x) = a(x) * b(x) mod (X^n - 1) in
// GF(2)[X]. This is the hot path of HQC encapsulation (the IND-CPA
// public-key encryption step) and the inner loop of decapsulation
// (FO-transform re-encryption).
//
// Inputs and outputs are little-endian uint64 arrays of length
// vec_n_size_64. All three buffers must be distinct (no aliasing).
//
// Implementation: bit-sliced Karatsuba multiplication with PCLMUL-
// shaped base case, identical to PQClean's PQCLEAN_HQC<mode>_CLEAN_vect_mul.
LuxHQCError lux_hqc_gf2_polymul(LuxHQCMode mode,
                                uint64_t* c,
                                const uint64_t* a,
                                const uint64_t* b);

// lux_hqc_reed_solomon_decode runs constant-time Reed-Solomon decoding
// on a single PARAM_N1-byte codeword. Output is PARAM_K message bytes.
//
// Algorithm: Berlekamp's simplified algorithm (the constant-time
// version used by PQClean). Internally calls compute_syndromes ->
// compute_elp -> additive FFT (compute_roots) -> compute_z_poly ->
// compute_error_values -> correct_errors.
LuxHQCError lux_hqc_reed_solomon_decode(LuxHQCMode mode,
                                        uint8_t* msg,
                                        uint8_t* cdw);

// lux_hqc_reed_muller_decode runs duplicated Reed-Muller (1,7) decoding
// via Fast Hadamard Transform. Input is a VEC_N1N2_SIZE_64 uint64
// array. Output is PARAM_N1 bytes.
LuxHQCError lux_hqc_reed_muller_decode(LuxHQCMode mode,
                                       uint8_t* msg,
                                       const uint64_t* cdw);

// =============================================================================
// High-Level KEM Surface (batch)
// =============================================================================

// lux_hqc_keypair_batch generates `count` independent HQC keypairs.
//
// pks layout:  count * params.public_key_bytes contiguous bytes
// sks layout:  count * params.secret_key_bytes contiguous bytes
// seeds:       count * 48 bytes — randomness consumed deterministically.
//              Each 48-byte slice seeds one keypair. Same seed => same
//              keypair (FIPS-style determinism property).
//
// Returns LUX_HQC_OK on full success.
LuxHQCError lux_hqc_keypair_batch(LuxHQCMode mode,
                                  uint8_t* pks,
                                  uint8_t* sks,
                                  const uint8_t* seeds,
                                  size_t count);

// lux_hqc_encaps_batch performs `count` independent encapsulations.
//
// pks:    count * params.public_key_bytes — input public keys.
// cts:    count * params.ciphertext_bytes — output ciphertexts.
// sss:    count * params.shared_secret_bytes — output shared secrets.
// seeds:  count * 32 bytes — entropy for each encapsulation. The
//         layout matches PQClean's kem_enc randomness call sequence:
//         the first VEC_K_SIZE_BYTES (PARAM_K) bytes feed the message
//         `m`, the next SALT_SIZE_BYTES (16) feed the salt. Bytes
//         beyond that are unused (the kernel never reads them).
//
// All buffers must be distinct.
LuxHQCError lux_hqc_encaps_batch(LuxHQCMode mode,
                                 uint8_t* cts,
                                 uint8_t* sss,
                                 const uint8_t* pks,
                                 const uint8_t* seeds,
                                 size_t count);

// lux_hqc_decaps_batch performs `count` independent decapsulations.
//
// sks:    count * params.secret_key_bytes — input private keys.
// cts:    count * params.ciphertext_bytes — input ciphertexts.
// sss:    count * params.shared_secret_bytes — output shared secrets.
//
// HQC uses Hofheinz-Hövelmanns-Kiltz implicit rejection: a tampered
// ciphertext does NOT cause an error, instead yields a pseudorandom
// shared secret derived from (sk, ct). The caller distinguishes
// success from rejection by comparing the returned secret against the
// counterparty's. Always returns LUX_HQC_OK if all arguments are valid.
LuxHQCError lux_hqc_decaps_batch(LuxHQCMode mode,
                                 uint8_t* sss,
                                 const uint8_t* cts,
                                 const uint8_t* sks,
                                 size_t count);

#ifdef __cplusplus
}
#endif

#endif // LUX_GPU_HQC_H
