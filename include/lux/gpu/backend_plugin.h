// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Backend Plugin ABI - Stable C interface for runtime-loaded GPU backends
//
// Each backend shared library exports one symbol: lux_gpu_backend_init
// The core library dlopen()s backends and calls this to get the vtable.
//
// One vtbl, one cross-backend contract. Each plugin is self-contained — there
// is no parallel crypto vtbl, no extension struct. Crypto types live in
// <lux/gpu/crypto.h>. The curve enum lives in <lux/gpu.h> as LuxCurve.

#ifndef LUX_GPU_BACKEND_PLUGIN_H
#define LUX_GPU_BACKEND_PLUGIN_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "lux/gpu/crypto.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// ABI Version - bump on breaking changes
// =============================================================================

// ABI v5: FHE ops take explicit base_log; k=0 and degenerate gadgets are
// rejected with INVALID_ARGUMENT. CUDA/WGSL bootstrap+blind_rotate now run the
// canonical CPU PBS body via cpu_fhe_helpers.hpp (no more rotation-only fakes).
//
// ABI v6: adds op_bn254_pairing + op_modexp. Slots may be NULL — the public
// lux_bn254_pairing / lux_modexp helpers in gpu_core.cpp fall back to the
// canonical CPU pairing / modexp implementation when the backend hasn't
// specialized the slot. Out-of-tree plugins must rebuild against this header.
//
// ABI v7: adds the EIP-2537 BLS12-381 surface (7 ops matching EVM precompile
// addresses 0x0b..0x11), the EIP-4844 KZG verifier (op_kzg_verify_eip4844),
// and the CLOB DEX matcher (op_dex_match_clob). The first 8 wrap the
// canonical CPU c-abi in luxcpp/crypto/{bls,kzg}; op_dex_match_clob has no
// CPU c-abi today and returns NOT_SUPPORTED — the cevm wrapper falls back
// to dex_match_cpu. Out-of-tree plugins must rebuild against this header.
//
// ABI v8: adds the FIPS 202 SHA3-256 (op_sha3_256_hash) and SHAKE256 XOF
// (op_shake256_hash) primitives, distinct from the Ethereum keccak256
// already at op_keccak256_hash (different padding domain separator —
// 0x06/0x1F vs 0x01). Needed for PQ-safe Merkle (MERKLE_SHA3) walks and
// the p3q transcript path in lux-private/multichain-cpp. Slots may be
// NULL — public lux_gpu_sha3_256_batch / lux_gpu_shake256_batch surface
// returns LUX_ERROR_NOT_SUPPORTED if the backend hasn't wired them.
//
// ABI v9: adds NIST SP 800-185 cSHAKE256 (op_cshake256_hash). Customisable
// SHAKE256 with per-batch (function_name N, customisation S). All entries
// in a batch share the same (N, S) — the loader assembles the bytepad-
// aligned prefix once, then the backend absorbs it before each entry's
// input. Padding domain separator is 0x04 (NOT 0x1F); when both N and S
// are empty the call degenerates to SHAKE256 per the spec. Used by p3q
// Fiat-Shamir transcript hashing and the kmac/parallelhash variants on
// top. Public surface: gpu_cshake256_batch (brand-neutral). Slot may be
// NULL — returns LUX_ERROR_NOT_SUPPORTED. Out-of-tree plugins must
// rebuild against this header.
//
// ABI v10: adds the ML "steel" surface — fused GEMM, FlashAttention
// forward, and tiled 2-D convolution. The three slots wrap the existing
// host launchers under ops/steel/{gemm,attention,conv}/cuda/ which were
// already compiled into libluxgpu_backend_cuda.so but had no public
// dispatch path.
//   * op_gemm  : C = alpha * A @ B + beta * C   (row-major FP32)
//   * op_attention : O = softmax(Q K^T / sqrt(D)) V using FlashAttention
//                    (online softmax, FP32, optional causal mask)
//   * op_conv  : tiled 2-D conv (NCHW, FP32, stride/pad/dilation,
//                optional bias)
// Each takes raw host pointers — the backend stages H2D/D2H exactly like
// op_ntt_forward / op_modexp. Slots may be NULL — public surface returns
// LUX_ERROR_NOT_SUPPORTED. Public surface: gpu_gemm / gpu_attention /
// gpu_conv2d (brand-neutral, no lux_ prefix). Out-of-tree plugins must
// rebuild against this header.
#define LUX_GPU_BACKEND_ABI_VERSION 10

// =============================================================================
// Forward declarations (opaque handles)
// =============================================================================

typedef struct LuxBackendContext LuxBackendContext;
typedef struct LuxBackendBuffer  LuxBackendBuffer;

// =============================================================================
// Error codes
// =============================================================================

typedef enum {
    LUX_BACKEND_OK                    = 0,
    LUX_BACKEND_ERROR_INVALID_ARGUMENT = 1,
    LUX_BACKEND_ERROR_OUT_OF_MEMORY    = 2,
    LUX_BACKEND_ERROR_NOT_SUPPORTED    = 3,
    LUX_BACKEND_ERROR_DEVICE_LOST      = 4,
    LUX_BACKEND_ERROR_INTERNAL         = 5,
} LuxBackendError;

typedef struct {
    const char* name;
    const char* vendor;
    uint64_t memory_total;
    uint64_t memory_available;
    int compute_units;
    int max_workgroup_size;
    bool is_discrete;
    bool is_unified_memory;
} LuxBackendDeviceInfo;

// =============================================================================
// Backend vtbl — the single cross-backend contract.
//
// Layout: lifecycle -> device info -> sync -> buffers -> tensor ops ->
// FHE/NTT -> crypto. No designated initializers required; missing trailing
// fields are nullptr by virtue of static zero-init in the plugin.
// =============================================================================

typedef struct lux_gpu_backend_vtbl {
    // -------- Lifecycle --------
    LuxBackendContext* (*create_context)(int device_index);
    void               (*destroy_context)(LuxBackendContext* ctx);

    // -------- Device info & sync --------
    LuxBackendError (*get_device_count)(int* count);
    LuxBackendError (*get_device_info)(LuxBackendContext* ctx, LuxBackendDeviceInfo* info);
    LuxBackendError (*sync)(LuxBackendContext* ctx);

    // -------- Buffer management --------
    LuxBackendBuffer* (*buffer_alloc)(LuxBackendContext* ctx, size_t bytes);
    LuxBackendBuffer* (*buffer_alloc_with_data)(LuxBackendContext* ctx, const void* data, size_t bytes);
    void              (*buffer_free)(LuxBackendContext* ctx, LuxBackendBuffer* buf);
    LuxBackendError   (*buffer_copy_to_host)(LuxBackendContext* ctx, LuxBackendBuffer* buf, void* dst, size_t bytes);
    LuxBackendError   (*buffer_copy_from_host)(LuxBackendContext* ctx, LuxBackendBuffer* buf, const void* src, size_t bytes);
    void*             (*buffer_get_host_ptr)(LuxBackendContext* ctx, LuxBackendBuffer* buf);

    // -------- Tensor ops (f32) --------
    LuxBackendError (*op_add_f32)(LuxBackendContext* ctx, LuxBackendBuffer* a, LuxBackendBuffer* b, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_sub_f32)(LuxBackendContext* ctx, LuxBackendBuffer* a, LuxBackendBuffer* b, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_mul_f32)(LuxBackendContext* ctx, LuxBackendBuffer* a, LuxBackendBuffer* b, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_div_f32)(LuxBackendContext* ctx, LuxBackendBuffer* a, LuxBackendBuffer* b, LuxBackendBuffer* out, size_t n);

    LuxBackendError (*op_matmul_f32)(LuxBackendContext* ctx, LuxBackendBuffer* a, LuxBackendBuffer* b, LuxBackendBuffer* out, int M, int K, int N);
    LuxBackendError (*op_transpose_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, int rows, int cols);

    LuxBackendError (*op_reduce_sum_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_reduce_max_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_reduce_min_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_reduce_mean_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_reduce_sum_axis_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t outer_size, size_t inner_size);
    LuxBackendError (*op_reduce_max_axis_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t outer_size, size_t inner_size);

    LuxBackendError (*op_softmax_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t batch_size, size_t dim);
    LuxBackendError (*op_log_softmax_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t batch_size, size_t dim);

    LuxBackendError (*op_exp_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_log_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_sqrt_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_neg_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_abs_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_tanh_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_sigmoid_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_relu_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);
    LuxBackendError (*op_gelu_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, size_t n);

    LuxBackendError (*op_copy_f32)(LuxBackendContext* ctx, LuxBackendBuffer* src, LuxBackendBuffer* dst, size_t n);

    LuxBackendError (*op_layer_norm_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, LuxBackendBuffer* gamma, LuxBackendBuffer* beta, size_t batch_size, size_t dim, float eps);
    LuxBackendError (*op_rms_norm_f32)(LuxBackendContext* ctx, LuxBackendBuffer* in, LuxBackendBuffer* out, LuxBackendBuffer* weight, size_t batch_size, size_t dim, float eps);

    // -------- NTT (host-pointer interface; backend manages staging) --------
    LuxBackendError (*op_ntt_forward)(LuxBackendContext* ctx, uint64_t* data, size_t n, uint64_t modulus);
    LuxBackendError (*op_ntt_inverse)(LuxBackendContext* ctx, uint64_t* data, size_t n, uint64_t modulus);

    // -------- FHE (host-pointer interface; backend manages staging) --------
    LuxBackendError (*op_poly_mul)(
        LuxBackendContext* ctx,
        const uint64_t* a, const uint64_t* b, uint64_t* result,
        size_t n, uint64_t modulus
    );

    // TFHE-AP programmable bootstrap. BSK layout per input LWE coordinate:
    //   [n_lwe][(k+1)*l][k+1][N] uint64_t  (TRGSW row-major).
    // Gadget contract: B = 2^base_log; the caller MUST choose (l, base_log)
    // so that l × base_log ≤ log2(q). Otherwise q / B^l collapses to zero on
    // the bottom row and that gadget level encrypts only noise. Backends
    // reject l × base_log > 64 with INVALID_ARGUMENT.
    // k = 0 is rejected: lwe_out length is documented as k*N + 1 = 1 yet the
    // sample-extract writes N entries — silent OOB. INVALID_ARGUMENT instead.
    LuxBackendError (*op_tfhe_bootstrap)(
        LuxBackendContext* ctx,
        const uint64_t* lwe_in, uint64_t* lwe_out,
        const uint64_t* bsk, const uint64_t* test_poly,
        uint32_t n_lwe, uint32_t N, uint32_t k, uint32_t l,
        uint32_t base_log, uint64_t q
    );

    // TFHE keyswitch. KSK rows encode an LWE encryption (under the OUT key)
    // of  +s_{in_idx} · q / B^{level+1}  where B = 2^base_log and
    // s_{in_idx} is the IN secret-key coordinate (OpenFHE convention).
    // Accumulating  −digit · KSK[in_idx][level]  over the signed-base-B
    // decomposition of lwe_in[in_idx] yields the keyswitched ciphertext
    // under the OUT key. Callers MUST follow this convention; the
    // canonical CPU impl at lux::fhe::run_tfhe_keyswitch
    // (cpu_fhe_helpers.hpp:629) and the parity-test KSK construction at
    // test/test_backend_parity.cpp:3651-3675 both use this sign.
    //
    // Equivalence note: the negated convention (KSK encodes −s·gadget,
    // accumulate +digit·KSK) is mathematically the same up to
    // simultaneous sign-flips of every row body and every accumulation
    // step. Prior versions of this comment described that negated
    // convention; callers building against ABI v6 must regenerate KSK
    // using the +s encoding to stay parity-equal with the canonical CPU
    // body.
    LuxBackendError (*op_tfhe_keyswitch)(
        LuxBackendContext* ctx,
        const uint64_t* lwe_in, uint64_t* lwe_out,
        const uint64_t* ksk,
        uint32_t n_in, uint32_t n_out, uint32_t l, uint32_t base_log, uint64_t q
    );

    // AP-style blind rotation. Same gadget contract as op_tfhe_bootstrap.
    LuxBackendError (*op_blind_rotate)(
        LuxBackendContext* ctx,
        uint64_t* acc, const uint64_t* bsk, const uint64_t* lwe_a,
        uint32_t n_lwe, uint32_t N, uint32_t k, uint32_t l,
        uint32_t base_log, uint64_t q
    );

    // -------- Crypto: hashes --------
    LuxBackendError (*op_poseidon2_hash)(
        LuxBackendContext* ctx,
        const uint64_t* inputs, uint64_t* outputs,
        size_t rate, size_t num_hashes
    );

    LuxBackendError (*op_blake3_hash)(
        LuxBackendContext* ctx,
        const uint8_t* inputs, uint8_t* outputs,
        const size_t* input_lens, size_t num_hashes
    );

    LuxBackendError (*op_keccak256_hash)(
        LuxBackendContext* ctx,
        const uint8_t* inputs, uint8_t* outputs,
        const size_t* input_lens, size_t num_inputs
    );

    // -------- Crypto: BLS12-381 (G1 or G2 selected by is_g2) --------
    LuxBackendError (*op_bls12_381_add)(
        LuxBackendContext* ctx,
        const void* a, const void* b, void* out, size_t n, bool is_g2
    );
    LuxBackendError (*op_bls12_381_mul)(
        LuxBackendContext* ctx,
        const void* points, const void* scalars, void* out, size_t n, bool is_g2
    );
    LuxBackendError (*op_bls12_381_pairing)(
        LuxBackendContext* ctx,
        const void* g1_points, const void* g2_points, void* out, size_t n
    );

    // -------- Crypto: BN254 (G1 or G2 selected by is_g2) --------
    LuxBackendError (*op_bn254_add)(
        LuxBackendContext* ctx,
        const void* a, const void* b, void* out, size_t n, bool is_g2
    );
    LuxBackendError (*op_bn254_mul)(
        LuxBackendContext* ctx,
        const void* points, const void* scalars, void* out, size_t n, bool is_g2
    );
    // BN254 multi-pairing (EIP-197). pairs: n × 192 B; out_result: 32 B
    // (big-endian uint256 of 0 or 1, EVM precompile convention).
    // May be NULL — public API falls back to canonical CPU pairing.
    LuxBackendError (*op_bn254_pairing)(
        LuxBackendContext* ctx,
        const void* pairs, uint8_t out_result[32], size_t n
    );

    // -------- Crypto: Big-integer modexp (EVM 0x05) --------
    // May be NULL — public API falls back to canonical CPU modexp.
    LuxBackendError (*op_modexp)(
        LuxBackendContext* ctx,
        const uint8_t* base, size_t base_len,
        const uint8_t* exp,  size_t exp_len,
        const uint8_t* mod,  size_t mod_len,
        uint8_t*       out
    );

    // -------- Crypto: BLS12-381 EIP-2537 precompiles (EVM 0x0b..0x11) --------
    //
    // Every input is in canonical EVM byte format (16-byte zero-padded
    // 48-byte field elements; G1 affine = 128 B, G2 affine = 256 B).
    // Output buffer sizes are pinned per address. May be NULL — public
    // API falls back to canonical CPU c-abi (luxcpp/crypto/bls).
    //
    // 0x0b BLS12_G1ADD            in 256  → out 128
    // 0x0c BLS12_G1MSM            in N*160→ out 128
    // 0x0d BLS12_G2ADD            in 512  → out 256
    // 0x0e BLS12_G2MSM            in N*288→ out 256
    // 0x0f BLS12_PAIRING          in N*384→ out  32
    // 0x10 BLS12_MAP_FP_TO_G1     in 64   → out 128
    // 0x11 BLS12_MAP_FP2_TO_G2    in 128  → out 256
    LuxBackendError (*op_bls12_381_g1add_eip2537)(
        LuxBackendContext* ctx,
        const uint8_t in[256], uint8_t out[128]);
    LuxBackendError (*op_bls12_381_g1msm_eip2537)(
        LuxBackendContext* ctx,
        const uint8_t* in, size_t in_len, uint8_t out[128]);
    LuxBackendError (*op_bls12_381_g2add_eip2537)(
        LuxBackendContext* ctx,
        const uint8_t in[512], uint8_t out[256]);
    LuxBackendError (*op_bls12_381_g2msm_eip2537)(
        LuxBackendContext* ctx,
        const uint8_t* in, size_t in_len, uint8_t out[256]);
    LuxBackendError (*op_bls12_381_pairing_eip2537)(
        LuxBackendContext* ctx,
        const uint8_t* in, size_t in_len, uint8_t out[32]);
    LuxBackendError (*op_bls12_381_map_fp_to_g1_eip2537)(
        LuxBackendContext* ctx,
        const uint8_t in[64], uint8_t out[128]);
    LuxBackendError (*op_bls12_381_map_fp2_to_g2_eip2537)(
        LuxBackendContext* ctx,
        const uint8_t in[128], uint8_t out[256]);

    // -------- Crypto: KZG point evaluation (EIP-4844, EVM 0x0a) --------
    // Trusted-setup G2 element baked in by the CPU c-abi.
    // May be NULL — public API falls back to canonical CPU c-abi
    // (luxcpp/crypto/kzg/c_kzg.cpp).
    LuxBackendError (*op_kzg_verify_eip4844)(
        LuxBackendContext* ctx,
        const uint8_t commit[48], const uint8_t z[32],
        const uint8_t y[32],      const uint8_t proof[48],
        bool* out_valid);

    // -------- DEX: CLOB matcher (EVM 0x100, Lux custom precompile) --------
    // Input is the raw EVM calldata layout; output is the matched-trade
    // tuple per dex_match_cpu. May be NULL — public API returns
    // NOT_SUPPORTED, the cevm wrapper falls back to dex_match_cpu.
    LuxBackendError (*op_dex_match_clob)(
        LuxBackendContext* ctx,
        const uint8_t* in, size_t in_len,
        uint8_t* out, size_t out_cap, size_t* out_len);

    // -------- Crypto: MSM (curve_type is LuxCurve from <lux/gpu.h>) --------
    LuxBackendError (*op_msm)(
        LuxBackendContext* ctx,
        const void* scalars, const void* points, void* result,
        size_t n, int curve_type
    );

    // -------- Crypto: KZG polynomial commitments --------
    LuxBackendError (*op_kzg_commit)(
        LuxBackendContext* ctx,
        const void* coeffs, const void* srs, void* commitment,
        size_t degree, int curve_type
    );
    LuxBackendError (*op_kzg_open)(
        LuxBackendContext* ctx,
        const void* coeffs, const void* srs, const void* point, void* proof,
        size_t degree, int curve_type
    );
    LuxBackendError (*op_kzg_verify)(
        LuxBackendContext* ctx,
        const void* commitment, const void* proof,
        const void* point, const void* value, const void* srs_g2,
        bool* result, int curve_type
    );

    // -------- Crypto: secp256k1 ecrecover (Ethereum) --------
    LuxBackendError (*op_ecrecover_batch)(
        LuxBackendContext* ctx,
        const void* signatures, void* addresses, size_t num_signatures
    );

    // -------- Crypto: Post-quantum signatures (FIPS 203/204/205) --------
    //
    // ML-DSA-65 (Dilithium3) batch verify. pubkeys: 1952B each, signatures:
    // 3293B each (variable, padded to fixed stride by caller), messages:
    // arbitrary pre-hashed digests (each entry is one msg with paired length).
    // results[i] = true iff verification succeeded.
    LuxBackendError (*op_mldsa_verify_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* pubkeys,
        const uint8_t* const* messages,
        const uint8_t* const* signatures,
        bool* results,
        size_t count
    );

    // ML-KEM-768 (Kyber768) batch decapsulation. secret_keys: 2400B each,
    // ciphertexts: 1088B each, shared_secrets: 32B each (output).
    LuxBackendError (*op_mlkem_decapsulate_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* secret_keys,
        const uint8_t* const* ciphertexts,
        uint8_t** shared_secrets,
        size_t count
    );

    // SLH-DSA (SPHINCS+) batch verify. SHA2-128f mode by convention: pubkeys
    // 32B, sigs ~17088B. results[i] = true iff verification succeeded.
    LuxBackendError (*op_slhdsa_verify_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* pubkeys,
        const uint8_t* const* messages,
        const uint8_t* const* signatures,
        bool* results,
        size_t count
    );

    // -------- Crypto: Threshold signature primitives --------
    //
    // Ringtail lattice-based threshold: per-party partial signing pass.
    // shares: 1024B each (per-party secret share), messages: 32B each,
    // partial_sigs: 1024B each (output). Returns NOT_SUPPORTED on backends
    // that do not implement the full ceremony pipeline.
    LuxBackendError (*op_ringtail_partial_sign_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* shares,
        const uint8_t* const* messages,
        uint8_t** partial_sigs,
        size_t count
    );

    // Ringtail threshold combine: merge `threshold` partial sigs into one
    // combined signature using Lagrange interpolation coefficients.
    LuxBackendError (*op_ringtail_combine_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* partial_sigs,
        const int32_t* lagrange_coeffs,
        uint8_t** combined_sigs,
        size_t threshold,
        size_t count
    );

    // FROST threshold Schnorr partial-signature verification. commitments:
    // 66B each, signatures: 32B each, pubkeys: 33B each, challenges: 32B
    // each (pre-computed c*lambda_i scalars).
    LuxBackendError (*op_frost_partial_verify_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* commitments,
        const uint8_t* const* signatures,
        const uint8_t* const* pubkeys,
        const uint8_t* const* challenges,
        bool* results,
        size_t count
    );

    // CGGMP21 threshold ECDSA partial-signing pass. Each entry packs:
    // k_share[32] || chi_share[32] || msg_hash[32] || gamma_share[32].
    // r_x is the x-coordinate of the combined nonce R shared across the
    // batch. partial_sigs[i] is the per-party sigma_i (32B).
    LuxBackendError (*op_cggmp21_partial_sign_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* inputs,
        const uint8_t* r_x,
        uint8_t** partial_sigs,
        size_t count
    );

    // -------- Crypto: Classical Schnorr (Ed25519 / sr25519) --------
    //
    // Ed25519 (RFC 8032) batch verify. Messages are 64-byte digests by
    // contract (host pre-hashes if larger; consumers must commit to a
    // fixed-width input). pubkeys: 32B each, signatures: 64B each,
    // results[i] = true iff verify(pk, msg, sig) succeeds.
    LuxBackendError (*op_ed25519_verify_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* pubkeys,
        const uint8_t* const* messages,
        const uint8_t* const* signatures,
        bool* results,
        size_t count
    );

    // sr25519 (Schnorrkel/Ristretto255) batch verify. Same shape and
    // 64-byte message contract as Ed25519, but uses the Substrate-style
    // schnorrkel transcript.
    LuxBackendError (*op_sr25519_verify_batch)(
        LuxBackendContext* ctx,
        const uint8_t* const* pubkeys,
        const uint8_t* const* messages,
        const uint8_t* const* signatures,
        bool* results,
        size_t count
    );

    // -------- Crypto: FIPS 202 SHA3-256 + SHAKE256 (ABI v8) --------
    //
    // SHA3-256: FIPS 202 fixed-output 32-byte hash; padding domain
    // separator 0x06. Distinct from the Ethereum keccak256 already at
    // op_keccak256_hash (which uses 0x01). One concatenated input slab,
    // one 32-byte output per input.
    LuxBackendError (*op_sha3_256_hash)(
        LuxBackendContext* ctx,
        const uint8_t* inputs, uint8_t* outputs,
        const size_t* input_lens, size_t num_inputs
    );

    // SHAKE256: FIPS 202 XOF; padding domain separator 0x1F. Caller-
    // specified output length per input. The outputs slab is the
    // concatenation of every per-input squeeze (total bytes = sum of
    // output_lens).
    LuxBackendError (*op_shake256_hash)(
        LuxBackendContext* ctx,
        const uint8_t* inputs, uint8_t* outputs,
        const size_t* input_lens, const size_t* output_lens,
        size_t num_inputs
    );

    // cSHAKE256: NIST SP 800-185 customisable SHAKE256. Per-batch
    // (function_name, customisation) — every entry shares the same
    // prefix bytes (caller-supplied bytepad-aligned). When both are
    // empty, degenerates to SHAKE256 per the spec (padding 0x1F);
    // otherwise uses cSHAKE padding 0x04 with the bytepad prefix
    // absorbed before the per-entry input. ABI v9.
    LuxBackendError (*op_cshake256_hash)(
        LuxBackendContext* ctx,
        const uint8_t* function_name, size_t function_name_len,
        const uint8_t* customisation, size_t customisation_len,
        const uint8_t* inputs, uint8_t* outputs,
        const size_t* input_lens, const size_t* output_lens,
        size_t num_inputs
    );

    // -------- ML steel: GEMM / FlashAttention / Conv2D (ABI v10) --------
    //
    // Single-precision (FP32) row-major matrix multiply with alpha/beta.
    //   C[M x N] = alpha * A[M x K] @ B[K x N] + beta * C[M x N]
    // All three buffers are host pointers — backend manages staging.
    // Validation: a, b, c non-null AND M*N, M*K, K*N do not overflow.
    LuxBackendError (*op_gemm)(
        LuxBackendContext* ctx,
        const float* a, const float* b, float* c,
        float alpha, float beta,
        uint32_t M, uint32_t N, uint32_t K
    );

    // FlashAttention forward (FP32). Online-softmax tile pipeline; O(N)
    // memory instead of O(N^2). All buffers row-major NHWC-style layout
    // [B x H x S x D] for Q/K/V/output. `lse` is optional [B x H x S]
    // log-sum-exp scratch for backward — pass NULL when not training.
    //   O[i] = sum_j softmax_j( Q_i · K_j^T * scale ) · V_j  (for j ≤ i if causal)
    // scale is the standard 1/sqrt(D) precomputed by the caller.
    LuxBackendError (*op_attention)(
        LuxBackendContext* ctx,
        const float* q, const float* k, const float* v,
        float* output, float* lse,
        float scale,
        uint32_t batch_size, uint32_t num_heads,
        uint32_t seq_len, uint32_t head_dim,
        bool is_causal
    );

    // Tiled 2-D convolution (FP32, NCHW). Output shape:
    //   out_h = (in_h + 2*pad_h - dilation_h*(kernel_h-1) - 1) / stride_h + 1
    //   out_w = analogous
    // input:  [batch_size, in_channels,  in_h,  in_w]
    // weight: [out_channels, in_channels, kernel_h, kernel_w]
    // bias:   [out_channels] or NULL
    // output: [batch_size, out_channels, out_h, out_w] (caller-allocated)
    LuxBackendError (*op_conv)(
        LuxBackendContext* ctx,
        const float* input, const float* weight, const float* bias,
        float* output,
        uint32_t batch_size,
        uint32_t in_channels, uint32_t out_channels,
        uint32_t in_height, uint32_t in_width,
        uint32_t kernel_h, uint32_t kernel_w,
        uint32_t stride_h, uint32_t stride_w,
        uint32_t pad_h, uint32_t pad_w,
        uint32_t dilation_h, uint32_t dilation_w
    );
} lux_gpu_backend_vtbl;

// =============================================================================
// Backend Descriptor (returned by plugin init)
//
// vtbl_size is a hard-required cookie that lets the loader detect a plugin
// that lies about its abi_version while shipping a truncated vtable. Each
// plugin MUST set this to sizeof(lux_gpu_backend_vtbl) as compiled against
// THIS header. The loader MUST reject any plugin whose vtbl_size does not
// match the consumer's compile-time sizeof. This protects consumers from
// reading past the end of an undersized vtable and dispatching through a
// junk function pointer.
// =============================================================================

typedef struct {
    uint32_t                     abi_version;     // Must be LUX_GPU_BACKEND_ABI_VERSION
    uint32_t                     vtbl_size;       // Must equal sizeof(lux_gpu_backend_vtbl)
    const char*                  backend_name;    // "cpu" | "metal" | "cuda" | "webgpu"
    const char*                  backend_version; // e.g., "0.1.0"
    uint32_t                     capabilities;    // Bitmask of supported features
    const lux_gpu_backend_vtbl*  vtbl;
} lux_gpu_backend_desc;

// =============================================================================
// Capability flags (advisory, for feature gating in consumers)
// =============================================================================

#define LUX_CAP_TENSOR_OPS      (1u << 0)
#define LUX_CAP_MATMUL          (1u << 1)
#define LUX_CAP_NTT             (1u << 2)
#define LUX_CAP_MSM             (1u << 3)
#define LUX_CAP_UNIFIED_MEMORY  (1u << 4)
#define LUX_CAP_FHE             (1u << 5)
#define LUX_CAP_TFHE            (1u << 6)
#define LUX_CAP_REDUCE          (1u << 7)
#define LUX_CAP_SOFTMAX         (1u << 8)
#define LUX_CAP_UNARY           (1u << 9)
#define LUX_CAP_NORMALIZATION   (1u << 10)
#define LUX_CAP_BLS12_381       (1u << 11)
#define LUX_CAP_BN254           (1u << 12)
#define LUX_CAP_KZG             (1u << 13)
#define LUX_CAP_POSEIDON2       (1u << 14)
#define LUX_CAP_BLAKE3          (1u << 15)
#define LUX_CAP_KECCAK256       (1u << 16)
#define LUX_CAP_ECRECOVER       (1u << 17)
#define LUX_CAP_BLIND_ROTATE    (1u << 18)
#define LUX_CAP_POLY_MUL        (1u << 19)
#define LUX_CAP_MLDSA           (1u << 20)
#define LUX_CAP_MLKEM           (1u << 21)
#define LUX_CAP_SLHDSA          (1u << 22)
#define LUX_CAP_RINGTAIL        (1u << 23)
#define LUX_CAP_FROST           (1u << 24)
#define LUX_CAP_CGGMP21         (1u << 25)
#define LUX_CAP_ED25519         (1u << 26)
#define LUX_CAP_SR25519         (1u << 27)
#define LUX_CAP_SHA3            (1u << 28)   // FIPS 202 SHA3-256 + SHAKE256 (ABI v8)
#define LUX_CAP_STEEL           (1u << 29)   // op_gemm + op_attention + op_conv (ABI v10)

// =============================================================================
// Plugin Entry Point
// =============================================================================

// Every backend shared library must export this symbol.
// Returns true on success, false if backend unavailable on this system.
typedef bool (*lux_gpu_backend_init_fn)(lux_gpu_backend_desc* out);

#define LUX_GPU_BACKEND_INIT_SYMBOL "lux_gpu_backend_init"

#ifdef _WIN32
#define LUX_GPU_BACKEND_EXPORT __declspec(dllexport)
#else
#define LUX_GPU_BACKEND_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
#define LUX_GPU_DECLARE_BACKEND(init_func)                                     \
    extern "C" LUX_GPU_BACKEND_EXPORT bool                                     \
    lux_gpu_backend_init(lux_gpu_backend_desc* out) { return init_func(out); }
#else
#define LUX_GPU_DECLARE_BACKEND(init_func)                                     \
    LUX_GPU_BACKEND_EXPORT bool                                                \
    lux_gpu_backend_init(lux_gpu_backend_desc* out) { return init_func(out); }
#endif

#ifdef __cplusplus
}
#endif

#endif // LUX_GPU_BACKEND_PLUGIN_H
