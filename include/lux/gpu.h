// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Lux GPU - Unified GPU acceleration with switchable backends
//
// Backends:
//   - Metal: Apple Silicon (macOS/iOS)
//   - CUDA: NVIDIA GPUs
//   - Dawn: WebGPU via Dawn (cross-platform)
//   - CPU: SIMD-optimized fallback
//
// Usage:
//   #include <lux/gpu.h>
//
//   LuxGPU* gpu = lux_gpu_create();
//   lux_gpu_set_backend(gpu, LUX_BACKEND_METAL);
//
//   LuxTensor* a = lux_tensor_zeros(gpu, shape, 2, LUX_FLOAT32);
//   LuxTensor* b = lux_tensor_ones(gpu, shape, 2, LUX_FLOAT32);
//   LuxTensor* c = lux_tensor_add(gpu, a, b);
//
//   lux_gpu_sync(gpu);
//   lux_gpu_destroy(gpu);

#ifndef LUX_GPU_H
#define LUX_GPU_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Version
// =============================================================================

#define LUX_GPU_VERSION_MAJOR 0
#define LUX_GPU_VERSION_MINOR 5
#define LUX_GPU_VERSION_PATCH 0

// =============================================================================
// Backend Types
// =============================================================================

typedef enum {
    LUX_BACKEND_AUTO = 0,  // Auto-detect best backend
    LUX_BACKEND_CPU  = 1,  // CPU with SIMD
    LUX_BACKEND_METAL = 2, // Apple Metal
    LUX_BACKEND_CUDA = 3,  // NVIDIA CUDA
    LUX_BACKEND_DAWN = 4,  // WebGPU via Dawn
} LuxBackend;

typedef enum {
    LUX_FLOAT32 = 0,
    LUX_FLOAT16 = 1,
    LUX_BFLOAT16 = 2,
    LUX_INT32 = 3,
    LUX_INT64 = 4,
    LUX_UINT32 = 5,
    LUX_UINT64 = 6,
    LUX_BOOL = 7,
} LuxDtype;

typedef enum {
    LUX_OK = 0,
    LUX_ERROR_INVALID_ARGUMENT = 1,
    LUX_ERROR_OUT_OF_MEMORY = 2,
    LUX_ERROR_BACKEND_NOT_AVAILABLE = 3,
    LUX_ERROR_DEVICE_NOT_FOUND = 4,
    LUX_ERROR_KERNEL_FAILED = 5,
    LUX_ERROR_NOT_SUPPORTED = 6,
} LuxError;

// =============================================================================
// Curve Types (for crypto operations)
// =============================================================================

typedef enum {
    LUX_CURVE_BLS12_381 = 0,
    LUX_CURVE_BN254 = 1,
    LUX_CURVE_SECP256K1 = 2,
    LUX_CURVE_ED25519 = 3,
} LuxCurve;

// =============================================================================
// Opaque Types
// =============================================================================

typedef struct LuxGPU LuxGPU;
typedef struct LuxTensor LuxTensor;
typedef struct LuxStream LuxStream;
typedef struct LuxEvent LuxEvent;
typedef struct LuxBuffer LuxBuffer;

// =============================================================================
// Buffer Memory Type (introduced v0.3)
//
// LUX_MEM_DEVICE  — GPU-only memory. Fastest device access; copy-in/out
//                   via lux_gpu_buffer_write/read. lux_gpu_buffer_data
//                   returns NULL.
// LUX_MEM_SHARED  — Unified / host-mapped memory. On Apple UMA the
//                   pointer returned by lux_gpu_buffer_data IS the same
//                   memory the GPU reads (zero-copy). On CUDA-managed it
//                   is the cudaMallocManaged pointer. On Dawn it is the
//                   mappedAtCreation range. On the CPU backend it is the
//                   underlying malloc pointer. Falls back to LUX_MEM_HOST
//                   semantics on backends without unified memory.
// LUX_MEM_HOST    — Plain host-allocated memory. Always returns a valid
//                   host pointer. Backends that lack unified memory but
//                   support discrete copies will stage uploads on
//                   submit.
//
// Backwards-compat: the existing LuxTensor / vtbl path uses host-staged
// copy-in/out and is unaffected. LuxBuffer is the only new surface.
// =============================================================================

typedef enum {
    LUX_MEM_DEVICE = 0,  // GPU-only — no host pointer
    LUX_MEM_SHARED = 1,  // Unified / mapped — zero-copy host access on UMA
    LUX_MEM_HOST   = 2,  // Plain host RAM
} LuxMemType;

// =============================================================================
// Device Info
// =============================================================================

typedef struct {
    LuxBackend backend;
    int index;
    const char* name;
    const char* vendor;
    uint64_t memory_total;
    uint64_t memory_available;
    bool is_discrete;
    bool is_unified_memory;
    int compute_units;
    int max_workgroup_size;
} LuxDeviceInfo;

// =============================================================================
// GPU Context
// =============================================================================

// Create GPU context (auto-detects best backend)
LuxGPU* lux_gpu_create(void);

// Create GPU context with specific backend
LuxGPU* lux_gpu_create_with_backend(LuxBackend backend);

// Create GPU context with specific device
LuxGPU* lux_gpu_create_with_device(LuxBackend backend, int device_index);

// Destroy GPU context
void lux_gpu_destroy(LuxGPU* gpu);

// Get current backend
LuxBackend lux_gpu_backend(LuxGPU* gpu);

// Get backend name string
const char* lux_gpu_backend_name(LuxGPU* gpu);

// Switch backend at runtime. Returns LUX_ERROR_INVALID_ARGUMENT if any
// LuxTensor created against the current backend is still alive — destroy
// outstanding tensors before swapping backends. Returns
// LUX_ERROR_BACKEND_NOT_AVAILABLE if the target backend isn't loadable.
LuxError lux_gpu_set_backend(LuxGPU* gpu, LuxBackend backend);

// Get device info
LuxError lux_gpu_device_info(LuxGPU* gpu, LuxDeviceInfo* info);

// Synchronize all operations
LuxError lux_gpu_sync(LuxGPU* gpu);

// Get last error message
const char* lux_gpu_error(LuxGPU* gpu);

// =============================================================================
// Backend Query
// =============================================================================

// Get number of available backends
int lux_backend_count(void);

// Check if backend is available
bool lux_backend_available(LuxBackend backend);

// Get backend name
const char* lux_backend_name(LuxBackend backend);

// Get number of devices for backend
int lux_device_count(LuxBackend backend);

// Get device info for backend/index
LuxError lux_device_info(LuxBackend backend, int index, LuxDeviceInfo* info);

// =============================================================================
// Buffer Operations (introduced v0.3)
//
// Raw byte buffers, lower-level than LuxTensor. Used by consumers that
// want zero-copy unified-memory access on UMA backends without paying for
// the typed Tensor wrapper. The multichain builder backs its MvMem SoA
// arrays with LUX_MEM_SHARED buffers for direct GPU access.
// =============================================================================

// Allocate a raw buffer. `mem_type` selects the storage class. Returns NULL
// on OOM or if the requested mem_type is not supported by the active backend
// (in which case the caller should fall back to LUX_MEM_HOST or check
// lux_gpu_error for diagnostics).
LuxBuffer* lux_gpu_buffer_create(LuxGPU* gpu, size_t bytes, LuxMemType mem_type);

// Destroy a buffer. Safe with NULL.
void lux_gpu_buffer_destroy(LuxBuffer* buf);

// Return the buffer size in bytes (the value originally passed to
// lux_gpu_buffer_create). Returns 0 on NULL.
size_t lux_gpu_buffer_size(LuxBuffer* buf);

// Return the LuxMemType the buffer was created with. Returns LUX_MEM_DEVICE
// on NULL (the "no access" sentinel).
LuxMemType lux_gpu_buffer_mem_type(LuxBuffer* buf);

// Returns a host-accessible pointer to a SHARED (unified) buffer's memory.
// Returns NULL if the buffer was created with LUX_MEM_DEVICE (GPU-only) or
// if the backend doesn't support host-mapped buffers (in which case the
// caller should recreate with LUX_MEM_HOST or use the copy-in/out path).
// The pointer remains valid until lux_gpu_buffer_destroy.
//
// Backend behavior:
//   - Metal (Apple UMA): [mtlBuffer contents] — DRAM is unified so the
//     pointer is the same memory the GPU reads.
//   - CUDA managed:     cudaMallocManaged pointer (host-accessible).
//   - Dawn/WebGPU:      mappedAtCreation getMappedRange (when supported).
//   - CPU backend:      the underlying malloc pointer.
//
// Multichain backs its MvMem SoA tables with zero-copy SHARED buffers.
void* lux_gpu_buffer_data(LuxBuffer* buf);

// Copy `bytes` from `src` into the buffer at offset 0. Returns LUX_OK on
// success. For LUX_MEM_SHARED / LUX_MEM_HOST the caller can also just
// memcpy into lux_gpu_buffer_data(buf) directly; this entry exists so
// LUX_MEM_DEVICE buffers (no host pointer) have a documented write path.
LuxError lux_gpu_buffer_write(LuxBuffer* buf, const void* src, size_t bytes);

// Read `bytes` from the buffer at offset 0 into `dst`. Same fall-back
// rationale as lux_gpu_buffer_write.
LuxError lux_gpu_buffer_read(LuxBuffer* buf, void* dst, size_t bytes);

// =============================================================================
// Tensor Operations
// =============================================================================

// Create tensor filled with zeros
LuxTensor* lux_tensor_zeros(LuxGPU* gpu, const int64_t* shape, int ndim, LuxDtype dtype);

// Create tensor filled with ones
LuxTensor* lux_tensor_ones(LuxGPU* gpu, const int64_t* shape, int ndim, LuxDtype dtype);

// Create tensor filled with value
LuxTensor* lux_tensor_full(LuxGPU* gpu, const int64_t* shape, int ndim, LuxDtype dtype, double value);

// Create tensor from data
LuxTensor* lux_tensor_from_data(LuxGPU* gpu, const void* data, const int64_t* shape, int ndim, LuxDtype dtype);

// Destroy tensor
void lux_tensor_destroy(LuxTensor* tensor);

// Get tensor shape
int lux_tensor_ndim(LuxTensor* tensor);
int64_t lux_tensor_shape(LuxTensor* tensor, int dim);
int64_t lux_tensor_size(LuxTensor* tensor);
LuxDtype lux_tensor_dtype(LuxTensor* tensor);

// Copy tensor data to host
LuxError lux_tensor_to_host(LuxTensor* tensor, void* data, size_t size);

// Arithmetic operations
LuxTensor* lux_tensor_add(LuxGPU* gpu, LuxTensor* a, LuxTensor* b);
LuxTensor* lux_tensor_sub(LuxGPU* gpu, LuxTensor* a, LuxTensor* b);
LuxTensor* lux_tensor_mul(LuxGPU* gpu, LuxTensor* a, LuxTensor* b);
LuxTensor* lux_tensor_div(LuxGPU* gpu, LuxTensor* a, LuxTensor* b);
LuxTensor* lux_tensor_matmul(LuxGPU* gpu, LuxTensor* a, LuxTensor* b);

// Unary operations
LuxTensor* lux_tensor_neg(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_exp(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_log(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_sqrt(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_abs(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_tanh(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_sigmoid(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_relu(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_gelu(LuxGPU* gpu, LuxTensor* t);

// Reductions (full tensor -> scalar)
float lux_tensor_reduce_sum(LuxGPU* gpu, LuxTensor* t);
float lux_tensor_reduce_max(LuxGPU* gpu, LuxTensor* t);
float lux_tensor_reduce_min(LuxGPU* gpu, LuxTensor* t);
float lux_tensor_reduce_mean(LuxGPU* gpu, LuxTensor* t);

// Reductions along axes
LuxTensor* lux_tensor_sum(LuxGPU* gpu, LuxTensor* t, const int* axes, int naxes);
LuxTensor* lux_tensor_mean(LuxGPU* gpu, LuxTensor* t, const int* axes, int naxes);
LuxTensor* lux_tensor_max(LuxGPU* gpu, LuxTensor* t, const int* axes, int naxes);
LuxTensor* lux_tensor_min(LuxGPU* gpu, LuxTensor* t, const int* axes, int naxes);

// Softmax and normalization
LuxTensor* lux_tensor_softmax(LuxGPU* gpu, LuxTensor* t, int axis);
LuxTensor* lux_tensor_log_softmax(LuxGPU* gpu, LuxTensor* t, int axis);
LuxTensor* lux_tensor_layer_norm(LuxGPU* gpu, LuxTensor* t, LuxTensor* gamma, LuxTensor* beta, float eps);
LuxTensor* lux_tensor_rms_norm(LuxGPU* gpu, LuxTensor* t, LuxTensor* weight, float eps);

// Transpose and copy
LuxTensor* lux_tensor_transpose(LuxGPU* gpu, LuxTensor* t);
LuxTensor* lux_tensor_copy(LuxGPU* gpu, LuxTensor* t);

// =============================================================================
// Crypto Operations: Hash Functions
// =============================================================================

// Poseidon2 hash (algebraic hash for ZK circuits)
LuxError lux_poseidon2_hash(LuxGPU* gpu,
                            const uint64_t* inputs,      // [num_hashes * rate]
                            uint64_t* outputs,           // [num_hashes]
                            size_t rate,                 // Poseidon rate parameter
                            size_t num_hashes);

// BLAKE3 hash (high-performance cryptographic hash)
LuxError lux_blake3_hash(LuxGPU* gpu,
                         const uint8_t* inputs,         // Concatenated inputs
                         uint8_t* outputs,              // [num_hashes * 32]
                         const size_t* input_lens,      // Length of each input
                         size_t num_hashes);

// Keccak-256 hash (Ethereum variant, NOT NIST SHA-3)
//   - Padding: 0x01 || 0x00...0x00 || 0x80 (Keccak, not SHA-3's 0x06)
//   - Output: 32 bytes per input
//   - Primary use: EVM state trie hashing, address derivation
LuxError lux_gpu_keccak256_batch(LuxGPU* gpu,
                                 const uint8_t* inputs,         // Concatenated inputs
                                 uint8_t* outputs,              // [num_inputs * 32]
                                 const size_t* input_lens,      // Length of each input
                                 size_t num_inputs);

// FIPS 202 SHA3-256 batch hash (NIST padding domain separator 0x06).
// Distinct from the Ethereum keccak256 variant above (padding 0x01).
// Fixed 32-byte output per input. Byte-identical to libluxcrypto's
// crypto_sha3_256 (the canonical CPU reference) on every backend.
//   - Inputs: concatenated bytes
//   - Outputs: 32 bytes per input
//   - Primary use: PQ-safe Merkle (MERKLE_SHA3), p3q transcript hashing
LuxError lux_gpu_sha3_256_batch(LuxGPU* gpu,
                                const uint8_t* inputs,          // Concatenated inputs
                                uint8_t* outputs,               // [num_inputs * 32]
                                const size_t* input_lens,       // Length of each input
                                size_t num_inputs);

// FIPS 202 SHAKE256 XOF batch (NIST padding domain separator 0x1F).
// Caller-specified output length per input — the canonical NIST XOF
// (rate 1088, capacity 512, arbitrary squeeze length). Byte-identical
// to PQClean's fips202.c shake256 on every backend.
//   - Inputs: concatenated bytes
//   - Outputs: concatenated bytes (one slab per input, sum of output_lens)
//   - Primary use: ML-DSA / ML-KEM symmetric primitives, STARK/FRI
//     Fiat–Shamir, cSHAKE256 building block.
LuxError lux_gpu_shake256_batch(LuxGPU* gpu,
                                const uint8_t* inputs,          // Concatenated inputs
                                uint8_t* outputs,               // Concatenated outputs
                                const size_t* input_lens,       // Per-input absorb length
                                const size_t* output_lens,      // Per-input squeeze length
                                size_t num_inputs);

// NIST SP 800-185 §3.3 cSHAKE256 — customisable SHAKE256.
//
//   cshake256(X, L, N, S) =
//       SHAKE256(X, L)                                if N == "" && S == ""
//       Keccak[512](bytepad(encode_string(N)
//                        || encode_string(S), 136)
//                   || X || padding_byte 0x04, L)    otherwise
//
// All entries in a batch share (N, S). The implementation assembles the
// bytepad-aligned prefix once and absorbs it before each entry's input.
// Byte-identical to the NIST SP 800-185 §A worked examples and to
// XKCP's cSHAKE256 on every backend.
//   - function_name / customisation: per-batch (N, S); pass NULL+0 when
//     empty (degenerates to SHAKE256)
//   - inputs: concatenated per-entry bytes (X_i)
//   - outputs: concatenated per-entry squeeze (sum of output_lens)
//   - Primary use: p3q Fiat–Shamir transcript hashing, KMAC256 and
//     ParallelHash256 building block.
//
// Brand-neutral surface — no lux_ prefix. Existing lux_gpu_* symbols
// stay for compat; new public crypto surfaces use the gpu_* namespace.
LuxError gpu_cshake256_batch(LuxGPU* gpu,
                             const uint8_t* function_name,   // N (may be NULL)
                             size_t function_name_len,
                             const uint8_t* customisation,   // S (may be NULL)
                             size_t customisation_len,
                             const uint8_t* inputs,          // Concatenated X_i
                             uint8_t* outputs,               // Concatenated squeezes
                             const size_t* input_lens,       // Per-entry absorb length
                             const size_t* output_lens,      // Per-entry squeeze length
                             size_t num_inputs);

// =============================================================================
// Crypto Operations: secp256k1 ECDSA Recovery (Ethereum ecrecover)
// =============================================================================

// Packed signature for ecrecover batch operations.
// Each entry: r[32] || s[32] || v[1] || pad[3] || msg_hash[32] || pad[28] = 128 bytes
typedef struct {
    uint8_t r[32];        // ECDSA r value (big-endian)
    uint8_t s[32];        // ECDSA s value (big-endian)
    uint8_t v;            // Recovery id (0 or 1)
    uint8_t _pad[3];      // Alignment padding
    uint8_t msg_hash[32]; // Message hash (big-endian)
    uint8_t _pad2[28];    // Pad to 128 bytes
} LuxEcrecoverInput;

// Output of ecrecover: recovered Ethereum address.
typedef struct {
    uint8_t address[20]; // Recovered address (or zeros on failure)
    uint8_t valid;       // 1 if recovery succeeded, 0 otherwise
    uint8_t _pad[11];    // Pad to 32 bytes
} LuxEcrecoverOutput;

// Batch secp256k1 ECDSA public key recovery → Ethereum address.
//
// For each signature (r, s, v, msg_hash):
//   1. Recover public key Q from the ECDSA signature
//   2. Compute address = keccak256(Q.x || Q.y)[12:]
//
// This is the EVM ecrecover precompile, batched for GPU parallelism.
// Each GPU thread processes one signature independently.
//
// =============================================================================
// Signature malleability — low-s vs high-s
// =============================================================================
// This batch accepts BOTH low-s (s ≤ n/2) and high-s (s > n/2) signatures.
// That matches the Ethereum 0x01 ecrecover precompile semantics — the
// precompile recovers an address from any (r, s, v) triple in range
// regardless of which side of n/2 s falls on. It does NOT match EIP-2's
// strict low-s rule that ethereum txpool / EIP-155 transactions enforce
// at the consensus layer above the precompile.
//
// Address recovery is unchanged by s-malleability: (r, s, v) and (r, n-s, v')
// produce the SAME recovered public key (and therefore the same address) up
// to a flip of the recovery-id parity. Callers that need to reject malleable
// signatures (EIP-2 enforcement, txpool admission, replay protection on
// non-precompile signature surfaces) MUST check `s <= n/2` separately —
// this function does not.
//
// Returns LUX_OK on success (individual failures are indicated by valid=0
// in the output; the batch call itself only fails on argument errors).
LuxError lux_gpu_ecrecover_batch(LuxGPU* gpu,
                                 const LuxEcrecoverInput* signatures,
                                 LuxEcrecoverOutput* addresses,
                                 size_t num_signatures);

// =============================================================================
// Crypto Operations: MSM (Multi-Scalar Multiplication)
// =============================================================================

LuxError lux_msm(LuxGPU* gpu,
                 const void* scalars,           // Scalar field elements
                 const void* points,            // Curve points (affine)
                 void* result,                  // Single output point
                 size_t count,                  // Number of scalar-point pairs
                 LuxCurve curve);               // Which curve to use

// =============================================================================
// Crypto Operations: BLS12-381 Curve
// =============================================================================

// Point addition (G1 or G2)
LuxError lux_bls12_381_add(LuxGPU* gpu,
                           const void* a, const void* b, void* out,
                           size_t count, bool is_g2);

// Scalar multiplication (G1 or G2)
LuxError lux_bls12_381_mul(LuxGPU* gpu,
                           const void* points, const void* scalars, void* out,
                           size_t count, bool is_g2);

// Pairing computation (multi-pairing for efficiency)
LuxError lux_bls12_381_pairing(LuxGPU* gpu,
                               const void* g1_points, const void* g2_points,
                               void* out, size_t count);

// High-level BLS signature verification
LuxError lux_bls_verify(LuxGPU* gpu,
                        const uint8_t* sig, size_t sig_len,
                        const uint8_t* msg, size_t msg_len,
                        const uint8_t* pubkey, size_t pubkey_len,
                        bool* result);

LuxError lux_bls_verify_batch(LuxGPU* gpu,
                              const uint8_t* const* sigs, const size_t* sig_lens,
                              const uint8_t* const* msgs, const size_t* msg_lens,
                              const uint8_t* const* pubkeys, const size_t* pubkey_lens,
                              int count, bool* results);

LuxError lux_bls_aggregate(LuxGPU* gpu,
                           const uint8_t* const* sigs, const size_t* sig_lens,
                           int count, uint8_t* out, size_t* out_len);

// =============================================================================
// Crypto Operations: BN254 Curve
// =============================================================================

// Point addition (G1 or G2)
LuxError lux_bn254_add(LuxGPU* gpu,
                       const void* a, const void* b, void* out,
                       size_t count, bool is_g2);

// Scalar multiplication (G1 or G2)
LuxError lux_bn254_mul(LuxGPU* gpu,
                       const void* points, const void* scalars, void* out,
                       size_t count, bool is_g2);

// BN254 multi-pairing (EIP-197 / EVM 0x08 BN256_PAIRING).
//
// Input layout matches the EVM precompile convention:
//   pairs[i]   = (G1, G2) pair packed as 192 bytes:
//                G1.x | G1.y         — 64 B big-endian Fp
//                G2.x.imag|G2.x.real |
//                G2.y.imag|G2.y.real — 128 B big-endian Fp2 (EIP-197 order)
// out          = 32 B (big-endian) — `prod(e(G1_i, G2_i)) == 1` encoded as
//                uint256 of 0 or 1 (matches EVM precompile output).
//
// Backends that don't implement BN254 pairing (currently every GPU
// plugin) MUST set op_bn254_pairing = NULL; the public API falls back
// to the canonical CPU pairing in that case so callers always get a
// correct answer.
LuxError lux_bn254_pairing(LuxGPU* gpu,
                           const void* pairs,         // 192 B per pair
                           uint8_t out_result[32],    // 32 B uint256 (0/1)
                           size_t count);             // number of pairs

// =============================================================================
// Crypto Operations: Modular Exponentiation (EVM 0x05 MODEXP, EIP-2565)
// =============================================================================
//
// Big-integer modular exponentiation as used by the EVM MODEXP precompile.
// All three operands are big-endian byte strings of independent length;
// the result has length mod_len (same as mod). Wraps the canonical CPU
// modexp in luxcpp/crypto/modexp; GPU backends with a Karatsuba/Montgomery
// path set op_modexp and dispatch there for large mod_len.

LuxError lux_modexp(LuxGPU* gpu,
                    const uint8_t* base, size_t base_len,
                    const uint8_t* exp,  size_t exp_len,
                    const uint8_t* mod,  size_t mod_len,
                    uint8_t*       out);   // mod_len bytes

// =============================================================================
// Crypto Operations: BLS12-381 EIP-2537 (EVM 0x0b..0x11)
// =============================================================================
//
// Input/output buffers use the canonical EVM byte format from EIP-2537:
// every 48-byte Fp element is stored as 16 zero bytes followed by 48 bytes
// big-endian (= 64 bytes), so G1 affine = 128 B, G2 affine = 256 B. Each
// function dispatches to the backend's op_bls12_381_*_eip2537 vtbl slot
// when specialised, otherwise falls back to the canonical CPU c-abi in
// luxcpp/crypto/bls (which uses blst and performs the EIP-2537 subgroup
// checks). Output is byte-equal to the EVM precompile spec either way.

LuxError lux_bls12_381_g1add_eip2537(LuxGPU* gpu,
                                     const uint8_t in[256],
                                     uint8_t out[128]);

LuxError lux_bls12_381_g1msm_eip2537(LuxGPU* gpu,
                                     const uint8_t* in, size_t in_len,
                                     uint8_t out[128]);

LuxError lux_bls12_381_g2add_eip2537(LuxGPU* gpu,
                                     const uint8_t in[512],
                                     uint8_t out[256]);

LuxError lux_bls12_381_g2msm_eip2537(LuxGPU* gpu,
                                     const uint8_t* in, size_t in_len,
                                     uint8_t out[256]);

LuxError lux_bls12_381_pairing_eip2537(LuxGPU* gpu,
                                       const uint8_t* in, size_t in_len,
                                       uint8_t out[32]);

LuxError lux_bls12_381_map_fp_to_g1_eip2537(LuxGPU* gpu,
                                            const uint8_t in[64],
                                            uint8_t out[128]);

LuxError lux_bls12_381_map_fp2_to_g2_eip2537(LuxGPU* gpu,
                                             const uint8_t in[128],
                                             uint8_t out[256]);

// =============================================================================
// Crypto Operations: KZG point evaluation (EIP-4844, EVM 0x0a)
// =============================================================================
//
// Verifies one KZG opening at point z against commitment+proof, using the
// canonical EIP-4844 trusted-setup G2 element baked into the c-abi in
// luxcpp/crypto/kzg. Returns LUX_OK on a usable verdict (in *out_valid).
// Falls back to canonical CPU when the backend doesn't specialise the op.

LuxError lux_kzg_verify_eip4844(LuxGPU* gpu,
                                const uint8_t commit[48],
                                const uint8_t z[32],
                                const uint8_t y[32],
                                const uint8_t proof[48],
                                bool* out_valid);

// =============================================================================
// DEX Operations: CLOB matcher (Lux custom precompile, EVM 0x100)
// =============================================================================
//
// Takes raw EVM calldata describing an incoming order and the resting book
// snapshot; produces the canonical match tuple per dex_match_cpu. The
// output buffer size is unbounded so the caller passes a capacity; the
// function writes the actual size to *out_len.
//
// Returns LUX_ERROR_NOT_SUPPORTED when no backend specialises the slot AND
// no CPU c-abi is wired (the current case). The cevm wrapper handles that
// case by falling back to dex_match_cpu (which is consensus-correct).

LuxError lux_dex_match_clob(LuxGPU* gpu,
                            const uint8_t* in, size_t in_len,
                            uint8_t* out, size_t out_cap, size_t* out_len);

// =============================================================================
// Crypto Operations: KZG Polynomial Commitments
// =============================================================================

// Commit to polynomial using SRS
LuxError lux_kzg_commit(LuxGPU* gpu,
                        const void* coeffs,        // Polynomial coefficients
                        const void* srs,           // SRS G1 points
                        void* commitment,          // Output commitment
                        size_t degree,             // Polynomial degree
                        LuxCurve curve);

// Open commitment at evaluation point
LuxError lux_kzg_open(LuxGPU* gpu,
                      const void* coeffs,          // Polynomial coefficients
                      const void* srs,             // SRS G1 points
                      const void* point,           // Evaluation point
                      void* proof,                 // Output proof
                      size_t degree,               // Polynomial degree
                      LuxCurve curve);

// Verify KZG opening proof
LuxError lux_kzg_verify(LuxGPU* gpu,
                        const void* commitment,    // Commitment point
                        const void* proof,         // Proof point
                        const void* point,         // Evaluation point
                        const void* value,         // Claimed evaluation
                        const void* srs_g2,        // G2 element from SRS
                        bool* result,              // Verification result
                        LuxCurve curve);

// =============================================================================
// FHE Operations: NTT (Number Theoretic Transform)
// =============================================================================

LuxError lux_ntt_forward(LuxGPU* gpu, uint64_t* data, size_t n, uint64_t modulus);
LuxError lux_ntt_inverse(LuxGPU* gpu, uint64_t* data, size_t n, uint64_t modulus);
LuxError lux_ntt_batch(LuxGPU* gpu, uint64_t** polys, size_t count, size_t n, uint64_t modulus);

// =============================================================================
// FHE Operations: Polynomial Arithmetic
// =============================================================================

// Polynomial multiplication: result = a * b mod (X^n + 1) mod modulus
LuxError lux_poly_mul(LuxGPU* gpu,
                      const uint64_t* a, const uint64_t* b,
                      uint64_t* result, size_t n, uint64_t modulus);

// =============================================================================
// FHE Operations: TFHE
// =============================================================================

// TFHE programmable bootstrap: evaluates the LUT encoded in test_poly on the
// encrypted input. BSK shape: [n_lwe][(k+1)*l][k+1][N] u64. lwe_out length
// is k*N + 1; k = 0 is rejected as INVALID_ARGUMENT. The gadget contract
// B = 2^base_log requires l * base_log <= log2(q); otherwise the bottom
// gadget level collapses to zero.
LuxError lux_tfhe_bootstrap(LuxGPU* gpu,
                            const uint64_t* lwe_in,       // Input LWE [n_lwe + 1]
                            uint64_t* lwe_out,            // Output LWE [k*N + 1]
                            const uint64_t* bsk,          // Bootstrapping key
                            const uint64_t* test_poly,    // Test polynomial (LUT)
                            uint32_t n_lwe,               // Input LWE dimension
                            uint32_t N,                   // GLWE polynomial degree (power of two)
                            uint32_t k,                   // GLWE dimension (>= 1)
                            uint32_t l,                   // Decomposition levels
                            uint32_t base_log,            // Bits per gadget digit (B = 2^base_log)
                            uint64_t q);                  // Modulus

// TFHE key switching: changes LWE key. KSK rows encode an LWE encryption
// (under the OUT key) of -s_{in_idx} * q / B^{level+1}, B = 2^base_log.
LuxError lux_tfhe_keyswitch(LuxGPU* gpu,
                            const uint64_t* lwe_in,       // Input LWE [n_in + 1]
                            uint64_t* lwe_out,            // Output LWE [n_out + 1]
                            const uint64_t* ksk,          // Key switching key
                            uint32_t n_in,                // Input dimension
                            uint32_t n_out,               // Output dimension
                            uint32_t l,                   // Decomposition levels
                            uint32_t base_log,            // Base log
                            uint64_t q);                  // Modulus

// Blind rotation: rotates polynomial accumulator by encrypted amount.
// Same BSK shape and gadget contract as lux_tfhe_bootstrap.
LuxError lux_blind_rotate(LuxGPU* gpu,
                          uint64_t* acc,                  // Accumulator GLWE [(k+1) * N]
                          const uint64_t* bsk,            // Bootstrapping key
                          const uint64_t* lwe_a,          // LWE 'a' coefficients [n_lwe]
                          uint32_t n_lwe,                 // LWE dimension
                          uint32_t N,                     // GLWE polynomial degree (power of two)
                          uint32_t k,                     // GLWE dimension (>= 1)
                          uint32_t l,                     // Decomposition levels
                          uint32_t base_log,              // Bits per gadget digit (B = 2^base_log)
                          uint64_t q);                    // Modulus

// =============================================================================
// FHE Helpers — small inspectors and parameter validators exposed so that
// callers can pre-check inputs before dispatching to the heavy ops above.
// Each helper is stateless and constant-time over its inputs.
// =============================================================================

// Returns true iff N is a power of two in (0, 2^20]. Matches the validation
// inside lux_tfhe_bootstrap / lux_blind_rotate.
bool lux_fhe_is_valid_N(uint32_t N);

// Returns true iff (l, base_log) satisfies the gadget contract on a 64-bit
// modulus q: l in [1, 64], base_log in [1, 64], l*base_log <= 64. The bottom
// gadget level q / B^l collapses to zero when l*base_log >= 64.
bool lux_fhe_is_valid_gadget(uint32_t l, uint32_t base_log);

// Returns true iff the full TFHE-AP PBS parameter set is well-formed:
// k >= 1, N a power of two in (0, 2^20], gadget contract holds, q != 0.
bool lux_fhe_is_valid_pbs(uint32_t n_lwe, uint32_t N, uint32_t k,
                          uint32_t l, uint32_t base_log, uint64_t q);

// Total BSK length in u64 words: n_lwe * (k+1) * l * (k+1) * N.
// Returns 0 if the parameters fail lux_fhe_is_valid_pbs.
size_t lux_fhe_bsk_words(uint32_t n_lwe, uint32_t N, uint32_t k, uint32_t l);

// KSK length in u64 words: n_in * l * (n_out + 1).
// Returns 0 if any of (n_in, n_out, l, base_log) is degenerate.
size_t lux_fhe_ksk_words(uint32_t n_in, uint32_t n_out,
                          uint32_t l, uint32_t base_log);

// Output LWE length for sample-extract: k*N + 1.
// Returns 0 if k = 0 or N is not a power of two.
size_t lux_fhe_lwe_out_words(uint32_t N, uint32_t k);

// Accumulator GLWE length: (k+1) * N.
// Returns 0 if k = 0 or N is not a power of two.
size_t lux_fhe_acc_words(uint32_t N, uint32_t k);

// Suggested base_log for a given l on a 64-bit modulus q: floor(log2(q) / l)
// clamped to [1, 64]. Returns 0 when l = 0 or q = 0.
uint32_t lux_fhe_suggest_base_log(uint32_t l, uint64_t q);

// Signed-digit decomposition of one u64 value at gadget level under base_log.
// Returns the centered digit (range [-2^{base_log-1}, 2^{base_log-1})).
// Helper exposed so callers can build BSK / KSK fixtures with the exact
// gadget encoding the bootstrap consumes.
//
// IMPORTANT: this is the legacy per-digit form. It extracts each digit
// INDEPENDENTLY (no carry propagation), so for typical inputs the per-digit
// residue can be as large as q/B. For numerically-stable PBS / keyswitch use
// lux_fhe_signed_decomp_all below, which carry-propagates and bounds the
// total residue at q/B^l.
int64_t lux_fhe_signed_decomp_digit(uint64_t value,
                                     uint32_t level, uint32_t base_log);

// Carry-propagating signed-radix decomposition. Writes l digits into out[],
// top-down: out[0] has gadget weight q/B (largest), out[l-1] has weight
// q/B^l (smallest). |out[lvl]| <= B/2. Aggregate approximation error is
// bounded by q/B^l, matching OpenFHE's SignedDigitDecompose. Returns false
// (and leaves out[] unchanged) if (l, base_log) fail lux_fhe_is_valid_gadget.
bool lux_fhe_signed_decomp_all(uint64_t value, uint32_t l, uint32_t base_log,
                                int64_t* out);

// Compute a_tilde = round(a * 2N / q) mod 2N (the rotation amount used by the
// blind-rotation loop). Exposes the exact rounding the implementation uses.
uint32_t lux_fhe_compute_a_tilde(uint64_t a, uint32_t N, uint64_t q);

// Encode plaintext m ∈ [0, modulus) as Δ · m mod q where Δ = q / modulus.
// Test-vector helper to keep callers from re-implementing the same encoding
// inconsistently across the test suite.
uint64_t lux_fhe_encode_message(uint64_t m, uint64_t modulus, uint64_t q);

// Decode an LWE phase to its nearest multiple of Δ = q / modulus, returning
// the message in [0, modulus). Inverse of lux_fhe_encode_message under noise
// up to Δ/2.
uint64_t lux_fhe_decode_phase(uint64_t phase, uint64_t modulus, uint64_t q);

// Returns the canonical "plateau" test polynomial used by the FHE test
// suite: coefficients in [N/4, 3N/4) take value Delta, all other slots are
// zero. Writes N words into out. Returns false if N is not a valid PBS N.
// Use to drive bootstrap correctness tests with a wide noise margin.
bool lux_fhe_test_poly_plateau(uint32_t N, uint64_t Delta, uint64_t* out);

// Returns the canonical "half-plane" test polynomial: 0 for i < N/2, Delta
// for i >= N/2. Conventional TFHE LUT for a single bit; sensitive to
// noise at the N/2 boundary.
bool lux_fhe_test_poly_half(uint32_t N, uint64_t Delta, uint64_t* out);

// Returns gadget[lvl] = q >> ((lvl+1) * base_log). Convenience that mirrors
// the bootstrap and keyswitch internal gadget construction exactly.
// Returns 0 on invalid (l, base_log) — note this matches the contract that
// the bottom gadget collapses to 0 when l*base_log >= 64.
uint64_t lux_fhe_gadget_value(uint32_t level, uint32_t base_log, uint64_t q);

// Reconstruct val ≈ Σ digit[lvl] · gadget[lvl] mod q, in canonical Z_q.
// `digits` is l-long, top-down, signed. Returns 0 on validation failure.
// The reconstruction error |reconstructed - val| is bounded by q/B^l for
// digits returned from lux_fhe_signed_decomp_all.
uint64_t lux_fhe_gadget_reconstruct(const int64_t* digits, uint32_t l,
                                     uint32_t base_log, uint64_t q);

// Total decomp scratch length in i64 words: (k+1) * l * N. Mirrors the
// internal scratch the blind-rotation step allocates per AP iteration.
// Returns 0 on validation failure.
size_t lux_fhe_decomp_words(uint32_t N, uint32_t k, uint32_t l);

// Validate KSK-shape parameters independently of PBS-shape parameters.
// Returns true iff (n_in, n_out, l, base_log) is well-formed and q != 0.
bool lux_fhe_is_valid_keyswitch(uint32_t n_in, uint32_t n_out, uint32_t l,
                                 uint32_t base_log, uint64_t q);

// Convenience: returns the LWE-input length for keyswitch = n_in + 1, or 0.
size_t lux_fhe_keyswitch_in_words(uint32_t n_in);

// Convenience: returns the LWE-output length for keyswitch = n_out + 1, or 0.
size_t lux_fhe_keyswitch_out_words(uint32_t n_out);

// Returns the current FHE ABI revision so callers can refuse to load a
// plugin compiled against an older bootstrap signature.
uint32_t lux_fhe_abi_revision(void);

// =============================================================================
// ZK Primitives: Field Elements and High-Level Operations
// =============================================================================

// BN254 scalar field element (Fr) - 256-bit integer in 4 x 64-bit limbs
// Represents elements of the scalar field of BN254 curve
typedef struct {
    uint64_t limbs[4];
} LuxFr256;

// Poseidon2 compression: out[i] = Poseidon2(left[i], right[i])
// Poseidon2 is an algebraic hash function optimized for ZK circuits.
LuxError lux_gpu_poseidon2(LuxGPU* gpu,
                           LuxFr256* out,
                           const LuxFr256* left,
                           const LuxFr256* right,
                           size_t n);

// Merkle tree root computation using Poseidon2 hash
// Computes root from n leaves (pads to next power of 2 internally)
LuxError lux_gpu_merkle_root(LuxGPU* gpu,
                             LuxFr256* out,
                             const LuxFr256* leaves,
                             size_t n);

// Pedersen-style commitment: out[i] = Poseidon2(Poseidon2(value, blinding), salt)
// Suitable for hiding commitments in ZK protocols
LuxError lux_gpu_commitment(LuxGPU* gpu,
                            LuxFr256* out,
                            const LuxFr256* values,
                            const LuxFr256* blindings,
                            const LuxFr256* salts,
                            size_t n);

// Nullifier derivation: out[i] = Poseidon2(Poseidon2(key, commitment), index)
// Used to prevent double-spending in ZK protocols
LuxError lux_gpu_nullifier(LuxGPU* gpu,
                           LuxFr256* out,
                           const LuxFr256* keys,
                           const LuxFr256* commitments,
                           const LuxFr256* indices,
                           size_t n);

// =============================================================================
// Crypto Operations: Post-Quantum Signatures
// =============================================================================

// ML-DSA-65 (FIPS 204, CRYSTALS-Dilithium) batch signature verification
// pubkeys: array of public keys (1952 bytes each)
// messages: array of message hashes (64 bytes each)
// signatures: array of signatures (3360 bytes each, padded)
// results: output boolean array (1=valid, 0=invalid)
LuxError lux_gpu_mldsa_verify_batch(LuxGPU* gpu,
                                    const uint8_t* const* pubkeys,
                                    const uint8_t* const* messages,
                                    const uint8_t* const* signatures,
                                    bool* results,
                                    size_t count);

// ML-KEM-768 (FIPS 203, CRYSTALS-Kyber) batch decapsulation
// secret_keys: array of decapsulation keys (2400 bytes each)
// ciphertexts: array of ciphertexts (1088 bytes each)
// shared_secrets: output array of shared secrets (32 bytes each)
LuxError lux_gpu_mlkem_decapsulate_batch(LuxGPU* gpu,
                                         const uint8_t* const* secret_keys,
                                         const uint8_t* const* ciphertexts,
                                         uint8_t** shared_secrets,
                                         size_t count);

// SLH-DSA (FIPS 205, SPHINCS+) batch signature verification
// pubkeys: array of public keys (32 bytes each for SHAKE-128f)
// messages: array of message hashes (32 bytes each)
// signatures: array of signatures (up to 17088 bytes each)
LuxError lux_gpu_slhdsa_verify_batch(LuxGPU* gpu,
                                     const uint8_t* const* pubkeys,
                                     const uint8_t* const* messages,
                                     const uint8_t* const* signatures,
                                     bool* results,
                                     size_t count);

// =============================================================================
// Crypto Operations: Threshold Signatures
// =============================================================================

// Ringtail lattice-based threshold partial signing
// shares: array of secret shares (1024 bytes each, 256 int32 coefficients)
// messages: array of message hashes (32 bytes each)
// partial_sigs: output partial signatures (1024 bytes each)
LuxError lux_gpu_ringtail_partial_sign_batch(LuxGPU* gpu,
                                             const uint8_t* const* shares,
                                             const uint8_t* const* messages,
                                             uint8_t** partial_sigs,
                                             size_t count);

// Ringtail threshold combine: merge k partial sigs into one
// partial_sigs: array of partial signatures [count * threshold]
// lagrange_coeffs: Lagrange interpolation coefficients [count * threshold]
// combined_sigs: output combined signatures [count]
LuxError lux_gpu_ringtail_combine_batch(LuxGPU* gpu,
                                        const uint8_t* const* partial_sigs,
                                        const int32_t* lagrange_coeffs,
                                        uint8_t** combined_sigs,
                                        size_t threshold,
                                        size_t count);

// FROST threshold Schnorr partial signature verification
// commitments: participant commitments (66 bytes each)
// signatures: partial signature scalars (32 bytes each)
// pubkeys: public key shares (33 bytes each)
// challenges: pre-computed c*lambda_i scalars (32 bytes each)
LuxError lux_gpu_frost_partial_verify_batch(LuxGPU* gpu,
                                            const uint8_t* const* commitments,
                                            const uint8_t* const* signatures,
                                            const uint8_t* const* pubkeys,
                                            const uint8_t* const* challenges,
                                            bool* results,
                                            size_t count);

// CGGMP21 threshold ECDSA partial signing
// inputs: k_share[32] || chi_share[32] || msg_hash[32] || gamma_share[32] per entry
// r_x: x-coordinate of combined nonce R (32 bytes)
// partial_sigs: output sigma_i values (32 bytes each)
LuxError lux_gpu_cggmp21_partial_sign_batch(LuxGPU* gpu,
                                            const uint8_t* const* inputs,
                                            const uint8_t* r_x,
                                            uint8_t** partial_sigs,
                                            size_t count);

// =============================================================================
// Crypto Operations: Ed25519 / sr25519
// =============================================================================

// Ed25519 batch signature verification
// pubkeys: 32-byte compressed points
// messages: 64-byte pre-computed H(R||A||M), reduced mod L by host
// signatures: 64-byte signatures (R[32] || S[32])
LuxError lux_gpu_ed25519_verify_batch(LuxGPU* gpu,
                                      const uint8_t* const* pubkeys,
                                      const uint8_t* const* messages,
                                      const uint8_t* const* signatures,
                                      bool* results,
                                      size_t count);

// sr25519 (Schnorrkel/Ristretto255) batch signature verification
// pubkeys: 32-byte Ristretto255 compressed points
// messages: 64-byte pre-computed transcript hashes
// signatures: 64-byte signatures (R[32] || s[32])
LuxError lux_gpu_sr25519_verify_batch(LuxGPU* gpu,
                                      const uint8_t* const* pubkeys,
                                      const uint8_t* const* messages,
                                      const uint8_t* const* signatures,
                                      bool* results,
                                      size_t count);

// =============================================================================
// ML steel primitives (ABI v10): GEMM, FlashAttention, Conv2D
// =============================================================================
//
// Brand-neutral surface — no `lux_` prefix. Each function dispatches
// through the active backend's op_gemm / op_attention / op_conv vtbl
// slot. NULL slot returns LUX_ERROR_NOT_SUPPORTED (the canonical case
// for CPU, Metal, and WebGPU today — only CUDA has scoped launchers).
//
// Buffers are HOST pointers; the backend stages H2D / D2H exactly like
// the FHE/NTT host-pointer surface above.

// Single-precision GEMM (row-major):
//   C[M x N] = alpha * A[M x K] @ B[K x N] + beta * C[M x N]
LuxError gpu_gemm(LuxGPU* gpu,
                  const float* a, const float* b, float* c,
                  float alpha, float beta,
                  uint32_t M, uint32_t N, uint32_t K);

// FlashAttention forward (FP32). Online-softmax tile pipeline, O(N)
// scratch. Layout for Q / K / V / output: [B, H, S, D] row-major.
//   - scale = 1/sqrt(D) (caller-precomputed)
//   - lse may be NULL (skip log-sum-exp output); when non-NULL shape is
//     [B, H, S].
//   - is_causal masks j > i in the softmax (standard decoder attention).
LuxError gpu_attention(LuxGPU* gpu,
                       const float* q, const float* k, const float* v,
                       float* output, float* lse,
                       float scale,
                       uint32_t batch_size, uint32_t num_heads,
                       uint32_t seq_len, uint32_t head_dim,
                       bool is_causal);

// Tiled 2-D convolution (FP32, NCHW).
//   input:  [batch_size, in_channels,  in_height,  in_width]
//   weight: [out_channels, in_channels, kernel_h, kernel_w]
//   bias:   [out_channels]  (may be NULL)
//   output: [batch_size, out_channels, out_height, out_width] (caller-allocated)
// Output shape:
//   out_h = (in_h + 2*pad_h - dilation_h*(kernel_h-1) - 1) / stride_h + 1
//   out_w = analogous
LuxError gpu_conv2d(LuxGPU* gpu,
                    const float* input, const float* weight, const float* bias,
                    float* output,
                    uint32_t batch_size,
                    uint32_t in_channels, uint32_t out_channels,
                    uint32_t in_height, uint32_t in_width,
                    uint32_t kernel_h, uint32_t kernel_w,
                    uint32_t stride_h, uint32_t stride_w,
                    uint32_t pad_h, uint32_t pad_w,
                    uint32_t dilation_h, uint32_t dilation_w);

// =============================================================================
// Stream/Event Management
// =============================================================================

LuxStream* lux_stream_create(LuxGPU* gpu);
void lux_stream_destroy(LuxStream* stream);
LuxError lux_stream_sync(LuxStream* stream);

LuxEvent* lux_event_create(LuxGPU* gpu);
void lux_event_destroy(LuxEvent* event);
LuxError lux_event_record(LuxEvent* event, LuxStream* stream);
LuxError lux_event_wait(LuxEvent* event, LuxStream* stream);
float lux_event_elapsed(LuxEvent* start, LuxEvent* end);

#ifdef __cplusplus
}
#endif

#endif // LUX_GPU_H
