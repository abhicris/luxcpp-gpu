// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Canonical host-side BLS12-381 pairing surface.
//
// Decomplection note (Hickey):
//   Pairing / KZG-verify / KZG-open are *one* concept (a pairing equation
//   over Fp12). Every backend used to declare its own NOT_SUPPORTED stub for
//   the same op. That's complecting "where the bytes live" with "what the
//   algorithm does". This header provides the single algorithmic surface;
//   every backend (CPU, Metal, CUDA, WebGPU) calls into the same functions.
//
//   The reduction "GPU backend talks to blst on host" is the deliberate
//   composition:
//     * G1/G2 add and scalar mul        → batch-parallel, run on GPU.
//     * Miller loop + Fp12 reduction    → sequential O(log r) Fp12 squarings
//                                          and Fp12 multiplications, fastest
//                                          on a single host core with blst's
//                                          x86_64/aarch64 assembly. No GPU
//                                          backend approaches blst's per-pair
//                                          latency for a single pairing.
//     * Final exponentiation            → same — single-thread sequential.
//
//   Production wisdom (cf. crypto/bls/cpp/bls_pairing.cpp): all consensus
//   BLS verification on Lux already runs through blst. The "GPU pairing
//   primitive" simply needs to ship the same answer the rest of the stack
//   already trusts. Wrapping blst is the correct fanout.
//
// ABI types are byte-identical to blst's internal representation:
//
//   LuxFp384         = blst_fp                  (Montgomery form, 6×u64)
//   LuxFp2_381       = blst_fp2                 (c0, c1 each blst_fp)
//   LuxG1Affine381   = blst_p1_affine + (infinity u32, _pad u32)
//   LuxG2Affine381   = blst_p2_affine + (infinity u32, _pad u32)
//   LuxFp12_381      = blst_fp12                (6 × Fp2 in c0‖c1 fp6 order)
//
//   The trailing `(infinity, _pad)` words on the affine ABI types are
//   discarded when crossing into blst: the affine pointer is reinterpret-
//   cast as `blst_p{1,2}_affine` (which is just x ‖ y) and the infinity flag
//   is consulted separately on the ABI side.
//
//   blst represents affine identity by (x=0, y=0). The ABI carries an
//   explicit `infinity` flag so the producer doesn't have to inject a sentinel
//   into the field representation. We materialize the all-zero affine
//   *only* when the infinity flag is set, which agrees with blst's
//   `blst_p{1,2}_affine_is_inf` convention.
//
// Subgroup checks:
//   `blst_p1_affine_in_g1` and `blst_p2_affine_in_g2` run the canonical
//   cofactor/endomorphism subgroup test (Bowe 2019 for G2). EVERY pairing
//   input goes through this. Off-subgroup points → INVALID_ARGUMENT.
//   This is non-negotiable: pairing of a G2-cofactor-residue with a real
//   sig forges signatures in BLS aggregate schemes (rogue-key class).
//
// Constant-time:
//   blst's pairing and Fp12 ops are constant-time in their secret inputs.
//   This header introduces no data-dependent branches on secret data; the
//   only conditionals are on (a) the input-validation flags (infinity,
//   subgroup-membership) which are not secret, and (b) batch length which
//   is public by definition of the API.

#pragma once

#include "lux/gpu/backend_plugin.h"
#include "lux/gpu/crypto.h"

#include <cstddef>
#include <cstdint>

namespace lux {
namespace bls12_381 {

// ---- size pins (matched to the blst struct sizes) -----------------------------

constexpr std::size_t kFpBytes     = 48;            // 6 × u64
constexpr std::size_t kFp2Bytes    = 2 * kFpBytes;  // 96
constexpr std::size_t kFp12Bytes   = 12 * kFpBytes; // 576
constexpr std::size_t kG1AffBytes  = 2 * kFpBytes;  // 96  (blst_p1_affine)
constexpr std::size_t kG2AffBytes  = 2 * kFp2Bytes; // 192 (blst_p2_affine)
constexpr std::size_t kG1JacBytes  = 3 * kFpBytes;  // 144 (blst_p1)
constexpr std::size_t kG2JacBytes  = 3 * kFp2Bytes; // 288 (blst_p2)

// Compile-time sanity: ABI Fp/Fp2/Fp12 sizes must match the blst layout, so
// every reinterpret_cast in this module is byte-stable. If anyone reshapes
// LuxFp384 / LuxFp2_381 / LuxFp12_381 these static_asserts will fail at the
// next compile, which is the correct place to catch the regression.
static_assert(sizeof(LuxFp384)       == kFpBytes,    "LuxFp384 must be 6×u64");
static_assert(sizeof(LuxFp2_381)     == kFp2Bytes,   "LuxFp2_381 must be 12×u64");
static_assert(sizeof(LuxFp12_381)    == kFp12Bytes,  "LuxFp12_381 must be 72×u64");
static_assert(sizeof(LuxG1Affine381) == kG1AffBytes + sizeof(uint64_t),
              "LuxG1Affine381 layout: x ‖ y ‖ (infinity,_pad)");
static_assert(sizeof(LuxG2Affine381) == kG2AffBytes + sizeof(uint64_t),
              "LuxG2Affine381 layout: x ‖ y ‖ (infinity,_pad)");
static_assert(sizeof(LuxG1Projective381) == kG1JacBytes, "LuxG1Projective381 = 3×Fp");
static_assert(sizeof(LuxG2Projective381) == kG2JacBytes, "LuxG2Projective381 = 3×Fp2");

// ---- canonical ops ------------------------------------------------------------

// Pairing reduction:
//   out_fp12 ← finalExp( ∏_{i=0}^{n-1}  miller( g2[i], g1[i] ) ).
//
// Both input arrays are the ABI affine layouts. Behavior:
//   n == 0                  → out = Fp12::one(), return OK.
//   any g1[i].infinity = 1  → that pairing term is e(0,Q) = 1 (skipped from
//                             the product). Same for g2[i].infinity.
//   off-subgroup g1[i]      → INVALID_ARGUMENT.
//   off-subgroup g2[i]      → INVALID_ARGUMENT.
//
// Cost: 1 miller + 1 fp12_mul per non-identity pair, plus 1 final_exp.
// Thread-safe; reentrant.
LuxBackendError pairing(const void* g1_aff,
                        const void* g2_aff,
                        void*       out_fp12,
                        std::size_t n) noexcept;

// KZG open (BLS12-381). Same signature as the dispatcher op_kzg_open.
//   coeffs : LuxScalar256[degree]   (canonical bytes, little-endian Fr)
//   srs    : LuxG1Affine381[degree-1]  G1 SRS up to degree-1 (compressed-affine ABI)
//   point  : LuxScalar256             evaluation point z
//   proof  : LuxG1Projective381 (out) [(p(x)-p(z))/(x-z)]_1
//
// Implementation:
//   q(x) = (p(x) - p(z)) / (x - z) is computed by synthetic division.
//   π = ∑ q_i [s^i]_1, evaluated as a Pippenger MSM via blst's
//   `blst_p1s_mult_pippenger` on the produced quotient coefficients.
LuxBackendError kzg_open(const void* coeffs,
                         const void* srs,
                         const void* point,
                         void*       proof,
                         std::size_t degree,
                         int         curve_type) noexcept;

// KZG verify (BLS12-381). Evaluates the standard pairing equation:
//   e( C − [y]_1 , [1]_2 ) ?= e( π , [s]_2 − [z]_2 )
// returning true iff it holds.
//
//   commitment : LuxG1Affine381        commitment C in affine
//   proof      : LuxG1Affine381        opening proof π in affine
//   point      : LuxScalar256          evaluation point z
//   value      : LuxScalar256          claimed evaluation y = p(z)
//   srs_g2     : LuxG2Affine381[2]     {[1]_2, [s]_2} from the SRS
//   *result    : true on accept, false on reject
//
// G1/G2 inputs are subgroup-checked. False on subgroup failure (NOT
// INVALID_ARGUMENT — the caller may legitimately feed adversarial inputs
// here; the contract is "verify returns true iff signature is valid",
// not "verify returns INVALID_ARG when the bytes are off-subgroup").
LuxBackendError kzg_verify(const void* commitment,
                           const void* proof,
                           const void* point,
                           const void* value,
                           const void* srs_g2,
                           bool*       result,
                           int         curve_type) noexcept;

// G2 affine add: out[i] = a[i] + b[i] (projective→affine via final blst_p2_to_affine).
// Subgroup-checked on both operands; off-subgroup → INVALID_ARGUMENT.
//
// All-projective variant: out[i] = a[i] + b[i] when input is Jacobian (no
// affine→projective lift), used by op_bls12_381_add(is_g2=true).
LuxBackendError g2_add_projective(const void* a,
                                  const void* b,
                                  void*       out,
                                  std::size_t n) noexcept;

// G2 scalar mul: out[i] = scalar[i] · point[i]. point[i] is LuxG2Projective381,
// scalar[i] is LuxScalar256 (256-bit, little-endian, < r). Output is
// LuxG2Projective381. blst's blst_p2_mult is used (constant-time Montgomery
// ladder).
LuxBackendError g2_scalar_mul_projective(const void* points,
                                         const void* scalars,
                                         void*       out,
                                         std::size_t n) noexcept;

// ---- generator + zero materializers (helpful for backends that need them) -----

// Fill `out` with LuxFp12 Montgomery-form 1 (the pairing identity).
void fp12_one(void* out) noexcept;

// Fill `out` with the canonical G2 generator (compressed-decoded blst form,
// then converted to LuxG2Affine381). Used by tests.
void g2_generator_affine(void* out) noexcept;

// Subgroup check on a raw 96-byte G1 affine blob (x ‖ y, blst layout). The
// infinity flag is consulted by the caller.
bool g1_in_subgroup(const void* g1_aff_xy) noexcept;

// Subgroup check on a raw 192-byte G2 affine blob (x ‖ y, blst layout).
bool g2_in_subgroup(const void* g2_aff_xy) noexcept;

}  // namespace bls12_381
}  // namespace lux
