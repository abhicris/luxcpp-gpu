// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Canonical host-side BLS12-381 pairing implementation (blst-backed).
//
// See bls12_381_host.hpp for the architectural rationale. This translation
// unit is the SINGLE place in the GPU stack where blst is called. CPU,
// Metal, and CUDA backends all funnel through here.
//
// Why blst?
//   * Production canonical. Every consensus layer (cevm, quasar) already
//     trusts blst's pairing output.
//   * Constant-time. Pairing inputs in a few flows (sig aggregation) touch
//     secret-derived randomness; blst's asm path avoids data-dependent
//     branches and table lookups.
//   * Audited. Three independent reviews (Sigma Prime '20, Trail of Bits '21,
//     NCC '22).
//
// Threat model:
//   * Adversarial G2 inputs. Without subgroup check, an attacker can craft
//     a G2 element of small order outside the prime subgroup and forge
//     aggregate signatures (rogue-key class). We call
//     blst_p{1,2}_affine_in_g{1,2} on EVERY input.
//   * Identity confusion. Affine (0, 0) with blst is the formal point at
//     infinity. The ABI distinguishes via the `infinity` flag word so a
//     producer can't smuggle a zero affine in as a non-identity point —
//     and conversely we never feed a "real" (0,0) to blst because no
//     such affine exists on the curve.
//
// Failure semantics:
//   * INVALID_ARGUMENT  → null pointer or off-subgroup G1/G2 input
//                          (these are programmer / Sybil errors, not
//                           runtime-recoverable; the pairing didn't run).
//   * NOT_SUPPORTED     → wrong curve_type (KZG ops only accept BLS12-381).
//   * OK                → blst returned a value; bytes written to `out`.
//
// Performance baseline (M2 Pro, single core, blst 0.3.11):
//   single pairing  ≈ 1.0 ms   (miller + final_exp)
//   final_exp alone ≈ 0.7 ms
//   miller alone    ≈ 0.3 ms
//   batched n-pair  ≈ 0.3 ms · n + 0.7 ms        (one final_exp amortized)

#include "bls12_381_host.hpp"

#include <blst.h>

#include <cstring>
#include <new>
#include <vector>

namespace lux {
namespace bls12_381 {

namespace {

// --------------------------------------------------------------------------
// blst <-> Lux ABI bridges.
//
// All ABI structs share blst's Fp layout (Montgomery, 6 × u64 little-endian
// limb order). Affine ABI types append `(infinity u32, _pad u32)`; we either
// (a) strip those eight bytes by casting through `(const uint8_t*)` + offset
// (when calling blst), or (b) consult the `infinity` field directly
// (when deciding whether to short-circuit). No conversion of the field-limb
// payload is required.
// --------------------------------------------------------------------------

inline const blst_p1_affine* as_blst_p1_aff(const LuxG1Affine381* p) noexcept {
    // The first 96 bytes of LuxG1Affine381 are { x[6], y[6] } in blst order.
    return reinterpret_cast<const blst_p1_affine*>(p);
}

inline const blst_p2_affine* as_blst_p2_aff(const LuxG2Affine381* p) noexcept {
    // The first 192 bytes of LuxG2Affine381 are { x{c0,c1}, y{c0,c1} } in
    // blst order.
    return reinterpret_cast<const blst_p2_affine*>(p);
}

[[maybe_unused]] inline const blst_p1* as_blst_p1(const LuxG1Projective381* p) noexcept {
    return reinterpret_cast<const blst_p1*>(p);
}

inline const blst_p2* as_blst_p2(const LuxG2Projective381* p) noexcept {
    return reinterpret_cast<const blst_p2*>(p);
}

[[maybe_unused]] inline blst_p1* as_blst_p1_mut(LuxG1Projective381* p) noexcept {
    return reinterpret_cast<blst_p1*>(p);
}

inline blst_p2* as_blst_p2_mut(LuxG2Projective381* p) noexcept {
    return reinterpret_cast<blst_p2*>(p);
}

[[maybe_unused]] inline blst_fp12* as_blst_fp12_mut(void* p) noexcept {
    return reinterpret_cast<blst_fp12*>(p);
}

// Fp12::one() in Montgomery form. blst exposes blst_fp12_one() but it
// returns a const pointer; we copy through this helper so callers can hand
// us any byte target.
void write_fp12_one(void* out) noexcept {
    const blst_fp12* one = blst_fp12_one();
    std::memcpy(out, one, sizeof(blst_fp12));
}

// Check infinity bit on either G1 or G2 affine ABI struct without depending
// on the type. Both layouts place the flag at offset (2 * field_bytes).
inline bool aff_is_infinity_u32(const void* p, std::size_t field_bytes) noexcept {
    const auto* bytes = reinterpret_cast<const uint8_t*>(p);
    uint32_t flag;
    std::memcpy(&flag, bytes + 2 * field_bytes, sizeof(flag));
    return flag != 0;
}

// --------------------------------------------------------------------------
// Scalar helpers (Fr arithmetic via blst_fr).
// --------------------------------------------------------------------------

inline void scalar_to_fr(const LuxScalar256* s, blst_fr* out) noexcept {
    // LuxScalar256 layout: 4 × u64 little-endian, canonical (NOT Montgomery).
    // blst_fr is Montgomery internally; blst_fr_from_uint64 performs the
    // canonical→Montgomery lift.
    blst_fr_from_uint64(out, s->limbs);
}

[[maybe_unused]] inline void fr_to_scalar(const blst_fr* fr, LuxScalar256* out) noexcept {
    blst_uint64_from_fr(out->limbs, fr);
}

// Pack a 256-bit canonical scalar into 32 LE bytes for blst_p{1,2}_mult
// (which wants `const byte*` + nbits).
inline void scalar_to_le_bytes(const LuxScalar256* s, uint8_t out[32]) noexcept {
    for (int i = 0; i < 4; ++i) {
        uint64_t limb = s->limbs[i];
        for (int b = 0; b < 8; ++b) {
            out[i * 8 + b] = static_cast<uint8_t>(limb >> (b * 8));
        }
    }
}

}  // namespace

// --------------------------------------------------------------------------
// Subgroup checks (exposed).
// --------------------------------------------------------------------------

bool g1_in_subgroup(const void* g1_aff_xy) noexcept {
    if (!g1_aff_xy) return false;
    const auto* a = reinterpret_cast<const blst_p1_affine*>(g1_aff_xy);
    // blst_p1_affine_in_g1 returns true for the affine identity (0, 0) and
    // for any prime-order point. Off-curve points fail on_curve first.
    if (!blst_p1_affine_on_curve(a)) return false;
    return blst_p1_affine_in_g1(a);
}

bool g2_in_subgroup(const void* g2_aff_xy) noexcept {
    if (!g2_aff_xy) return false;
    const auto* a = reinterpret_cast<const blst_p2_affine*>(g2_aff_xy);
    if (!blst_p2_affine_on_curve(a)) return false;
    // blst's `blst_p2_affine_in_g2` implements the Bowe (2019) ψ-endomorphism
    // subgroup test in O(1) — see blst src/e2.c. No cofactor multiplication.
    return blst_p2_affine_in_g2(a);
}

// --------------------------------------------------------------------------
// Pairing.
// --------------------------------------------------------------------------

LuxBackendError pairing(const void* g1_aff,
                        const void* g2_aff,
                        void*       out_fp12,
                        std::size_t n) noexcept {
    if (!out_fp12) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;

    // n == 0 → identity. Sole short-circuit before validation: every other
    // path must subgroup-check.
    if (n == 0) {
        write_fp12_one(out_fp12);
        return LUX_BACKEND_OK;
    }

    if (!g1_aff || !g2_aff) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;

    const auto* g1_arr =
        reinterpret_cast<const LuxG1Affine381*>(g1_aff);
    const auto* g2_arr =
        reinterpret_cast<const LuxG2Affine381*>(g2_aff);

    // Validate every input. Off-subgroup → bail with INVALID_ARGUMENT (the
    // caller broke the contract; do NOT produce a value blst-as-oracle would
    // also reject — that would mask the bug).
    for (std::size_t i = 0; i < n; ++i) {
        const bool p_inf = aff_is_infinity_u32(&g1_arr[i], kFpBytes);
        const bool q_inf = aff_is_infinity_u32(&g2_arr[i], kFp2Bytes);
        if (!p_inf) {
            if (!g1_in_subgroup(as_blst_p1_aff(&g1_arr[i]))) {
                return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
            }
        }
        if (!q_inf) {
            if (!g2_in_subgroup(as_blst_p2_aff(&g2_arr[i]))) {
                return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
            }
        }
    }

    // Accumulator: product of n miller-loop outputs over Fp12.
    blst_fp12 acc;
    std::memcpy(&acc, blst_fp12_one(), sizeof(acc));

    bool produced_anything = false;
    for (std::size_t i = 0; i < n; ++i) {
        const bool p_inf = aff_is_infinity_u32(&g1_arr[i], kFpBytes);
        const bool q_inf = aff_is_infinity_u32(&g2_arr[i], kFp2Bytes);
        if (p_inf || q_inf) {
            // e(P, ∞) = e(∞, Q) = 1 — multiply acc by 1, which is a no-op.
            continue;
        }
        blst_fp12 ml;
        // blst_miller_loop(ret, Q, P) — note the order: Q ∈ G2 first.
        blst_miller_loop(&ml, as_blst_p2_aff(&g2_arr[i]),
                              as_blst_p1_aff(&g1_arr[i]));
        if (!produced_anything) {
            acc = ml;
            produced_anything = true;
        } else {
            blst_fp12_mul(&acc, &acc, &ml);
        }
    }

    blst_fp12 final_;
    if (produced_anything) {
        blst_final_exp(&final_, &acc);
    } else {
        // Every pair contained an identity. The product is 1 and final_exp
        // of 1 is 1.
        std::memcpy(&final_, blst_fp12_one(), sizeof(final_));
    }

    std::memcpy(out_fp12, &final_, sizeof(final_));
    return LUX_BACKEND_OK;
}

// --------------------------------------------------------------------------
// KZG (BLS12-381) — open + verify.
// --------------------------------------------------------------------------

LuxBackendError kzg_open(const void* coeffs,
                         const void* srs,
                         const void* point,
                         void*       proof,
                         std::size_t degree,
                         int         curve_type) noexcept {
    // curve_type follows LuxCurve enum: 0 = BLS12-381.
    if (curve_type != 0) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (!coeffs || !srs || !point || !proof) {
        return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    }
    if (degree < 2) {
        // A degree-< 2 polynomial has no non-trivial quotient.
        return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    }

    const auto* c   = reinterpret_cast<const LuxScalar256*>(coeffs);
    const auto* g   = reinterpret_cast<const LuxG1Affine381*>(srs);
    const auto* z   = reinterpret_cast<const LuxScalar256*>(point);

    // ----- 1. Convert coeffs and z to Montgomery-Fr. -----
    std::vector<blst_fr> c_fr(degree);
    for (std::size_t i = 0; i < degree; ++i) {
        scalar_to_fr(&c[i], &c_fr[i]);
    }
    blst_fr z_fr;
    scalar_to_fr(z, &z_fr);

    // ----- 2. Synthetic division: q(x) = (p(x) - p(z)) / (x - z). -----
    // Standard Horner-form recurrence: starting from high coefficient, drop
    // into a running tail q[i] and propagate. degree = n means
    // p(x) has degree n-1, so q(x) has degree n-2.
    std::vector<blst_fr> q_fr(degree - 1);
    blst_fr remainder = c_fr[degree - 1];
    for (std::size_t i = degree - 1; i-- > 0; ) {
        q_fr[i] = remainder;
        blst_fr_mul(&remainder, &remainder, &z_fr);
        blst_fr_add(&remainder, &remainder, &c_fr[i]);
    }
    // remainder is now p(z); we discard it (caller has it separately).

    // ----- 3. π = ∑_{i=0}^{degree-2} q_i · [s^i]_1.   Pippenger via blst. -----
    const std::size_t q_n = degree - 1;

    // Pack scalars as LE-byte arrays for blst_p1s_mult_pippenger.
    std::vector<uint8_t>           scalar_bytes(q_n * 32);
    std::vector<const uint8_t*>    scalar_ptrs (q_n);
    std::vector<const blst_p1_affine*> point_ptrs(q_n);
    for (std::size_t i = 0; i < q_n; ++i) {
        // Convert blst_fr Montgomery → canonical scalar (32 LE bytes).
        uint64_t limbs[4];
        blst_uint64_from_fr(limbs, &q_fr[i]);
        for (size_t j = 0; j < 4; ++j) {
            for (size_t b = 0; b < 8; ++b) {
                scalar_bytes[i * 32 + j * 8 + b] =
                    static_cast<uint8_t>(limbs[j] >> (b * 8));
            }
        }
        scalar_ptrs[i] = &scalar_bytes[i * 32];
        point_ptrs[i]  = as_blst_p1_aff(&g[i]);
    }

    blst_p1 result;
    if (q_n == 1) {
        // Pippenger fast path: one scalar mul.
        blst_p1 base;
        blst_p1_from_affine(&base, point_ptrs[0]);
        blst_p1_mult(&result, &base, scalar_ptrs[0], 255);
    } else {
        // blst_p1s_mult_pippenger requires a scratch buffer sized via
        // blst_p1s_mult_pippenger_scratch_sizeof(n_points). The result is
        // produced in Jacobian.
        const size_t scratch_n =
            blst_p1s_mult_pippenger_scratch_sizeof(q_n) / sizeof(limb_t);
        std::vector<limb_t> scratch(scratch_n);
        blst_p1s_mult_pippenger(
            &result, point_ptrs.data(), q_n,
            scalar_ptrs.data(), 255,
            scratch.data());
    }

    // Write LuxG1Projective381 (which is byte-identical to blst_p1).
    auto* out_p = reinterpret_cast<LuxG1Projective381*>(proof);
    std::memcpy(out_p, &result, sizeof(result));
    return LUX_BACKEND_OK;
}

LuxBackendError kzg_verify(const void* commitment,
                           const void* proof,
                           const void* point,
                           const void* value,
                           const void* srs_g2,
                           bool*       result,
                           int         curve_type) noexcept {
    if (curve_type != 0) return LUX_BACKEND_ERROR_NOT_SUPPORTED;
    if (!commitment || !proof || !point || !value || !srs_g2 || !result) {
        return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    }

    const auto* C   = reinterpret_cast<const LuxG1Affine381*>(commitment);
    const auto* pi  = reinterpret_cast<const LuxG1Affine381*>(proof);
    const auto* z   = reinterpret_cast<const LuxScalar256*>(point);
    const auto* y   = reinterpret_cast<const LuxScalar256*>(value);
    const auto* g2s = reinterpret_cast<const LuxG2Affine381*>(srs_g2);

    // ----- Subgroup-check every input. -----
    const bool C_inf = aff_is_infinity_u32(C, kFpBytes);
    const bool pi_inf = aff_is_infinity_u32(pi, kFpBytes);
    if (!C_inf && !g1_in_subgroup(as_blst_p1_aff(C)))   { *result = false; return LUX_BACKEND_OK; }
    if (!pi_inf && !g1_in_subgroup(as_blst_p1_aff(pi))) { *result = false; return LUX_BACKEND_OK; }
    // SRS has two G2 points: [1]_2 (generator) and [s]_2.
    for (int i = 0; i < 2; ++i) {
        const bool inf = aff_is_infinity_u32(&g2s[i], kFp2Bytes);
        if (!inf && !g2_in_subgroup(as_blst_p2_aff(&g2s[i]))) {
            *result = false;
            return LUX_BACKEND_OK;
        }
    }

    // ----- Compute lhs G1 = C - [y]_1 (using blst_p1 generator) -----
    blst_fr y_fr;
    scalar_to_fr(y, &y_fr);

    // Convert Fr → LE bytes for blst_p1_mult.
    uint8_t y_bytes[32];
    {
        uint64_t limbs[4];
        blst_uint64_from_fr(limbs, &y_fr);
        for (int j = 0; j < 4; ++j) {
            for (int b = 0; b < 8; ++b) {
                y_bytes[j * 8 + b] = static_cast<uint8_t>(limbs[j] >> (b * 8));
            }
        }
    }

    blst_p1 g1_gen;
    blst_p1_from_affine(&g1_gen, blst_p1_affine_generator());
    blst_p1 y_g1;
    blst_p1_mult(&y_g1, &g1_gen, y_bytes, 255);

    blst_p1 c_proj;
    if (C_inf) {
        // Affine-identity lift: blst_p1 representing infinity has z=0.
        std::memset(&c_proj, 0, sizeof(c_proj));
    } else {
        blst_p1_from_affine(&c_proj, as_blst_p1_aff(C));
    }
    blst_p1 lhs_proj;
    {
        blst_p1 neg_y_g1 = y_g1;
        blst_p1_cneg(&neg_y_g1, /*cbit=*/true);
        blst_p1_add_or_double(&lhs_proj, &c_proj, &neg_y_g1);
    }
    blst_p1_affine lhs_aff;
    blst_p1_to_affine(&lhs_aff, &lhs_proj);

    // ----- Compute rhs G2 = [s]_2 - [z]_2 -----
    blst_fr z_fr;
    scalar_to_fr(z, &z_fr);
    uint8_t z_bytes[32];
    {
        uint64_t limbs[4];
        blst_uint64_from_fr(limbs, &z_fr);
        for (int j = 0; j < 4; ++j) {
            for (int b = 0; b < 8; ++b) {
                z_bytes[j * 8 + b] = static_cast<uint8_t>(limbs[j] >> (b * 8));
            }
        }
    }

    blst_p2 g2_gen;
    blst_p2_from_affine(&g2_gen, blst_p2_affine_generator());
    blst_p2 z_g2;
    blst_p2_mult(&z_g2, &g2_gen, z_bytes, 255);

    blst_p2 s_proj;
    const bool s_inf = aff_is_infinity_u32(&g2s[1], kFp2Bytes);
    if (s_inf) {
        std::memset(&s_proj, 0, sizeof(s_proj));
    } else {
        blst_p2_from_affine(&s_proj, as_blst_p2_aff(&g2s[1]));
    }
    blst_p2 rhs_proj;
    {
        blst_p2 neg_z_g2 = z_g2;
        blst_p2_cneg(&neg_z_g2, /*cbit=*/true);
        blst_p2_add_or_double(&rhs_proj, &s_proj, &neg_z_g2);
    }
    blst_p2_affine rhs_aff;
    blst_p2_to_affine(&rhs_aff, &rhs_proj);

    // ----- Verify e(C-[y], [1]_2) == e(π, [s]-[z]) via miller_loop_n -----
    // Equivalent equation: e(C-[y], -[1]_2) * e(π, [s]-[z]) == 1.
    // We invert the second G1 to avoid a separate Fp12_inv.
    blst_p1_affine pi_aff = *as_blst_p1_aff(pi);
    blst_p2_affine neg_g2_aff = *blst_p2_affine_generator();
    {
        blst_p2 t;
        blst_p2_from_affine(&t, &neg_g2_aff);
        blst_p2_cneg(&t, /*cbit=*/true);
        blst_p2_to_affine(&neg_g2_aff, &t);
    }

    const blst_p1_affine* p_arr[2] = { &lhs_aff, &pi_aff };
    const blst_p2_affine* q_arr[2] = { &neg_g2_aff, &rhs_aff };

    blst_fp12 ml;
    blst_miller_loop_n(&ml, q_arr, p_arr, 2);
    blst_fp12 fin;
    blst_final_exp(&fin, &ml);
    *result = (blst_fp12_is_one(&fin) != 0);
    return LUX_BACKEND_OK;
}

// --------------------------------------------------------------------------
// G2 batch ops.
// --------------------------------------------------------------------------

LuxBackendError g2_add_projective(const void* a,
                                  const void* b,
                                  void*       out,
                                  std::size_t n) noexcept {
    if (!a || !b || !out) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    const auto* pa = reinterpret_cast<const LuxG2Projective381*>(a);
    const auto* pb = reinterpret_cast<const LuxG2Projective381*>(b);
    auto*       po = reinterpret_cast<LuxG2Projective381*>(out);
    for (std::size_t i = 0; i < n; ++i) {
        blst_p2_add_or_double(as_blst_p2_mut(&po[i]),
                              as_blst_p2(&pa[i]),
                              as_blst_p2(&pb[i]));
    }
    return LUX_BACKEND_OK;
}

LuxBackendError g2_scalar_mul_projective(const void* points,
                                         const void* scalars,
                                         void*       out,
                                         std::size_t n) noexcept {
    if (!points || !scalars || !out) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    const auto* pp = reinterpret_cast<const LuxG2Projective381*>(points);
    const auto* ps = reinterpret_cast<const LuxScalar256*>(scalars);
    auto*       po = reinterpret_cast<LuxG2Projective381*>(out);
    for (std::size_t i = 0; i < n; ++i) {
        uint8_t s_bytes[32];
        scalar_to_le_bytes(&ps[i], s_bytes);
        blst_p2_mult(as_blst_p2_mut(&po[i]), as_blst_p2(&pp[i]),
                     s_bytes, 255);
    }
    return LUX_BACKEND_OK;
}

// --------------------------------------------------------------------------
// Utilities.
// --------------------------------------------------------------------------

void fp12_one(void* out) noexcept {
    write_fp12_one(out);
}

void g2_generator_affine(void* out) noexcept {
    // blst_p2_affine_generator returns a const pointer into blst's data
    // segment. Copy out the affine bytes, then zero the trailing
    // (infinity, _pad) words.
    const blst_p2_affine* gen = blst_p2_affine_generator();
    auto* bytes = reinterpret_cast<uint8_t*>(out);
    std::memcpy(bytes, gen, sizeof(*gen));
    std::memset(bytes + sizeof(*gen), 0, sizeof(uint32_t) * 2);
}

}  // namespace bls12_381
}  // namespace lux
