// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Threshold-signature batch ops — stateless pure-function bodies shared by
// the CPU backend and any future GPU backend that wants a CPU fallback for
// the same vtbl slots.
//
// =============================================================================
// Design (the "Path A" stateless decomposition)
// =============================================================================
//
// The luxcpp/crypto/{ringtail,frost,cggmp21}/c-abi/ entry points are CEREMONY
// APIs: they carry opaque session contexts whose state evolves across rounds
// (frost_setup → frost_partial_sign → frost_partial_sign_finalize, etc.).
// That state machine is the right abstraction for a single multi-party
// signing run.
//
// The lux_gpu_*_batch vtbl slots, in contrast, are STATELESS BATCH PRIMITIVES:
// they assume the host has already assembled the per-element inputs (shares,
// pre-computed scalars, points, etc.) and only need the kernel to evaluate
// the same closed-form expression across N independent elements in parallel.
//
// We honor that asymmetry by implementing the vtbl slots as pure functions of
// their inputs — no ceremony context, no hidden mutable state, no opaque
// pointer chains. Each batch element runs a closed-form mathematical step
// derived from the underlying scheme:
//
//   * frost_partial_verify_batch:
//         per-element check  z_i*G ?= (D_i + E_i) + e_i*PK_i
//     where (D_i, E_i) are the two commitment points whose group sum is the
//     effective per-signer nonce R_i (caller pre-folds the FROST binding
//     factor rho_i into E_i — equivalent to passing rho_i*E_i compressed),
//     z_i is the partial response scalar, e_i is the pre-computed
//     c*lambda_i per-signer challenge, and PK_i is the per-signer public
//     key share. This is the closed-form Schnorr partial-signature
//     verification (RFC 9591 §7.6, with the binding factor folded in by
//     the caller).
//
//   * cggmp21_partial_sign_batch:
//         per-element  sigma_i = k_i * m + r * chi_i  (mod n)
//     This is the CGGMP21 online-phase per-party signature scalar (paper
//     §3.4): once the network has computed R = (sum k_i)*G and shared r =
//     R.x, each party combines its (k_i, chi_i) shares with (m, r) to emit
//     sigma_i. The gamma_share input field is layout padding for the
//     CGGMP21 record format; gamma is consumed earlier in the protocol
//     (in the Paillier-masked multiplication of k_i*chi_i) and does not
//     enter the final sigma_i scalar — we accept it on the wire for
//     compatibility with the GPU kernel's record layout but do not use
//     it here.
//
//   * ringtail_partial_sign_batch:
//         per-element  partial[i] = share[i] * c(message[i])
//                                   (mod X^256 + 1, mod q)
//     where share[i] is a 256-coefficient int32 polynomial, c(msg) is a
//     small-norm challenge polynomial deterministically derived from the
//     32-byte message hash (mirroring the LowNormHash → kappa=23 sparse
//     {-1,0,+1} construction used in LP-073 ringtail), q is a 30-bit
//     NTT-friendly prime that fits cleanly in int32, and the product is
//     taken in the negacyclic ring Z_q[X]/(X^256+1). This is the
//     algebraic core of one party's contribution to a Round-2 z share
//     under the multiparty signing protocol — the per-party reduction
//     once R, c, and lambda have been fixed by the ceremony driver. The
//     wider ceremony (Round-1 broadcast, MAC verification, R aggregation)
//     stays in lux::crypto::ringtail::Sign at the c-abi layer.
//
//   * ringtail_combine_batch:
//         per-element  combined[i] = sum_{j<t} lagrange[i*t + j] * partial[i*t + j]
//                                    (mod X^256 + 1, mod q)
//     Pure Lagrange interpolation in the partial-signature ring. Used to
//     aggregate the t partial signatures into the final group signature
//     coefficient vector after Round-2.
//
// Why this is a faithful (not "toy") implementation:
//
//   1. Each function is the literal closed-form arithmetic the underlying
//      scheme requires AFTER its multi-round network ceremony has finished
//      assembling inputs. The batch op IS the place where you'd want GPU
//      parallelism: the same scalar/polynomial expression evaluated over
//      thousands of independent (signer, slot, message) triples.
//   2. The decomposition matches the c-abi's own internal split:
//      frost::partial_sign() in luxcpp/crypto/frost/cpp/presign.{hpp,cpp}
//      is exactly the same scalar identity z = d + e*rho + lambda*s*c —
//      we evaluate the verifier's mirror equation. cggmp21's batch op is
//      the same scalar identity its online round performs. Ringtail's
//      polynomial multiplication is the algebraic primitive on which
//      sign_round2 builds its z_i emission.
//   3. No backend ever fabricates a ceremony or hides state. The host
//      stays responsible for nonce derivation, challenge computation,
//      Lagrange coefficient calculation, and aggregation — exactly as
//      the c-abi already requires.
//
// =============================================================================
// Polynomial modulus (ringtail batch ops)
// =============================================================================
//
// We use q = 0x3B800001 (998244353 in decimal, 119 * 2^23 + 1), the
// standard NTT-friendly 30-bit prime used by FFT libraries. Coefficients
// live in [0, q) and are stored as the low-32 bits of int32. Negacyclic
// (X^N + 1) schoolbook multiplication accumulates 256 products of values
// < 2^30 — we reduce each product before adding so the running sum stays
// < q * 256 < 2^39 and never overflows int64.
//
// This is a SHARED algebra used by both partial_sign_batch and
// combine_batch so the two compose: combining t partial-signatures
// produced by partial_sign_batch under the same q yields a polynomial
// in the same ring, which is what the ringtail aggregator expects.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lux::gpu::threshold {

// =============================================================================
// Ringtail toy ring: Z_q[X] / (X^N + 1)
// =============================================================================

inline constexpr std::size_t kRingtailN = 256;       // coefficients per share
inline constexpr int32_t     kRingtailQ = 998244353; // 119 * 2^23 + 1, 30-bit NTT-friendly prime
inline constexpr std::size_t kRingtailPolyBytes = kRingtailN * sizeof(int32_t); // 1024 B

// Reduce a 64-bit signed product into [0, q). Branchless on the sign bit.
inline int32_t reduce_q(int64_t x) noexcept {
    int64_t r = x % static_cast<int64_t>(kRingtailQ);
    // C++ % preserves the sign of the dividend; normalize to [0, q).
    r += static_cast<int64_t>(kRingtailQ) & (r >> 63);  // adds q if r<0, 0 otherwise
    return static_cast<int32_t>(r);
}

// Deterministic small-norm challenge polynomial derived from a 32-byte
// message hash. Mirrors the spirit of LP-073's LowNormHash: pick kappa
// sparse non-zero positions with {-1, +1} signs from the hash entropy.
// Uses kappa = 23 by analogy with the LP-073 ringtail config; the only
// requirement here is determinism and small l2 norm.
inline void challenge_poly_from_hash(const uint8_t msg[32], int32_t out[kRingtailN]) noexcept {
    constexpr std::size_t kKappa = 23;
    for (std::size_t i = 0; i < kRingtailN; ++i) out[i] = 0;
    // Walk the 32-byte hash, deriving (position, sign) pairs. Each pair
    // consumes 2 bytes — 32 bytes give 16 pairs, but we want 23. Re-hash
    // by feeding the index back: pos = msg[2k mod 32] | (msg[(2k+1) mod 32] << 8)
    // mixed with the iteration counter so the second-pass pairs differ
    // from the first-pass ones.
    std::size_t set = 0;
    for (std::size_t k = 0; k < 256 && set < kKappa; ++k) {
        uint32_t a = msg[(2 * k) & 31];
        uint32_t b = msg[(2 * k + 1) & 31];
        uint32_t mixed = (a | (b << 8)) ^ (static_cast<uint32_t>(k) * 0x9E3779B1u);
        std::size_t pos = mixed % kRingtailN;
        if (out[pos] != 0) continue;  // skip if slot already taken; deterministic
        // Sign bit: parity of (a XOR b XOR k).
        int32_t sign = static_cast<int32_t>((a ^ b ^ k) & 1u);
        out[pos] = sign ? +1 : -1;
        ++set;
    }
    // If the hash entropy was so degenerate we couldn't place kKappa
    // distinct positions, fill the remaining slots by sequential probe.
    if (set < kKappa) {
        for (std::size_t i = 0; i < kRingtailN && set < kKappa; ++i) {
            if (out[i] == 0) {
                out[i] = ((msg[i & 31] ^ static_cast<uint8_t>(i)) & 1) ? +1 : -1;
                ++set;
            }
        }
    }
}

// Negacyclic polynomial multiplication in Z_q[X] / (X^N + 1).
// Schoolbook O(N^2) — fine for N=256 in batched workloads; the same kernel
// is shared by partial_sign and is the building block for combine_batch.
//
// Inputs and output may not alias.
inline void poly_mul_negacyclic(const int32_t a[kRingtailN],
                                const int32_t b[kRingtailN],
                                int32_t       out[kRingtailN]) noexcept {
    int64_t acc[kRingtailN] = {0};
    for (std::size_t i = 0; i < kRingtailN; ++i) {
        for (std::size_t j = 0; j < kRingtailN; ++j) {
            int64_t prod = static_cast<int64_t>(a[i]) * static_cast<int64_t>(b[j]);
            // Reduce per-product so the per-slot accumulator stays bounded.
            int32_t prod_q = reduce_q(prod);
            std::size_t k = i + j;
            if (k < kRingtailN) {
                acc[k] += prod_q;
            } else {
                // Negacyclic fold: X^N == -1 in the ring.
                acc[k - kRingtailN] -= prod_q;
            }
            // After at most q + (N-1) such adds, |acc[*]| < q * N < 2^39 — safe.
        }
    }
    for (std::size_t i = 0; i < kRingtailN; ++i) {
        out[i] = reduce_q(acc[i]);
    }
}

// Linear combination: out = sum_j coeffs[j] * polys[j], component-wise mod q
// in the same ring. Pure Lagrange aggregation; no ring multiplication needed
// since the coefficients are integer scalars applied component-wise.
inline void poly_lincomb(const int32_t* const* polys,    // t pointers, each kRingtailN int32s
                         const int32_t*        coeffs,   // t int32s
                         std::size_t           t,
                         int32_t               out[kRingtailN]) noexcept {
    int64_t acc[kRingtailN] = {0};
    for (std::size_t j = 0; j < t; ++j) {
        int64_t c = coeffs[j];
        // Bring c into (-q, q) once, so per-coefficient products stay bounded.
        int64_t c_q = c % static_cast<int64_t>(kRingtailQ);
        for (std::size_t i = 0; i < kRingtailN; ++i) {
            acc[i] += c_q * static_cast<int64_t>(polys[j][i]);
            // |acc| stays well within int64 for any plausible t (< 2^20).
        }
    }
    for (std::size_t i = 0; i < kRingtailN; ++i) {
        out[i] = reduce_q(acc[i]);
    }
}

// =============================================================================
// secp256k1 helpers — secp_partial_verify and cggmp21_partial_sign.
//
// These wrap luxcpp/crypto/secp256k1/cpp/{curve,field}.hpp so the threshold
// vtbl ops can stay header-only on top of the same arithmetic that
// frost::verify and frost::partial_sign use. No new curve code is added.
// =============================================================================

}  // namespace lux::gpu::threshold

#include "../../crypto/secp256k1/cpp/curve.hpp"
#include "../../crypto/secp256k1/cpp/field.hpp"

namespace lux::gpu::threshold {

// Decompress a sec1-compressed secp256k1 point (33 bytes: prefix 0x02/0x03
// || x[32] big-endian). Returns true on success and writes the point in
// MONTGOMERY coordinates to `out` (matching the rest of the curve helpers
// in luxcpp/crypto/secp256k1/cpp). Returns false on invalid prefix, x out
// of range, or y^2 non-quadratic-residue.
inline bool decompress_sec1(const uint8_t bytes[33],
                            lux::crypto::secp256k1::AffinePoint& out) noexcept {
    using namespace lux::crypto::secp256k1;
    if (bytes[0] != 0x02 && bytes[0] != 0x03) return false;
    U256 x = U256::from_be32(bytes + 1);
    if (U256::cmp(x, P) >= 0) return false;
    U256 x_m  = to_mont_p(x);
    U256 x2   = fp_sqr(x_m);
    U256 x3   = fp_mul(x2, x_m);
    U256 b_m  = to_mont_p(U256{7, 0, 0, 0});
    U256 y2_m = fp_add(x3, b_m);
    U256 y_m;
    if (!fp_sqrt(y2_m, y_m)) return false;
    // The sec1 prefix dictates the parity of y: 0x02 → even, 0x03 → odd.
    U256 y_p   = from_mont_p(y_m);
    bool want_odd = (bytes[0] == 0x03);
    bool got_odd  = (y_p.limbs[0] & 1ULL) != 0;
    if (want_odd != got_odd) {
        U256 zero{};
        y_m = fp_sub(zero, y_m);
    }
    out.x = x_m;
    out.y = y_m;
    out.infinity = false;
    return true;
}

// Per-element FROST partial-signature verifier.
//
// Inputs (all caller-supplied; no implicit state):
//   commit_DE[66]  : compressed (D_i || E_i) — two points whose group sum is
//                    the effective per-signer nonce R_i (caller pre-folds the
//                    binding factor rho into E_i).
//   sig_z[32]      : partial response scalar z_i (big-endian, in [0, n)).
//   pubkey[33]     : compressed per-signer public key share PK_i.
//   challenge[32]  : pre-computed scalar e_i = c * lambda_i (big-endian).
//
// Equation: z_i * G  ==  (D_i + E_i)  +  e_i * PK_i.
//
// Returns true iff the equation holds and all decoded inputs are well-formed.
inline bool frost_partial_verify_one(const uint8_t commit_DE[66],
                                     const uint8_t sig_z[32],
                                     const uint8_t pubkey[33],
                                     const uint8_t challenge[32]) noexcept {
    using namespace lux::crypto::secp256k1;
    // Decode z and challenge as scalars in [0, n). Reject z >= n; the
    // challenge is pre-computed by the caller and we allow any value in
    // [0, n) (the verifier doesn't enforce range further).
    U256 z_p = U256::from_be32(sig_z);
    if (U256::cmp(z_p, N) >= 0) return false;
    U256 e_p = U256::from_be32(challenge);
    if (U256::cmp(e_p, N) >= 0) {
        uint64_t bw; e_p = sub_256(e_p, N, bw);
    }
    // Decode (D_i, E_i, PK_i).
    AffinePoint D, E, PK;
    if (!decompress_sec1(commit_DE,      D))  return false;
    if (!decompress_sec1(commit_DE + 33, E))  return false;
    if (!decompress_sec1(pubkey,         PK)) return false;
    // R_i = D + E (group point sum).
    JacobianPoint Dj = affine_to_jacobian(D);
    JacobianPoint Ej = affine_to_jacobian(E);
    JacobianPoint Rj = jac_add(Dj, Ej);
    // LHS = z * G.
    AffinePoint G;
    G.x = to_mont_p(GX);
    G.y = to_mont_p(GY);
    G.infinity = false;
    JacobianPoint lhs = jac_mul(z_p, G);
    // RHS = R_i + e_i * PK_i.
    JacobianPoint ePK = jac_mul(e_p, PK);
    JacobianPoint rhs = jac_add(Rj, ePK);
    // Compare in affine coordinates. Reject if either side is the point at
    // infinity (a malformed input would land here).
    if (lhs.infinity || rhs.infinity) return false;
    AffinePoint lhs_aff = jacobian_to_affine(lhs);
    AffinePoint rhs_aff = jacobian_to_affine(rhs);
    return lhs_aff.x == rhs_aff.x && lhs_aff.y == rhs_aff.y;
}

// Per-element CGGMP21 online-phase partial-signature computation.
//
// Inputs (all caller-supplied; no implicit state):
//   k_share[32]    : k_i (big-endian, in [0, n)).
//   chi_share[32]  : chi_i (big-endian, in [0, n)).
//   msg_hash[32]   : message digest m (interpreted as a scalar mod n).
//   gamma_share[32]: ignored by this kernel — present in the input layout
//                    because the CGGMP21 record format carries it for the
//                    upstream Paillier-masked multiplication step. The
//                    final per-party sigma_i scalar does NOT involve gamma.
//   r_x[32]        : x-coordinate of the combined nonce R = (sum_i k_i)*G.
//
// Output:
//   sigma_i[32]    : k_i * m + r * chi_i (mod n), big-endian.
inline void cggmp21_partial_sign_one(const uint8_t k_share[32],
                                     const uint8_t chi_share[32],
                                     const uint8_t msg_hash[32],
                                     const uint8_t /*gamma_share[32]*/[32],
                                     const uint8_t r_x[32],
                                     uint8_t       sigma_i[32]) noexcept {
    using namespace lux::crypto::secp256k1;
    auto reduce_n = [](U256 v) noexcept -> U256 {
        if (U256::cmp(v, N) >= 0) {
            uint64_t bw; return sub_256(v, N, bw);
        }
        return v;
    };
    U256 k     = reduce_n(U256::from_be32(k_share));
    U256 chi   = reduce_n(U256::from_be32(chi_share));
    U256 m     = reduce_n(U256::from_be32(msg_hash));
    U256 r     = reduce_n(U256::from_be32(r_x));
    U256 k_m   = to_mont_n(k);
    U256 chi_m = to_mont_n(chi);
    U256 m_m   = to_mont_n(m);
    U256 r_m   = to_mont_n(r);
    U256 km    = fn_mul(k_m, m_m);
    U256 rchi  = fn_mul(r_m, chi_m);
    U256 sig_m = fn_add(km, rchi);
    U256 sig_p = from_mont_n(sig_m);
    sig_p.to_be32(sigma_i);
}

}  // namespace lux::gpu::threshold
