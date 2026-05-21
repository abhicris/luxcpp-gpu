// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Canonical TFHE-AP (Alperin-Sheriff / Peikert) Programmable Bootstrapping
// helpers — bit-exact reference implementation reused by every backend that
// runs the algorithm on the host (cpu_backend.cpp, cuda_plugin.cpp,
// webgpu_plugin.cpp). The Metal plugin runs the same algorithm in MSL kernels
// whose modular helpers (mod_add_q / mod_sub_q / mod_mul_q in
// metal/src/shaders/fhe/tfhe_pbs.metal) mirror these byte-for-byte.
//
// References:
//   - eprint.iacr.org/2014/816 §4 (Alperin-Sheriff / Peikert)
//   - eprint.iacr.org/2020/086 (Chillotti-Gama-Georgieva-Izabachène)
//   - OpenFHE rgsw-acc-dm.cpp (canonical sequential form)
//
// BSK layout consumed below (single source of truth):
//   BSK[i][row][col][coef]  with shape  [n_lwe][(k+1)*l][k+1][N] uint64_t
//
//   Per input-LWE bit i ∈ [0, n_lwe), BSK[i] is a TRGSW ciphertext encrypting
//   the binary key bit s_i ∈ {0, 1}:
//     BSK[i] = [ TRLWE(0) + (q/B^{level+1}) · s_i · e_{p,p} ]_{p∈[0,k+1), level∈[0,l)}
//   flattened row-major as (k+1)·l rows × (k+1) cols × N coefficients each.
//   Each row is a TRLWE = (a_0, a_1, …, a_{k-1}, b) of degree-N polynomials.
//
// Decomposition base contract:
//   B = 2^base_log,  l × base_log ≤ log2(q).
//   The bottom gadget term q / B^l collapses to zero whenever
//   l × base_log ≥ log2(q); callers MUST choose (l, base_log) so this does
//   not happen on their modulus. Helpers below validate this.
//
// Modular arithmetic is constant-time against secret operands a, b. The
// modulus q is treated as public (threat model: an adversary observing
// instruction-level timing knows q already — it parameterizes the scheme).
// All branches and table lookups below depend only on q, never on a or b.
// Reductions use:
//   - Goldilocks fast path when q == 2^64 - 2^32 + 1 (NTT-friendly prime)
//   - Barrett-64 with a per-call mu = floor(2^128 / q) for general q < 2^64.
// Both paths produce output in [0, q) with mask-based corrections — no
// data-dependent branches on a, b.

#ifndef LUX_GPU_CPU_FHE_HELPERS_HPP
#define LUX_GPU_CPU_FHE_HELPERS_HPP

#include "lux/gpu/backend_plugin.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace lux::fhe {

// =============================================================================
// Modular arithmetic — bit-exact mirror of metal_plugin.mm and tfhe_pbs.metal.
// Constant-time against secret operands; public-input branching on q only.
// =============================================================================

// Goldilocks prime q_G = 2^64 - 2^32 + 1. Used by all Lux NTT/FHE paths that
// require a single u64 prime with a fast closed-form 128→64 reduction.
inline constexpr uint64_t kGoldilocksQ = 0xFFFFFFFF00000001ULL;

namespace detail {

// Branchless conditional select: returns m ? if_true : if_false where m is
// 0 (false) or all-1s (true). Caller produces m via cmov-style masking.
inline uint64_t cmov_u64(uint64_t mask_all_ones, uint64_t if_true, uint64_t if_false) {
    return (if_true & mask_all_ones) | (if_false & ~mask_all_ones);
}

// Reduce 128-bit value (hi:lo) modulo q_G = 2^64 - 2^32 + 1, branchlessly.
//
// Identities (with hi = hi_hi · 2^32 + hi_lo, both halves < 2^32):
//   EPSILON = 2^32 - 1 = 2^64 mod q_G
//   2^96 = 2^64 · 2^32 ≡ EPSILON · 2^32 ≡ -1   (mod q_G)
// Therefore:
//   (hi:lo) mod q_G ≡ lo + hi_lo · EPSILON − hi_hi   (mod q_G)
//
// Algorithm (Plonky2 / Winterfell reduce128):
//   t0 = lo − hi_hi    (one borrow correction by −EPSILON ≡ +2^64 mod q)
//   t1 = hi_lo · EPSILON
//   t2 = t0 + t1       (one carry correction by +EPSILON)
//   t3 = canonicalize t2 to [0, Q)   (up to two −Q steps to handle the
//                                     possibility of t2 ≥ Q after carry add)
// All corrections are mask-based; the output is in [0, q_G).
//
// We use TWO final corrections instead of one to be robust to the edge case
// where the +EPSILON correction itself overflows into the danger zone.
// Two suffices because after a single +EPSILON correction in step (3), the
// result is < 2^64 + EPSILON ≤ 2 · Q, so subtracting Q twice is enough to
// land in [0, Q). Constant-time regardless of input.
inline uint64_t goldilocks_reduce_128(uint64_t hi, uint64_t lo) {
    constexpr uint64_t Q       = kGoldilocksQ;
    constexpr uint64_t EPSILON = 0xFFFFFFFFULL;        // 2^32 - 1 = 2^64 mod Q

    const uint64_t hi_lo = (uint32_t)hi;                // hi & EPSILON, < 2^32
    const uint64_t hi_hi = hi >> 32;                     // < 2^32

    // Step (1): t0 = lo - hi_hi (mod 2^64).
    //   On borrow, true (lo - hi_hi) = unsigned_t0 - 2^64, so we want
    //   t0 (as residue) ≡ unsigned_t0 - 2^64 ≡ unsigned_t0 - EPSILON (mod Q).
    //   Subtract EPSILON when borrow occurs (branchless mask).
    uint64_t t0 = lo - hi_hi;
    const uint64_t borrow0 = (uint64_t)(lo < hi_hi);
    t0 -= (0ULL - borrow0) & EPSILON;

    // Step (2): t1 = hi_lo · EPSILON. Fits in u64: ≤ (2^32-1)^2 < 2^64.
    const uint64_t t1 = hi_lo * EPSILON;

    // Step (3): t2 = t0 + t1 (mod 2^64); on carry, add EPSILON.
    uint64_t t2 = t0 + t1;
    const uint64_t carry2 = (uint64_t)(t2 < t0);
    t2 += (0ULL - carry2) & EPSILON;

    // Step (4): final two-step subtractive reduction to canonical [0, Q).
    // The worst case after (3) is t2 < 2·Q (we add EPSILON < Q at most once
    // to a value < 2^64 = Q + EPSILON, so t2 ≤ 2·Q + EPSILON < 2·Q + Q = 3·Q;
    // in practice the bound is tighter). Two mask-based subtractions suffice.
    uint64_t need1 = (uint64_t)0 - (uint64_t)(t2 >= Q);
    t2 -= (Q & need1);
    uint64_t need2 = (uint64_t)0 - (uint64_t)(t2 >= Q);
    t2 -= (Q & need2);
    return t2;
}

// Generic 128→64 reduction for arbitrary q < 2^64. Constant-time, branchless.
//
// Algorithm: shift-and-subtract with mask-based correction. For each of 64
// bit positions, we shift the running remainder left by one, OR in the next
// bit of `lo`, then conditionally subtract q via a mask. This matches the
// MSL implementation in tfhe_pbs.metal byte-for-byte. Total: 64 iterations,
// each O(1) — slow compared to a Barrett or compiler `%`, but constant-time
// against any secret operand.
//
// This is the fallback path. Hot moduli (Goldilocks) go through the
// closed-form reduction above. Callers can additionally precompute Barrett
// constants if they need a faster generic path; we keep this inline simple
// because it's correct under all q < 2^64 and constant-time by construction.
inline uint64_t shift_reduce_128(uint64_t hi, uint64_t lo, uint64_t q) {
    // Pre-reduce hi: hi % q. Since q is public, an integer divide here leaks
    // no secret information beyond q. We use the same shift-loop technique
    // for the high half to keep the whole reduction constant-time end-to-end.
    uint64_t r = 0;
    // Reduce hi into r constant-time via 64 shift steps.
    for (uint32_t k = 0; k < 64; ++k) {
        const uint64_t r_top = (r >> 63) & 1ULL;
        const uint64_t hi_top = (hi >> 63) & 1ULL;
        r = (r << 1) | hi_top;
        hi <<= 1;
        // Conditionally subtract q if (r_top == 1) OR (r >= q).
        const uint64_t need = (uint64_t)0 - (uint64_t)((r_top != 0) | (r >= q));
        r -= (q & need);
    }
    // Continue shifting in the low bits of `lo`.
    for (uint32_t k = 0; k < 64; ++k) {
        const uint64_t r_top = (r >> 63) & 1ULL;
        const uint64_t lo_top = (lo >> 63) & 1ULL;
        r = (r << 1) | lo_top;
        lo <<= 1;
        const uint64_t need = (uint64_t)0 - (uint64_t)((r_top != 0) | (r >= q));
        r -= (q & need);
    }
    return r;
}

// Dispatch: Goldilocks fast path or generic shift-and-subtract reduction.
// Branch on q is public (no secret leakage).
inline uint64_t reduce_128_modq(uint64_t hi, uint64_t lo, uint64_t q) {
    if (q == kGoldilocksQ) {
        return goldilocks_reduce_128(hi, lo);
    }
    return shift_reduce_128(hi, lo, q);
}

// Reduce a single u64 into [0, q). For a < q this is a no-op; for a >= q we
// need a constant-time reduction. We use Barrett with hi=0 (or Goldilocks).
inline uint64_t reduce_64_modq(uint64_t a, uint64_t q) {
    return reduce_128_modq(0u, a, q);
}

} // namespace detail

// a + b mod q. Constant-time in a, b. Assumes inputs may be ≥ q.
// Algorithm:
//   1. Reduce a, b to [0, q) via reduce_64_modq (constant-time given public q).
//   2. s = a + b mod 2^64 (may exceed q or overflow).
//   3. If overflow OR s >= q, subtract q. Use mask-based corrections.
// Output bit-exact equal to ((__uint128_t)a + b) % q.
inline uint64_t mod_add_q(uint64_t a, uint64_t b, uint64_t q) {
    a = detail::reduce_64_modq(a, q);
    b = detail::reduce_64_modq(b, q);
    const uint64_t s = a + b;
    const uint64_t carry = (uint64_t)0 - (uint64_t)(s < a);    // -1 on 65-bit overflow
    // After overflow, true sum = s + 2^64; (s + 2^64) mod q = s - q (mod 2^64) since
    // 2^64 mod q < q ≤ s + 2^64 - q. We handle by subtracting q when carry OR s >= q.
    // For q close to 2^64 (e.g. Goldilocks), this single correction suffices because
    // a + b < 2q ≤ 2·(2^64 - 1) so true sum < 2q.
    const uint64_t need = carry | ((uint64_t)0 - (uint64_t)(s >= q));
    return s - (q & need);
}

// a - b mod q. Constant-time in a, b.
inline uint64_t mod_sub_q(uint64_t a, uint64_t b, uint64_t q) {
    a = detail::reduce_64_modq(a, q);
    b = detail::reduce_64_modq(b, q);
    const uint64_t d = a - b;                                   // wraps mod 2^64
    const uint64_t borrow = (uint64_t)0 - (uint64_t)(a < b);    // -1 if a < b
    return d + (q & borrow);
}

// a * b mod q. Constant-time in a, b.
inline uint64_t mod_mul_q(uint64_t a, uint64_t b, uint64_t q) {
    // Pre-reduce so the 128-bit product is bounded by q^2 < (q)^2.
    a = detail::reduce_64_modq(a, q);
    b = detail::reduce_64_modq(b, q);
    const __uint128_t prod = (__uint128_t)a * b;
    return detail::reduce_128_modq((uint64_t)(prod >> 64), (uint64_t)prod, q);
}

// -a mod q. Constant-time in a.
// Formula: if a_r == 0 return 0, else return q - a_r.
// Branchless: mask = -(a_r != 0); return (q - a_r) & mask.
inline uint64_t mod_neg_q(uint64_t a, uint64_t q) {
    const uint64_t a_r = detail::reduce_64_modq(a, q);
    const uint64_t nonzero = (uint64_t)0 - (uint64_t)(a_r != 0);
    return (q - a_r) & nonzero;
}

// =============================================================================
// Input validation — shared across CPU/Metal/CUDA/WGSL bootstrap entry points.
// =============================================================================

// Returns true iff N is a power of two in (0, 2^20].
inline bool is_valid_N(uint32_t N) {
    return N > 0 && N <= (1u << 20) && (N & (N - 1u)) == 0u;
}

// Validates parameters common to bootstrap and blind_rotate.
//   k = 0: rejected — semantically meaningless for TFHE-AP PBS (would write
//          past-the-end of lwe_out which is documented as length k*N + 1 = 1).
//   N: must be a power of two in [2, 2^15]. Production TFHE never exceeds
//      32768; the tighter bound costs nothing and removes a 2^20 attacker-
//      controlled `(k+1)*N` overflow surface.
//   l: must be in [1, 8]. Production TFHE never exceeds 5; the tighter cap
//      keeps `(k+1)*l*N` BSK rows under 2^20 with k=2, N=2^15.
//   base_log: must be in [1, 63] with l*base_log < 64 (strict) so neither
//             q / B^l collapses to zero nor 1ULL << base_log triggers UB.
//   n_lwe: bounded at 2^12 (production TFHE-AP uses ≤ 1024) to prevent OOB
//          read via lwe_in[n_lwe] when caller passes a small buffer with a
//          large nominal length.
//   k: bounded at 2^10 to prevent (k+1)*N overflow and OOB writes in extract.
//
// Without these upper bounds, a single API call with attacker-chosen sizes
// yields a memory disclosure primitive (lwe_in[UINT32_MAX] reads 32 GB past
// the caller's buffer) or DoS (k=UINT32_MAX loop). C-4 from red-refhe; red-3
// R-6 tightened the upper bounds and added an explicit BSK byte-count overflow
// guard so the validator alone certifies the size_t math is safe.
inline LuxBackendError validate_pbs_params(
    uint32_t n_lwe, uint32_t N, uint32_t k,
    uint32_t l, uint32_t base_log, uint64_t q)
{
    if (q == 0) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (k == 0 || k > (1u << 10)) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (n_lwe > (1u << 12)) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (!is_valid_N(N) || N < 2 || N > (1u << 15))
        return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (l == 0 || l > 8u) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (base_log == 0 || base_log >= 64) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    // Strict: l*base_log MUST be < 64 — equality lets gadget[l-1] collapse
    // to zero on Goldilocks and triggers q >> 64 UB downstream (red C-1).
    if ((uint64_t)l * base_log >= 64u) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    // Explicit overflow guard on the BSK byte count: the canonical BSK layout
    // is [n_lwe][(k+1)*l][k+1][N] uint64_t. With all four dimensions widened
    // to 128 bits we compute the product and refuse anything that doesn't
    // fit in size_t * 8 (the byte address space for the caller's buffer).
    {
        const __uint128_t cols = (__uint128_t)k + 1u;
        const __uint128_t rows_per_bit = cols * (__uint128_t)l;
        const __uint128_t bsk_words =
            (__uint128_t)n_lwe * rows_per_bit * cols * (__uint128_t)N;
        if (bsk_words > (__uint128_t)((size_t)SIZE_MAX / sizeof(uint64_t))) {
            return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
        }
    }
    return LUX_BACKEND_OK;
}

// Validator for the keyswitch shape — independent dimensions, separate bounds.
inline LuxBackendError validate_keyswitch_params(
    uint32_t n_in, uint32_t n_out,
    uint32_t l, uint32_t base_log, uint64_t q)
{
    if (q == 0) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (n_in == 0 || n_in > (1u << 16)) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (n_out == 0 || n_out > (1u << 16)) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (l == 0 || l >= 64) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if (base_log == 0 || base_log >= 64) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    if ((uint64_t)l * base_log >= 64u) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    return LUX_BACKEND_OK;
}

// =============================================================================
// Signed-digit decomposition.
//
// Approximate balanced base-B gadget decomposition: given val ∈ [0, 2^64) and
// gadget[lvl] = q >> ((lvl+1)*base_log), produce signed digits d[0..l-1] with
//     val ≈ Σ_{lvl=0}^{l-1} d[lvl] · gadget[lvl]   (mod q),
// where d[0] is the top digit (weight gadget[0]) and d[l-1] is the bottom
// digit (weight gadget[l-1]). Each |d[lvl]| ≤ B/2.
//
// Carries between digits MUST propagate. Extracting each digit independently
// from val's bit-windows (e.g. `(val>>shift) & mask` centered) yields per-digit
// errors up to q/B (≈ 2^56 on Goldilocks), instead of the proper aggregate
// approximation error of q/B^l (≈ 2^48 for l=2, base_log=8). The bigger error
// destroys the PBS noise budget at every AP step.
//
// Reference: OpenFHE RingGSWAccumulator::SignedDigitDecompose
// (fhe/src/binfhe/lib/rgsw-acc.cpp). Same OpenFHE trick used here:
//   r = (d << (64 - base_log)) >> (64 - base_log)
// sign-extends the bottom base_log bits of `d` as a signed value in
// [-B/2, B/2). After extracting r, `d -= r` is divisible by B, so
// `d >>= base_log` carries cleanly into the next-higher digit.
// =============================================================================

// Returns the level-th top-down digit of val under the (gadget, base_log)
// decomposition. Provided for callers that want one digit at a time and
// accept the per-digit q/B error; numerically-stable PBS code should call
// `signed_decomp_all` below instead.
inline int64_t signed_decomp_digit(uint64_t val, uint32_t level, uint32_t base_log) {
    const uint64_t base = 1ULL << base_log;
    const uint64_t half = base >> 1;
    const uint64_t mask = base - 1ULL;
    const uint32_t shift = 64u - (level + 1u) * base_log;
    const uint64_t digit = ((val >> shift) + half) & mask;
    return (int64_t)digit - (int64_t)half;
}

// Carry-propagating decomposition of val into l signed centered base-B digits.
// out[0] is the top digit (largest gadget weight), out[l-1] is the bottom.
// Implementation mirrors OpenFHE rgsw-acc.cpp::SignedDigitDecompose: map val
// to the symmetric residue class in (-q/2, q/2], then arithmetic-shift down so
// the bottom l*base_log bits hold the target digits, then peel off signed
// digits bottom-up with explicit carry propagation, and finally reverse for
// the top-down output layout used by `external_product_acc`.
//
// The q-aware overload below is the canonical entry point. The legacy
// (q-free) overload retains the (int64_t)val cast and is correct **only**
// when q is effectively 2^64 — it ships for callers that built against the
// pre-Round-3 ABI. New code MUST pass q.
inline void signed_decomp_all_q(uint64_t val, uint32_t l, uint32_t base_log,
                                uint64_t q, int64_t* out)
{
    // Canonical OpenFHE sign mapping. For q = 2^64-2^32+1 (Goldilocks), values
    // in the band [q/2, 2^63) are positive-as-uint64_t but should map to large
    // negative residues because they exceed q/2; the pre-Round-3 cast
    // `(int64_t)val` misclassified that 2^31-wide band as positive, producing
    // saturated digits like [-128, -1] when the canonical answer was sign-
    // distinct. Red-3 C-1. Reference: OpenFHE rgsw-acc.cpp:67 ("d0 = t0 < QHalf
    // ? t0 : t0 - Q_int").
    //
    // For q == 0 (validator guarantees this won't reach here, but be safe),
    // fall back to the wrap-around cast — that path is what the legacy
    // signed_decomp_all does.
    const uint64_t q_half = q >> 1;
    __int128_t signed_val;
    if (q == 0u) {
        signed_val = (__int128_t)(int64_t)val;
    } else if (val < q_half) {
        signed_val = (__int128_t)val;
    } else {
        signed_val = (__int128_t)val - (__int128_t)q;
    }

    // After symmetric reduction |signed_val| < q/2 ≤ 2^63, so it fits in i64.
    // The cast is exact for any q ≤ 2^64.
    int64_t v = (int64_t)signed_val;

    // Arithmetic shift down so the l*base_log bottom bits of `d` hold the
    // target digits, top-down: d's bit (i*base_log + j) is bit (j) of digit
    // (l-1-i). C++20 standardizes signed right-shift as arithmetic shift.
    const uint32_t total_bits = l * base_log;
    int64_t d = v >> (64u - total_bits);

    // Sign-extension trick: shift left by (64 - base_log), then arithmetic
    // shift right by the same amount, to pull out the bottom base_log bits
    // as a signed value in [-B/2, B/2). After r is extracted, (d - r) is
    // a multiple of B and (d - r) >> base_log is the next-higher digit
    // residue — i.e. carries propagate automatically.
    const uint32_t shamt = 64u - base_log;

    // Peel digits bottom-up, write into out[l-1], out[l-2], ..., out[0].
    for (uint32_t i = 0; i < l; ++i) {
        int64_t r = (d << shamt) >> shamt;   // signed bottom base_log bits.
        d = (d - r) >> base_log;             // carry-propagating shift.
        out[l - 1u - i] = r;
    }
}

// Legacy q-free overload. Correct only when q ≈ 2^64. Kept ABI-stable for
// the public `lux_fhe_signed_decomp_all` C entry point. New code should call
// the q-aware overload above.
inline void signed_decomp_all(uint64_t val, uint32_t l, uint32_t base_log,
                              int64_t* out)
{
    // q == 0 → wrap-around cast (legacy behavior).
    signed_decomp_all_q(val, l, base_log, /*q=*/0u, out);
}

// =============================================================================
// Negacyclic polynomial operations in Z_q[X]/(X^N + 1).
// =============================================================================

// out += (a * b)  mod (X^N + 1) mod q   (schoolbook, safe for any q < 2^64).
inline void negacyclic_mac(uint64_t* __restrict out,
                            const uint64_t* __restrict a,
                            const uint64_t* __restrict b,
                            uint32_t N, uint64_t q,
                            bool subtract)
{
    for (uint32_t kk = 0; kk < N; ++kk) {
        uint64_t pos = 0, neg = 0;
        for (uint32_t i = 0; i <= kk; ++i) {
            pos = mod_add_q(pos, mod_mul_q(a[i], b[kk - i], q), q);
        }
        for (uint32_t i = kk + 1; i < N; ++i) {
            neg = mod_add_q(neg, mod_mul_q(a[i], b[N + kk - i], q), q);
        }
        const uint64_t inc = mod_sub_q(pos, neg, q);
        if (subtract) out[kk] = mod_sub_q(out[kk], inc, q);
        else          out[kk] = mod_add_q(out[kk], inc, q);
    }
}

// dst = X^{a_tilde} · src in Z_q[X]/(X^N + 1). a_tilde reduced into [0, 2N).
// Caller must ensure dst != src.
inline void negacyclic_rotate(uint64_t* __restrict dst,
                               const uint64_t* __restrict src,
                               uint32_t N, uint32_t a_tilde,
                               uint64_t q)
{
    uint32_t rot = a_tilde % (2u * N);
    const bool negate_block = (rot >= N);
    if (negate_block) rot -= N;
    for (uint32_t i = 0; i < N; ++i) {
        int32_t srci = (int32_t)i - (int32_t)rot;
        const bool wrap = srci < 0;
        if (wrap) srci += (int32_t)N;
        const uint64_t v = src[(uint32_t)srci];
        const bool neg = (negate_block != wrap);
        dst[i] = neg ? mod_neg_q(v, q) : (v % q);
    }
}

// =============================================================================
// TRGSW external product and signed-digit decomposition of an accumulator.
// =============================================================================

// result[col] += sum_{row} decomp[row] *_negacyclic bsk_bit[row][col].
// decomp shape: [(k+1)*l][N] signed. bsk_bit shape: [(k+1)*l][k+1][N] u64.
//
// Side-channel note: the decomposition signs depend on the accumulator's
// secret-key-derived noise. Sign-to-modulus conversion uses branchless
// masking; no early-out on zero digits.
inline void external_product_acc(uint64_t* result,           // [k+1][N]
                                  const int64_t* decomp,     // [(k+1)*l][N] signed
                                  const uint64_t* bsk_bit,   // [(k+1)*l][k+1][N]
                                  uint32_t N, uint32_t k, uint32_t l,
                                  uint64_t q)
{
    const uint32_t rows = (k + 1u) * l;
    const uint32_t cols = k + 1u;
    std::vector<uint64_t> decomp_modq(N);
    for (uint32_t r = 0; r < rows; ++r) {
        const int64_t* d_row = decomp + (size_t)r * N;
        for (uint32_t i = 0; i < N; ++i) {
            const int64_t d = d_row[i];
            // Branchless |d| then conditional negate in Z_q.
            const uint64_t sign_mask = (uint64_t)0 - ((uint64_t)d >> 63);
            const uint64_t abs_d     = ((uint64_t)d + sign_mask) ^ sign_mask;
            const uint64_t pos_modq  = abs_d % q;
            const uint64_t neg_modq  = mod_neg_q(pos_modq, q);
            decomp_modq[i] = (sign_mask & neg_modq) | (~sign_mask & pos_modq);
        }
        for (uint32_t c = 0; c < cols; ++c) {
            const uint64_t* poly_b = bsk_bit + ((size_t)r * cols + c) * N;
            negacyclic_mac(result + (size_t)c * N,
                            decomp_modq.data(), poly_b, N, q, /*subtract=*/false);
        }
    }
}

// Signed-digit decomposition of accumulator. decomp shape: [(k+1)*l][N] signed.
// Uses carry-propagating signed_decomp_all_q to keep approximation error
// bounded by q/B^l per coefficient (canonical TRGSW external-product bound).
// q is required for the canonical OpenFHE symmetric-residue mapping; without
// it the band [q/2, 2^63) is misclassified for q < 2^64 (red-3 C-1).
inline void decompose_acc(int64_t* decomp,
                           const uint64_t* acc,
                           uint32_t N, uint32_t k, uint32_t l,
                           uint32_t base_log, uint64_t q)
{
    // Stack scratch up to 16 levels (matches l ≤ 16 sanity bound used elsewhere).
    int64_t digits[64];  // max l is bounded by validate_pbs_params at < 64.
    for (uint32_t p = 0; p <= k; ++p) {
        for (uint32_t i = 0; i < N; ++i) {
            signed_decomp_all_q(acc[(size_t)p * N + i], l, base_log, q, digits);
            for (uint32_t level = 0; level < l; ++level) {
                decomp[((size_t)p * l + level) * N + i] = digits[level];
            }
        }
    }
}

// One AP-style blind-rotation step.
//   diff = X^{a_tilde} · acc − acc
//   acc += decompose(diff) ⊗ BSK[i]
// In-place safe; allocates two N-scratch vectors per call. Caller may
// amortize by inlining if performance matters; here we prefer clarity.
inline void blind_rotate_step(uint64_t* acc, const uint64_t* bsk_bit,
                                uint32_t a_tilde,
                                uint32_t N, uint32_t k, uint32_t l,
                                uint32_t base_log, uint64_t q)
{
    if (a_tilde % (2u * N) == 0u) return;

    const uint32_t cols = k + 1u;
    const size_t acc_len = (size_t)cols * N;

    std::vector<uint64_t> diff(acc_len);
    for (uint32_t p = 0; p < cols; ++p) {
        negacyclic_rotate(diff.data() + (size_t)p * N,
                           acc + (size_t)p * N, N, a_tilde, q);
        for (uint32_t i = 0; i < N; ++i) {
            const uint64_t r = diff[(size_t)p * N + i];
            const uint64_t a = acc[(size_t)p * N + i];
            diff[(size_t)p * N + i] = mod_sub_q(r, a, q);
        }
    }

    std::vector<int64_t> decomp((size_t)cols * l * N);
    decompose_acc(decomp.data(), diff.data(), N, k, l, base_log, q);

    std::vector<uint64_t> result(acc_len, 0);
    external_product_acc(result.data(), decomp.data(), bsk_bit, N, k, l, q);

    for (size_t i = 0; i < acc_len; ++i) {
        acc[i] = mod_add_q(acc[i], result[i], q);
    }
}

// =============================================================================
// Canonical bootstrap, blind-rotate, keyswitch — used by CPU plugin directly
// and by CUDA/WGSL plugins when the device does not implement a faster path.
// =============================================================================

// Compute a_tilde = round(a · 2N / q) mod 2N exactly (q may exceed 2^63).
inline uint32_t compute_a_tilde(uint64_t a, uint32_t N, uint64_t q) {
    return (uint32_t)(((__uint128_t)a * 2u * N + (q >> 1)) / q) % (2u * N);
}

// op_tfhe_bootstrap canonical body. Caller supplies validated parameters.
inline LuxBackendError run_tfhe_bootstrap(
    const uint64_t* lwe_in, uint64_t* lwe_out,
    const uint64_t* bsk, const uint64_t* test_poly,
    uint32_t n_lwe, uint32_t N, uint32_t k,
    uint32_t l, uint32_t base_log, uint64_t q)
{
    if (!lwe_in || !lwe_out || !bsk || !test_poly)
        return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    const LuxBackendError v = validate_pbs_params(n_lwe, N, k, l, base_log, q);
    if (v != LUX_BACKEND_OK) return v;

    const size_t bsk_stride = (size_t)(k + 1u) * l * (k + 1u) * N;

    std::vector<uint64_t> acc((size_t)(k + 1u) * N, 0);

    // Init: acc[<k] = 0, acc[k] = X^{-b_tilde} · test_poly.
    const uint64_t b = lwe_in[n_lwe];
    const uint32_t b_tilde = compute_a_tilde(b, N, q);
    const uint32_t neg_b_tilde = (2u * N - b_tilde) % (2u * N);
    negacyclic_rotate(acc.data() + (size_t)k * N, test_poly, N, neg_b_tilde, q);

    // AP blind-rotation loop.
    for (uint32_t i = 0; i < n_lwe; ++i) {
        const uint64_t a_i = lwe_in[i];
        const uint32_t a_tilde = compute_a_tilde(a_i, N, q);
        if (a_tilde == 0u) continue;
        const uint64_t* bsk_bit = bsk + (size_t)i * bsk_stride;
        blind_rotate_step(acc.data(), bsk_bit, a_tilde, N, k, l, base_log, q);
    }

    // Sample-extract LWE: [a_0, a_1, ..., a_{k-1}, b] of length k*N + 1, where
    // each a_p is read from acc[p][·] with negacyclic sign flips for i > 0.
    for (uint32_t p = 0; p < k; ++p) {
        for (uint32_t i = 0; i < N; ++i) {
            if (i == 0) {
                lwe_out[(size_t)p * N + 0] = acc[(size_t)p * N + 0];
            } else {
                const uint64_t v_inner = acc[(size_t)p * N + (N - i)];
                lwe_out[(size_t)p * N + i] = mod_neg_q(v_inner, q);
            }
        }
    }
    lwe_out[(size_t)k * N] = acc[(size_t)k * N];
    return LUX_BACKEND_OK;
}

// op_blind_rotate canonical body. Caller supplies validated parameters.
inline LuxBackendError run_blind_rotate(
    uint64_t* acc, const uint64_t* bsk, const uint64_t* lwe_a,
    uint32_t n_lwe, uint32_t N, uint32_t k,
    uint32_t l, uint32_t base_log, uint64_t q)
{
    if (!acc || !bsk || !lwe_a) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    const LuxBackendError v = validate_pbs_params(n_lwe, N, k, l, base_log, q);
    if (v != LUX_BACKEND_OK) return v;

    const size_t bsk_stride = (size_t)(k + 1u) * l * (k + 1u) * N;

    for (uint32_t i = 0; i < n_lwe; ++i) {
        const uint64_t a_i = lwe_a[i];
        const uint32_t a_tilde = compute_a_tilde(a_i, N, q);
        if (a_tilde == 0u) continue;
        const uint64_t* bsk_bit = bsk + (size_t)i * bsk_stride;
        blind_rotate_step(acc, bsk_bit, a_tilde, N, k, l, base_log, q);
    }
    return LUX_BACKEND_OK;
}

// op_tfhe_keyswitch canonical body. Caller supplies validated parameters.
//
// KSK row encoding contract (single source of truth, OpenFHE-compatible):
//   KSK[in_idx][level] encodes an LWE encryption (under the OUT key) of
//     +s_{in_idx} · q / B^{level+1},
//   where s_{in_idx} is the IN secret-key coordinate, B = 2^base_log.
//
// With that encoding, accumulating  −digit · KSK[in_idx][level]  for every
// digit in the signed-base-B decomposition of lwe_in[in_idx] yields the
// keyswitched ciphertext under the out key. Callers MUST follow this
// convention; the implementation makes no other assumptions.
//
// Side-channel: the inner accumulation is constant-time. The decomposition
// digits depend on (in_idx-th coordinate of) lwe_in, which in keyswitch is
// secret-key derived. We never branch on `digit`; instead we always perform
// the same arithmetic and conditionally negate via masking. No
// "if (digit == 0) continue" early-out (multiplication by 0 is harmless).
inline LuxBackendError run_tfhe_keyswitch(
    const uint64_t* lwe_in, uint64_t* lwe_out,
    const uint64_t* ksk,
    uint32_t n_in, uint32_t n_out, uint32_t l,
    uint32_t base_log, uint64_t q)
{
    if (!lwe_in || !lwe_out || !ksk) return LUX_BACKEND_ERROR_INVALID_ARGUMENT;
    // Single canonical validator: red-3 R-3 found the inline checks here did
    // not call validate_keyswitch_params, leaving the upper-bound guards
    // (n_in/n_out ≤ 2^16) as dead code. Funnel both shapes through one place.
    const LuxBackendError v = validate_keyswitch_params(n_in, n_out, l, base_log, q);
    if (v != LUX_BACKEND_OK) return v;

    for (uint32_t i = 0; i <= n_out; ++i) lwe_out[i] = 0;
    lwe_out[n_out] = lwe_in[n_in];

    int64_t digits[64];  // l < 64 enforced above.
    for (uint32_t in_idx = 0; in_idx < n_in; ++in_idx) {
        const uint64_t val = lwe_in[in_idx];
        signed_decomp_all_q(val, l, base_log, q, digits);
        for (uint32_t level = 0; level < l; ++level) {
            const int64_t d = digits[level];
            const uint64_t* row = ksk + ((size_t)in_idx * l + level) * (n_out + 1);

            // Constant-time |d| and sign mask. No data-dependent branch:
            //   sign_mask = (uint64_t)0 - (d >> 63 & 1)   (all-1s if d<0, 0 otherwise)
            //   abs_d     = (d + sign_mask_signed) XOR sign_mask_signed
            // where sign_mask_signed is the arithmetic right shift sign.
            const uint64_t sign_mask = (uint64_t)0 - ((uint64_t)d >> 63);
            const uint64_t abs_d     = ((uint64_t)d + sign_mask) ^ sign_mask;

            for (uint32_t j = 0; j <= n_out; ++j) {
                const uint64_t prod = mod_mul_q(abs_d, row[j], q);
                // OpenFHE convention: KSK encodes +s_i · gadget, so we SUBTRACT.
                // For negative digits, we ADD (because -d * KSK contributes +|d|*KSK
                // which we then re-negate to -|d|*KSK ... no, let's re-derive):
                //   target = lwe_out - (signed_digit) * KSK = lwe_out - d * KSK.
                //   if d > 0: lwe_out -= |d| * KSK    (sub)
                //   if d < 0: lwe_out -= (-|d|) * KSK = lwe_out + |d| * KSK   (add)
                // Constant-time select between mod_sub and mod_add by computing
                // both and masking. Concretely: prod_signed = sign_mask ? -prod : +prod,
                // then accumulate via mod_sub.
                const uint64_t prod_neg = mod_neg_q(prod, q);
                const uint64_t to_sub   = (sign_mask & prod_neg) | (~sign_mask & prod);
                lwe_out[j] = mod_sub_q(lwe_out[j], to_sub, q);
            }
        }
    }
    return LUX_BACKEND_OK;
}

} // namespace lux::fhe

#endif // LUX_GPU_CPU_FHE_HELPERS_HPP
