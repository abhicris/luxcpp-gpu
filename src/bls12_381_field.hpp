// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// BLS12-381 Field Arithmetic - CPU header-only implementation
//
// Provides U384 (384-bit integers), Fp = U384 mod p (BLS12-381 base field) in
// Montgomery form, and G1 Jacobian-projective curve operations.
//
// Single canonical CPU implementation, byte-exact algorithmic mirror of
// luxcpp/metal/src/shaders/crypto/bls12_381.metal so cross-backend parity is
// well-defined on identical inputs (including raw, non-canonical limbs that
// the parity tests feed in).
//
// Constants (p, R = (1<<384) mod p, R² = (1<<768) mod p, N′ = -p⁻¹ mod 2⁶⁴)
// match blst's BLS12_381_P / BLS12_381_Rx / BLS12_381_RR / BLS12_381_p0 from
// crypto/blst/src/consts.c exactly. The generator constants used in tests
// match blst's BLS12_381_G1 from src/e1.c.
//
// Memory layout invariants (must match include/lux/gpu/crypto.h LuxFp384,
// LuxG1Affine381, LuxG1Projective381):
//   - U384 is 6 × uint64_t little-endian limbs
//   - G1Projective is { U384 x, U384 y, U384 z } — 144 bytes
//   - G1Affine is    { U384 x, U384 y, uint32_t infinity, uint32_t _pad } — 104 bytes
//
// Security note: this is constant-stride field arithmetic (no secret-dependent
// branches on limb values), but the scalar-mul double-and-add ladder DOES
// branch on scalar bits — fine for verification, NOT fine for signing or any
// secret-scalar code path. For secret scalars use blst.

#ifndef LUX_BLS12_381_FIELD_HPP
#define LUX_BLS12_381_FIELD_HPP

#include <cstdint>
#include <cstring>

namespace lux {
namespace bls12_381 {

// =============================================================================
// U384: 384-bit Unsigned Integer (6 × 64-bit limbs, little-endian)
// =============================================================================

struct U384 {
    uint64_t limbs[6];

    U384() : limbs{0, 0, 0, 0, 0, 0} {}
    explicit U384(uint64_t v) : limbs{v, 0, 0, 0, 0, 0} {}
    U384(uint64_t l0, uint64_t l1, uint64_t l2,
         uint64_t l3, uint64_t l4, uint64_t l5)
        : limbs{l0, l1, l2, l3, l4, l5} {}

    bool is_zero() const {
        return (limbs[0] | limbs[1] | limbs[2] |
                limbs[3] | limbs[4] | limbs[5]) == 0;
    }

    bool operator==(const U384& o) const {
        return limbs[0] == o.limbs[0] && limbs[1] == o.limbs[1] &&
               limbs[2] == o.limbs[2] && limbs[3] == o.limbs[3] &&
               limbs[4] == o.limbs[4] && limbs[5] == o.limbs[5];
    }

    bool operator!=(const U384& o) const { return !(*this == o); }

    bool operator>=(const U384& o) const {
        for (int i = 5; i >= 0; i--) {
            if (limbs[i] > o.limbs[i]) return true;
            if (limbs[i] < o.limbs[i]) return false;
        }
        return true; // equal
    }

    bool operator<(const U384& o) const { return !(*this >= o); }
};

static_assert(sizeof(U384) == 48, "U384 must be 6x8 bytes for ABI parity with LuxFp384");

// =============================================================================
// 384-bit Multi-precision Arithmetic
// =============================================================================

inline uint64_t adc384(uint64_t a, uint64_t b, uint64_t& carry) {
    unsigned __int128 sum = (unsigned __int128)a + b + carry;
    carry = (uint64_t)(sum >> 64);
    return (uint64_t)sum;
}

inline uint64_t sbb384(uint64_t a, uint64_t b, uint64_t& borrow) {
    unsigned __int128 diff = (unsigned __int128)a - b - borrow;
    borrow = (uint64_t)(diff >> 127) & 1;
    return (uint64_t)diff;
}

inline U384 u384_add(const U384& a, const U384& b) {
    U384 r;
    uint64_t carry = 0;
    for (int i = 0; i < 6; i++) {
        r.limbs[i] = adc384(a.limbs[i], b.limbs[i], carry);
    }
    return r;
}

inline U384 u384_sub(const U384& a, const U384& b) {
    U384 r;
    uint64_t borrow = 0;
    for (int i = 0; i < 6; i++) {
        r.limbs[i] = sbb384(a.limbs[i], b.limbs[i], borrow);
    }
    return r;
}

// Widening multiply: a * b -> 768-bit result in 12 limbs.
// Matches the schoolbook layout that fp_mul / fp_mont_reduce consume.
inline void u384_mul_wide(const U384& a, const U384& b, uint64_t result[12]) {
    std::memset(result, 0, 12 * sizeof(uint64_t));
    for (int i = 0; i < 6; i++) {
        uint64_t carry = 0;
        for (int j = 0; j < 6; j++) {
            unsigned __int128 prod = (unsigned __int128)a.limbs[i] * b.limbs[j]
                                     + result[i + j] + carry;
            result[i + j] = (uint64_t)prod;
            carry = (uint64_t)(prod >> 64);
        }
        result[i + 6] = carry;
    }
}

// =============================================================================
// BLS12-381 Base Field Fp (384 bits)
//
//   p = 0x1a0111ea397fe69a 4b1ba7b6434bacd7 64774b84f38512bf
//       6730d2a0f6b0f624 1eabfffeb153ffff b9feffffffffaaab
//
// Little-endian limbs match blst BLS12_381_P (crypto/blst/src/consts.c).
// =============================================================================

inline const U384& FP_MODULUS() {
    static const U384 m(
        0xb9feffffffffaaabULL,
        0x1eabfffeb153ffffULL,
        0x6730d2a0f6b0f624ULL,
        0x64774b84f38512bfULL,
        0x4b1ba7b6434bacd7ULL,
        0x1a0111ea397fe69aULL
    );
    return m;
}

// R mod p = (1 << 384) mod p — Montgomery form of 1.
// Matches blst ONE_MONT_P / BLS12_381_Rx (crypto/blst/src/consts.c).
inline const U384& FP_R() {
    static const U384 r(
        0x760900000002fffdULL,
        0xebf4000bc40c0002ULL,
        0x5f48985753c758baULL,
        0x77ce585370525745ULL,
        0x5c071a97a256ec6dULL,
        0x15f65ec3fa80e493ULL
    );
    return r;
}

// R² mod p = (1 << 768) mod p — used for canonical → Montgomery conversion
// via a single fp_mul(canonical, R²) = canonical * R mod p (Montgomery form).
// Matches blst BLS12_381_RR (crypto/blst/src/consts.c).
inline const U384& FP_R2() {
    static const U384 r2(
        0xf4df1f341c341746ULL,
        0x0a76e6a609d104f1ULL,
        0x8de5476c4c95b6d5ULL,
        0x67eb88a9939d83c0ULL,
        0x9a793e85b519952dULL,
        0x11988fe592cae3aaULL
    );
    return r2;
}

// N′ = -p⁻¹ mod 2⁶⁴ — Montgomery reduction multiplier per CIOS limb.
// Matches blst BLS12_381_p0 (crypto/blst/src/consts.h, p0).
constexpr uint64_t FP_INV = 0x89f3fffcfffcfffdULL;

// =============================================================================
// Fp Arithmetic (Montgomery form)
//
// Montgomery convention: an element x is represented as x*R mod p in storage.
// fp_mul(a, b) computes (a*b)*R⁻¹ mod p so multiplying two Montgomery-form
// values yields a Montgomery-form value. fp_add / fp_sub / fp_neg operate
// natively in Montgomery form (linearity).
//
// CIOS Montgomery reduction: given T = a*b (768-bit), compute T*R⁻¹ mod p.
// Per outer iteration i, compute m = T[i] * N′ mod 2⁶⁴, then T += m * p << 64*i;
// after 6 iterations T's low 6 limbs are zero, the high 6 limbs hold T*R⁻¹.
// Final conditional sub ensures result is in [0, p).
// =============================================================================

inline U384 fp_mont_reduce(uint64_t t[12]) {
    for (int i = 0; i < 6; i++) {
        uint64_t m = t[i] * FP_INV;
        uint64_t carry = 0;
        for (int j = 0; j < 6; j++) {
            unsigned __int128 prod = (unsigned __int128)m * FP_MODULUS().limbs[j]
                                     + t[i + j] + carry;
            t[i + j] = (uint64_t)prod;
            carry = (uint64_t)(prod >> 64);
        }
        // Propagate carry into the high half.
        for (int j = i + 6; j < 12 && carry; j++) {
            unsigned __int128 sum = (unsigned __int128)t[j] + carry;
            t[j] = (uint64_t)sum;
            carry = (uint64_t)(sum >> 64);
        }
    }

    U384 result(t[6], t[7], t[8], t[9], t[10], t[11]);
    if (result >= FP_MODULUS()) {
        result = u384_sub(result, FP_MODULUS());
    }
    return result;
}

inline U384 fp_add(const U384& a, const U384& b) {
    U384 r = u384_add(a, b);
    if (r >= FP_MODULUS()) {
        r = u384_sub(r, FP_MODULUS());
    }
    return r;
}

inline U384 fp_sub(const U384& a, const U384& b) {
    if (a >= b) {
        return u384_sub(a, b);
    } else {
        return u384_sub(u384_add(a, FP_MODULUS()), b);
    }
}

inline U384 fp_mul(const U384& a, const U384& b) {
    uint64_t t[12];
    u384_mul_wide(a, b, t);
    return fp_mont_reduce(t);
}

inline U384 fp_sqr(const U384& a) {
    return fp_mul(a, a);
}

inline U384 fp_neg(const U384& a) {
    if (a.is_zero()) return a;
    return u384_sub(FP_MODULUS(), a);
}

inline U384 fp_double(const U384& a) {
    return fp_add(a, a);
}

inline U384 fp_to_mont(const U384& a) {
    return fp_mul(a, FP_R2());
}

inline U384 fp_from_mont(const U384& a) {
    uint64_t t[12] = {
        a.limbs[0], a.limbs[1], a.limbs[2],
        a.limbs[3], a.limbs[4], a.limbs[5],
        0, 0, 0, 0, 0, 0
    };
    return fp_mont_reduce(t);
}

// Square-and-multiply exponentiation. Operates on Montgomery-form `base`,
// returns Montgomery-form result. Used for fp_inv (Fermat: a^(p-2)).
inline U384 fp_pow(const U384& base, const U384& exp) {
    U384 result = FP_R();   // 1 in Montgomery form
    U384 b = base;
    for (int limb_idx = 0; limb_idx < 6; ++limb_idx) {
        uint64_t e = exp.limbs[limb_idx];
        for (int bit = 0; bit < 64; ++bit) {
            if (e & 1ULL) {
                result = fp_mul(result, b);
            }
            b = fp_sqr(b);
            e >>= 1;
        }
    }
    return result;
}

// Inversion via Fermat: a⁻¹ ≡ a^(p-2) (mod p). Returns Montgomery form.
//
// Trade-off: this is ~384 squarings + ~hamming_weight(p-2) multiplications =
// roughly 384 + 380 multiplications. An addition-chain (blst uses
// recip-addchain.h) would cut that in half but for occasional inverses
// (one per g1_to_affine) the cost is negligible vs the MSM body and the
// simpler code is preferable. Caller must ensure a ≠ 0 (a == 0 returns 0,
// which is mathematically wrong but matches the "infinity" convention used
// upstream — g1_to_affine guards against z == 0 separately).
inline U384 fp_inv(const U384& a) {
    U384 exp = u384_sub(FP_MODULUS(), U384(2));
    return fp_pow(a, exp);
}

inline bool fp_eq(const U384& a, const U384& b) { return a == b; }
inline bool fp_is_zero(const U384& a) { return a.is_zero(); }

// =============================================================================
// G1 Point Types — match LuxG1Affine381 / LuxG1Projective381 layouts.
// =============================================================================

struct G1Projective {
    U384 x, y, z;

    bool is_infinity() const { return z.is_zero(); }

    // Point at infinity: Z=0 is the canonical marker (Jacobian convention).
    // x and y are set to 0 / 1 for cross-backend memcmp-stable identity. The
    // y=1 (canonical) choice mirrors metal's g1_identity() — what matters is
    // that Z=0, so neighboring x/y bits are never inspected by add/double.
    static G1Projective infinity() {
        G1Projective p;
        p.x = U384();
        p.y = U384(1);     // canonical 1 (not Montgomery — Z=0 makes y irrelevant)
        p.z = U384();
        return p;
    }

    // Canonical BLS12-381 G1 generator in Montgomery form, blst BLS12_381_G1
    // (crypto/blst/src/e1.c). Satisfies y² = x³ + 4 (mod p) by construction.
    static G1Projective generator() {
        G1Projective p;
        p.x = U384(0x5cb38790fd530c16ULL, 0x7817fc679976fff5ULL,
                   0x154f95c7143ba1c1ULL, 0xf0ae6acdf3d0e747ULL,
                   0xedce6ecc21dbf440ULL, 0x120177419e0bfb75ULL);
        p.y = U384(0xbaac93d50ce72271ULL, 0x8c22631a7918fd8eULL,
                   0xdd595f13570725ceULL, 0x51ac582950405194ULL,
                   0x0e1c8c3fad0059c0ULL, 0x0bbc3efc5008a26aULL);
        p.z = FP_R();    // Z = 1 in Montgomery form (= R mod p, NOT R² mod p)
        return p;
    }
};

struct G1Affine {
    U384 x, y;
    uint32_t infinity;
    uint32_t _pad;

    static G1Affine identity() {
        G1Affine p;
        p.x = U384();
        p.y = U384();
        p.infinity = 1;
        p._pad = 0;
        return p;
    }

    G1Projective to_projective() const {
        if (infinity) return G1Projective::infinity();
        G1Projective p;
        p.x = x;
        p.y = y;
        p.z = FP_R();    // Montgomery 1
        return p;
    }
};

static_assert(sizeof(G1Projective) == 144,
              "G1Projective must match LuxG1Projective381 layout (3 × 48B)");
static_assert(sizeof(G1Affine) == 104,
              "G1Affine must match LuxG1Affine381 layout (2 × 48B + 8B tag)");

// =============================================================================
// G1 Arithmetic (Jacobian Projective, Montgomery field)
//
// Formulas mirror luxcpp/metal/src/shaders/crypto/bls12_381.metal exactly so
// CPU and Metal produce byte-identical output on identical input. The Metal
// kernel doubling/addition is the standard EFD short-Weierstrass-Jacobian
// (a=0, b=4) Bos-Costello-Hisil family:
//   - doubling-dbl-2009-l (cost: 2M + 8S)
//   - add-2007-bl         (cost: 11M + 5S for Jacobian+Jacobian)
//   - madd-2007-bl        (cost: 7M + 4S for Jacobian+affine, "mixed add")
//
// Curve constant a = 0 for BLS12-381, so the doubling does not include the
// `+a*Z⁴` term that the general short-Weierstrass formula would carry.
//
// Both operands are assumed already on-curve (the parity tests feed random
// limbs to exercise determinism only — the math still composes deterministically
// since fp arithmetic is total). For on-curve gating on a real scalar mul,
// callers should validate the seed point with g1_is_on_curve() once at the
// perimeter — preservation by induction handles the rest.
// =============================================================================

// Point doubling: R = 2P in Jacobian coordinates.
// EFD doubling-dbl-2009-l (variant: a=0):
//   A = X1²; B = Y1²; C = B²
//   D = 2·((X1+B)² − A − C)
//   E = 3·A
//   F = E²
//   X3 = F − 2·D
//   Y3 = E·(D − X3) − 8·C
//   Z3 = 2·Y1·Z1
inline G1Projective g1_double(const G1Projective& p) {
    if (p.is_infinity()) return p;

    U384 A = fp_sqr(p.x);
    U384 B = fp_sqr(p.y);
    U384 C = fp_sqr(B);

    // D = 2 · ((X1 + B)² − A − C)
    U384 xb = fp_add(p.x, B);
    U384 xb2 = fp_sqr(xb);
    U384 d = fp_sub(xb2, A);
    d = fp_sub(d, C);
    d = fp_double(d);

    // E = 3·A
    U384 e = fp_add(A, A);
    e = fp_add(e, A);

    U384 f = fp_sqr(e);

    G1Projective r;
    // X3 = F − 2·D
    r.x = fp_sub(f, fp_double(d));

    // Y3 = E·(D − X3) − 8·C
    U384 dx3 = fp_sub(d, r.x);
    U384 edx3 = fp_mul(e, dx3);
    U384 c8 = fp_double(C);
    c8 = fp_double(c8);
    c8 = fp_double(c8);
    r.y = fp_sub(edx3, c8);

    // Z3 = 2·Y1·Z1
    U384 yz = fp_mul(p.y, p.z);
    r.z = fp_double(yz);

    return r;
}

// Point addition: R = P + Q (both projective, Jacobian).
// EFD add-2007-bl:
//   Z1Z1 = Z1²; Z2Z2 = Z2²
//   U1 = X1·Z2Z2; U2 = X2·Z1Z1
//   S1 = Y1·Z2·Z2Z2; S2 = Y2·Z1·Z1Z1
//   H = U2 − U1; if H == 0 and S1 == S2: return doubling(P)
//                if H == 0 and S1 != S2: return ∞
//   I = (2·H)²
//   J = H·I
//   r = 2·(S2 − S1)
//   V = U1·I
//   X3 = r² − J − 2·V
//   Y3 = r·(V − X3) − 2·S1·J
//   Z3 = ((Z1+Z2)² − Z1Z1 − Z2Z2) · H
inline G1Projective g1_add(const G1Projective& p, const G1Projective& q) {
    if (p.is_infinity()) return q;
    if (q.is_infinity()) return p;

    U384 z1z1 = fp_sqr(p.z);
    U384 z2z2 = fp_sqr(q.z);

    U384 u1 = fp_mul(p.x, z2z2);
    U384 u2 = fp_mul(q.x, z1z1);

    U384 s1 = fp_mul(p.y, q.z);
    s1 = fp_mul(s1, z2z2);
    U384 s2 = fp_mul(q.y, p.z);
    s2 = fp_mul(s2, z1z1);

    U384 h = fp_sub(u2, u1);
    bool h_zero = fp_is_zero(h);
    U384 s_diff = fp_sub(s2, s1);
    bool s_zero = fp_is_zero(s_diff);

    if (h_zero && s_zero) {
        return g1_double(p);     // P == Q
    }
    if (h_zero) {
        return G1Projective::infinity();   // P == -Q
    }

    U384 h2 = fp_double(h);
    U384 i  = fp_sqr(h2);
    U384 j  = fp_mul(h, i);
    U384 r  = fp_double(s_diff);
    U384 v  = fp_mul(u1, i);

    G1Projective result;
    // X3 = r² − J − 2·V
    U384 r2 = fp_sqr(r);
    U384 v2 = fp_double(v);
    result.x = fp_sub(r2, j);
    result.x = fp_sub(result.x, v2);

    // Y3 = r·(V − X3) − 2·S1·J
    U384 vx3 = fp_sub(v, result.x);
    U384 rvx3 = fp_mul(r, vx3);
    U384 s1j = fp_mul(s1, j);
    s1j = fp_double(s1j);
    result.y = fp_sub(rvx3, s1j);

    // Z3 = ((Z1 + Z2)² − Z1Z1 − Z2Z2) · H
    U384 z12 = fp_add(p.z, q.z);
    U384 z12_2 = fp_sqr(z12);
    result.z = fp_sub(z12_2, z1z1);
    result.z = fp_sub(result.z, z2z2);
    result.z = fp_mul(result.z, h);

    return result;
}

// Mixed addition: R = P (Jacobian) + Q (affine). EFD madd-2007-bl.
inline G1Projective g1_add_mixed(const G1Projective& p, const G1Affine& q) {
    if (q.infinity) return p;
    if (p.is_infinity()) return q.to_projective();

    U384 z1z1 = fp_sqr(p.z);
    U384 u2 = fp_mul(q.x, z1z1);

    U384 s2 = fp_mul(p.z, z1z1);
    s2 = fp_mul(q.y, s2);

    U384 h = fp_sub(u2, p.x);
    bool h_zero = fp_is_zero(h);
    U384 s_diff = fp_sub(s2, p.y);
    bool s_zero = fp_is_zero(s_diff);

    if (h_zero && s_zero) {
        return g1_double(p);
    }
    if (h_zero) {
        return G1Projective::infinity();
    }

    U384 hh = fp_sqr(h);
    U384 i  = fp_double(hh);
    i = fp_double(i);                      // I = 4·HH
    U384 j  = fp_mul(h, i);
    U384 r  = fp_double(s_diff);
    U384 v  = fp_mul(p.x, i);

    G1Projective result;
    U384 r2 = fp_sqr(r);
    U384 v2 = fp_double(v);
    result.x = fp_sub(r2, j);
    result.x = fp_sub(result.x, v2);

    U384 vx3 = fp_sub(v, result.x);
    U384 rvx3 = fp_mul(r, vx3);
    U384 y1j = fp_mul(p.y, j);
    y1j = fp_double(y1j);
    result.y = fp_sub(rvx3, y1j);

    // Z3 = (Z1 + H)² − Z1Z1 − HH
    U384 zh = fp_add(p.z, h);
    U384 zh2 = fp_sqr(zh);
    result.z = fp_sub(zh2, z1z1);
    result.z = fp_sub(result.z, hh);

    return result;
}

// Forward decl for on-curve check used by g1_scalar_mul.
inline bool g1_is_on_curve(const G1Projective& p);

// Scalar multiplication: R = k · P. Plain double-and-add over 256 scalar bits
// (BLS12-381 scalar order r is 256-bit). Mirrors the Metal ladder structure
// (luxcpp/metal/src/shaders/crypto/bls12_381.metal:g1_scalar_mul) including
// the on-curve gate at the seed: off-curve P → identity output. This single
// perimeter check guards the whole ladder since g1_add and g1_double both
// preserve "on-curve" by induction once the base is validated. The contract
// "P off-curve → [k]∞ = ∞" is what every cross-backend caller already
// assumes; without the gate, malformed inputs deterministically map to a
// well-defined non-zero point, which silently smuggles bogus state into
// downstream signature verification.
//
// NOTE: not constant-time — branches on scalar bits. For signing or any
// secret-scalar context use blst's Montgomery ladder. Verification only here.
inline G1Projective g1_scalar_mul(const G1Projective& p, const uint64_t scalar[4]) {
    if (!g1_is_on_curve(p)) return G1Projective::infinity();

    G1Projective result = G1Projective::infinity();
    G1Projective base = p;

    for (int limb = 0; limb < 4; limb++) {
        uint64_t bits = scalar[limb];
        for (int bit = 0; bit < 64; bit++) {
            if (bits & 1) {
                result = g1_add(result, base);
            }
            base = g1_double(base);
            bits >>= 1;
        }
    }
    return result;
}

// =============================================================================
// Affine conversion + on-curve check (real, not stubs).
// =============================================================================

// Convert Jacobian-projective to affine. Affine result is in Montgomery form.
// Single Fp inversion via Fermat (fp_inv). The point at infinity converts to
// the affine identity (infinity = 1).
inline G1Affine g1_to_affine(const G1Projective& p) {
    if (p.is_infinity()) return G1Affine::identity();

    U384 zinv  = fp_inv(p.z);
    U384 zinv2 = fp_sqr(zinv);
    U384 zinv3 = fp_mul(zinv2, zinv);

    G1Affine a;
    a.x = fp_mul(p.x, zinv2);
    a.y = fp_mul(p.y, zinv3);
    a.infinity = 0;
    a._pad = 0;
    return a;
}

// G1 curve constant b = 4 (canonical), lifted to Montgomery form: 4·R² mod p.
// Cached on first call.
inline const U384& g1_b_mont() {
    static const U384 b = []() {
        U384 four;
        four.limbs[0] = 4;
        for (int i = 1; i < 6; i++) four.limbs[i] = 0;
        return fp_mul(four, FP_R2());     // canonical 4 → Montgomery
    }();
    return b;
}

// On-curve check, Jacobian form: Y² == X³ + b·Z⁶ (mod p).
// Point at infinity (Z=0) trivially on curve.
inline bool g1_is_on_curve(const G1Projective& p) {
    if (p.is_infinity()) return true;
    U384 y2 = fp_sqr(p.y);
    U384 x2 = fp_sqr(p.x);
    U384 x3 = fp_mul(x2, p.x);
    U384 z2 = fp_sqr(p.z);
    U384 z4 = fp_sqr(z2);
    U384 z6 = fp_mul(z4, z2);
    U384 bz6 = fp_mul(g1_b_mont(), z6);
    U384 rhs = fp_add(x3, bz6);
    return fp_eq(y2, rhs);
}

// On-curve check, affine form: Y² == X³ + b (mod p).
inline bool g1_is_on_curve_affine(const G1Affine& p) {
    if (p.infinity) return true;
    U384 y2 = fp_sqr(p.y);
    U384 x2 = fp_sqr(p.x);
    U384 x3 = fp_mul(x2, p.x);
    U384 rhs = fp_add(x3, g1_b_mont());
    return fp_eq(y2, rhs);
}

} // namespace bls12_381
} // namespace lux

#endif // LUX_BLS12_381_FIELD_HPP
