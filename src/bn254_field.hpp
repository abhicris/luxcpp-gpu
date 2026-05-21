// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// BN254 Field Arithmetic - Internal shared implementation
//
// Provides U256 (256-bit integers) and BN254 Fr/Fp field operations
// using Montgomery multiplication for efficiency.
//
// Single canonical implementation used by both cpu_backend.cpp and zk_ops.cpp
// inside the libluxgpu.dylib ABI.
//
// ============================================================================
// CO-CANONICAL IMPLEMENTATION NOTE
// ============================================================================
// A second Fp/Fr Montgomery surface lives at:
//   luxcpp/crypto/bn254/cpp/bn254_fp.hpp  (namespace lux::crypto::bn254)
// That copy is the canonical surface for stand-alone CPU crypto components
// outside the GPU dispatcher tree (Pedersen, multi-pippenger, hash-to-curve,
// pairing tower, c-abi entry points).
//
// This copy (namespace lux::bn254) is the fast-path used directly by the GPU
// dispatcher — backend ops (cpu_backend.cpp), MSM, KZG-commit, on-curve
// gates — and ships with the libluxgpu.dylib ABI. Pulling the crypto-tree
// header in here would inject a deeper dependency graph (pairing tower, fp2,
// fp6, fp12) that the GPU TU does not need.
//
// THE TWO IMPLEMENTATIONS MUST STAY BYTE-EQUAL. Every constant below — Fp
// modulus, Fr modulus, Montgomery R, R², -m⁻¹ mod 2⁶⁴ — and every reduction
// step is verified to match the crypto-tree copy via red-team agent
// cross-checks. When you touch one, mirror the change in the other in the
// same commit.
// ============================================================================

#ifndef LUX_BN254_FIELD_HPP
#define LUX_BN254_FIELD_HPP

#include <cstdint>
#include <cstring>

namespace lux {
namespace bn254 {

// =============================================================================
// U256: 256-bit Unsigned Integer (4 x 64-bit limbs, little-endian)
// =============================================================================

struct U256 {
    uint64_t limbs[4];

    U256() : limbs{0, 0, 0, 0} {}
    explicit U256(uint64_t v) : limbs{v, 0, 0, 0} {}
    U256(uint64_t l0, uint64_t l1, uint64_t l2, uint64_t l3)
        : limbs{l0, l1, l2, l3} {}

    bool is_zero() const {
        return limbs[0] == 0 && limbs[1] == 0 && limbs[2] == 0 && limbs[3] == 0;
    }

    bool operator==(const U256& o) const {
        return limbs[0] == o.limbs[0] && limbs[1] == o.limbs[1] &&
               limbs[2] == o.limbs[2] && limbs[3] == o.limbs[3];
    }

    bool operator!=(const U256& o) const { return !(*this == o); }

    bool operator>=(const U256& o) const {
        for (int i = 3; i >= 0; i--) {
            if (limbs[i] > o.limbs[i]) return true;
            if (limbs[i] < o.limbs[i]) return false;
        }
        return true; // equal
    }

    bool operator<(const U256& o) const { return !(*this >= o); }

    // Bit at position i (0 = LSB)
    bool bit(int i) const {
        return (limbs[i / 64] >> (i % 64)) & 1;
    }
};

// =============================================================================
// 256-bit Arithmetic
// =============================================================================

inline uint64_t add_with_carry(uint64_t a, uint64_t b, uint64_t& carry) {
    unsigned __int128 sum = (unsigned __int128)a + b + carry;
    carry = sum >> 64;
    return (uint64_t)sum;
}

inline uint64_t sub_with_borrow(uint64_t a, uint64_t b, uint64_t& borrow) {
    unsigned __int128 diff = (unsigned __int128)a - b - borrow;
    borrow = (diff >> 127) ? 1 : 0;
    return (uint64_t)diff;
}

inline U256 u256_add(const U256& a, const U256& b) {
    U256 r;
    uint64_t carry = 0;
    for (int i = 0; i < 4; i++) {
        r.limbs[i] = add_with_carry(a.limbs[i], b.limbs[i], carry);
    }
    return r;
}

inline U256 u256_sub(const U256& a, const U256& b) {
    U256 r;
    uint64_t borrow = 0;
    for (int i = 0; i < 4; i++) {
        r.limbs[i] = sub_with_borrow(a.limbs[i], b.limbs[i], borrow);
    }
    return r;
}

// Widening multiply: a * b -> 512-bit result in 8 limbs
inline void u256_mul_wide(const U256& a, const U256& b, uint64_t result[8]) {
    std::memset(result, 0, 8 * sizeof(uint64_t));
    for (int i = 0; i < 4; i++) {
        uint64_t carry = 0;
        for (int j = 0; j < 4; j++) {
            unsigned __int128 prod = (unsigned __int128)a.limbs[i] * b.limbs[j]
                                     + result[i + j] + carry;
            result[i + j] = (uint64_t)prod;
            carry = prod >> 64;
        }
        result[i + 4] = carry;
    }
}

// =============================================================================
// BN254 Scalar Field Fr (256 bits)
// Modulus r = 21888242871839275222246405745257275088548364400416034343698204186575808495617
// =============================================================================

inline const U256& FR_MODULUS() {
    static const U256 m(
        0x43e1f593f0000001ULL,
        0x2833e84879b97091ULL,
        0xb85045b68181585dULL,
        0x30644e72e131a029ULL
    );
    return m;
}

// R = 2^256 mod r (Montgomery R) — BN254 scalar field.
// Computed: (1 << 256) % r = 6350874878119819312338956282401532410528162663560392320966563075034087161851
//                          = 0x0e0a77c19a07df2f666ea36f7879462e36fc76959f60cd29ac96341c4ffffffb
// Matches gnark-crypto/ecc/bn254/fr internal Montgomery R representation.
inline const U256& FR_R() {
    static const U256 r(
        0xac96341c4ffffffbULL,
        0x36fc76959f60cd29ULL,
        0x666ea36f7879462eULL,
        0x0e0a77c19a07df2fULL
    );
    return r;
}

// R^2 mod r — BN254 scalar field.
// Matches gnark-crypto v0.20.1 ecc/bn254/fr/element.go rSquare exactly:
//   {1997599621687373223, 6052339484930628067, 10108755138030829701, 150537098327114917}
inline const U256& FR_R2() {
    static const U256 r2(
        0x1bb8e645ae216da7ULL,
        0x53fe3ab1e35c59e3ULL,
        0x8c49833d53bb8085ULL,
        0x0216d0b17f4e44a5ULL
    );
    return r2;
}

// -r^{-1} mod 2^64
constexpr uint64_t FR_INV = 0xc2e1f593efffffffULL;

// Montgomery reduction for Fr
inline U256 fr_mont_reduce(uint64_t t[8]) {
    for (int i = 0; i < 4; i++) {
        uint64_t m = t[i] * FR_INV;
        uint64_t carry = 0;
        for (int j = 0; j < 4; j++) {
            unsigned __int128 prod = (unsigned __int128)m * FR_MODULUS().limbs[j]
                                     + t[i + j] + carry;
            t[i + j] = (uint64_t)prod;
            carry = prod >> 64;
        }
        for (int j = i + 4; j < 8 && carry; j++) {
            unsigned __int128 sum = (unsigned __int128)t[j] + carry;
            t[j] = (uint64_t)sum;
            carry = sum >> 64;
        }
    }

    U256 result(t[4], t[5], t[6], t[7]);
    if (result >= FR_MODULUS()) {
        result = u256_sub(result, FR_MODULUS());
    }
    return result;
}

// Fr addition
inline U256 fr_add(const U256& a, const U256& b) {
    U256 r = u256_add(a, b);
    if (r >= FR_MODULUS()) {
        r = u256_sub(r, FR_MODULUS());
    }
    return r;
}

// Fr subtraction
inline U256 fr_sub(const U256& a, const U256& b) {
    if (a >= b) {
        return u256_sub(a, b);
    } else {
        return u256_sub(u256_add(a, FR_MODULUS()), b);
    }
}

// Fr Montgomery multiplication
inline U256 fr_mul(const U256& a, const U256& b) {
    uint64_t t[8];
    u256_mul_wide(a, b, t);
    return fr_mont_reduce(t);
}

// Convert to Montgomery form
inline U256 fr_to_mont(const U256& a) {
    return fr_mul(a, FR_R2());
}

// Convert from Montgomery form
inline U256 fr_from_mont(const U256& a) {
    uint64_t t[8] = {a.limbs[0], a.limbs[1], a.limbs[2], a.limbs[3], 0, 0, 0, 0};
    return fr_mont_reduce(t);
}

// Fr squaring
inline U256 fr_square(const U256& a) {
    return fr_mul(a, a);
}

// Fr exponentiation
inline U256 fr_pow(const U256& base, const U256& exp) {
    U256 result = FR_R();  // 1 in Montgomery form
    U256 b = base;
    for (int i = 0; i < 256; i++) {
        if (exp.bit(i)) {
            result = fr_mul(result, b);
        }
        b = fr_square(b);
    }
    return result;
}

// Fr inversion via Fermat's little theorem: a^{-1} = a^{r-2}
inline U256 fr_inv(const U256& a) {
    U256 exp = u256_sub(FR_MODULUS(), U256(2));
    return fr_pow(a, exp);
}

// Fr x^5 (Poseidon2 S-box)
inline U256 fr_pow5(const U256& x) {
    U256 x2 = fr_square(x);
    U256 x4 = fr_square(x2);
    return fr_mul(x4, x);
}

// =============================================================================
// BN254 Base Field Fp (256 bits)
// Modulus p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
// =============================================================================

inline const U256& FP_MODULUS() {
    static const U256 m(
        0x3c208c16d87cfd47ULL,
        0x97816a916871ca8dULL,
        0xb85045b68181585dULL,
        0x30644e72e131a029ULL
    );
    return m;
}

inline const U256& FP_R() {
    static const U256 r(
        0xd35d438dc58f0d9dULL,
        0x0a78eb28f5c70b3dULL,
        0x666ea36f7879462cULL,
        0x0e0a77c19a07df2fULL
    );
    return r;
}

inline const U256& FP_R2() {
    static const U256 r2(
        0xf32cfc5b538afa89ULL,
        0xb5e71911d44501fbULL,
        0x47ab1eff0a417ff6ULL,
        0x06d89f71cab8351fULL
    );
    return r2;
}

constexpr uint64_t FP_INV = 0x87d20782e4866389ULL;

inline U256 fp_mont_reduce(uint64_t t[8]) {
    for (int i = 0; i < 4; i++) {
        uint64_t m = t[i] * FP_INV;
        uint64_t carry = 0;
        for (int j = 0; j < 4; j++) {
            unsigned __int128 prod = (unsigned __int128)m * FP_MODULUS().limbs[j]
                                     + t[i + j] + carry;
            t[i + j] = (uint64_t)prod;
            carry = prod >> 64;
        }
        for (int j = i + 4; j < 8 && carry; j++) {
            unsigned __int128 sum = (unsigned __int128)t[j] + carry;
            t[j] = (uint64_t)sum;
            carry = sum >> 64;
        }
    }

    U256 result(t[4], t[5], t[6], t[7]);
    if (result >= FP_MODULUS()) {
        result = u256_sub(result, FP_MODULUS());
    }
    return result;
}

inline U256 fp_add(const U256& a, const U256& b) {
    U256 r = u256_add(a, b);
    if (r >= FP_MODULUS()) {
        r = u256_sub(r, FP_MODULUS());
    }
    return r;
}

inline U256 fp_sub(const U256& a, const U256& b) {
    if (a >= b) {
        return u256_sub(a, b);
    } else {
        return u256_sub(u256_add(a, FP_MODULUS()), b);
    }
}

inline U256 fp_mul(const U256& a, const U256& b) {
    uint64_t t[8];
    u256_mul_wide(a, b, t);
    return fp_mont_reduce(t);
}

inline U256 fp_square(const U256& a) {
    return fp_mul(a, a);
}

inline U256 fp_to_mont(const U256& a) {
    return fp_mul(a, FP_R2());
}

inline U256 fp_from_mont(const U256& a) {
    uint64_t t[8] = {a.limbs[0], a.limbs[1], a.limbs[2], a.limbs[3], 0, 0, 0, 0};
    return fp_mont_reduce(t);
}

inline U256 fp_neg(const U256& a) {
    if (a.is_zero()) return a;
    return u256_sub(FP_MODULUS(), a);
}

inline U256 fp_double(const U256& a) {
    return fp_add(a, a);
}

inline U256 fp_pow(const U256& base, const U256& exp) {
    U256 result = FP_R();
    U256 b = base;
    for (int i = 0; i < 256; i++) {
        if (exp.bit(i)) {
            result = fp_mul(result, b);
        }
        b = fp_square(b);
    }
    return result;
}

inline U256 fp_inv(const U256& a) {
    U256 exp = u256_sub(FP_MODULUS(), U256(2));
    return fp_pow(a, exp);
}

// =============================================================================
// Poseidon2 for BN254 scalar field Fr
//
// Canonical parameters: t=2, rF=6, rP=50, sBox degree d=5.
// Reference: gnark-crypto v0.20.1 (github.com/consensys/gnark-crypto),
//   ecc/bn254/fr/poseidon2 — NewDefaultPermutation() / Compress(L, R).
// Round constants seeded by Keccak-256 chain with prefix
//   "Poseidon2-BN254[t=2,rF=6,rP=50,d=5]"
// and bit-exact match the canonical values in
//   luxcpp/crypto/poseidon/cpp/poseidon_constants.hpp (gnark-derived).
//
// External matrix M_E = [[2,1],[1,2]]:
//   sum = s0 + s1
//   s0' = s0 + sum   (= 2*s0 + s1)
//   s1' = s1 + sum   (= s0 + 2*s1)
//
// Internal matrix M_I = [[2,1],[1,3]]:
//   sum = s0 + s1
//   s0' = s0 + sum    (= 2*s0 + s1)
//   s1' = 2*s1 + sum  (= s0 + 3*s1)
//
// Compress(L, R) contract (gnark Davies-Meyer-like):
//   (s0, s1) := permutation(L, R)
//   output  := s1 + R                  (mod r)
// =============================================================================

// gnark-crypto BN254 Poseidon2 (t=2, rF=6, rP=50, d=5) canonical round keys,
// big-endian 32-byte hex from luxcpp/crypto/poseidon/cpp/poseidon_constants.hpp.
//
// Layout: 3 pre-full rounds (2 lanes each) + 50 partial rounds (1 lane) + 3
// post-full rounds (2 lanes each). Total 3*2 + 50 + 3*2 = 62 field elements.
constexpr const char* P2_FULL_PRE_HEX[3][2] = {
    { "0x1da4d6adfb0d0b494584f763db50a81908580a5f5e295e168b9b8d31770fac4f",
      "0x0946129a2e33b4e819707a56a3b3790eab80d0a0c7a0c63451fab2a59acc074c" },
    { "0x2a39b9d5376afd35580abd6952986570867b87303b07140268794dad4b8f82ea",
      "0x27605717d1245c20c546b3c7014e5fa3e4a70e66ecd6de5d32448eea5e3069b2" },
    { "0x24c896cb2594e17b973653193a470ed7e771ebb09a228d638e50809c03773632",
      "0x0911096c45dd9cda0d61d783957003db6d8701c7869a919ad8042e1b7d597a49" },
};

constexpr const char* P2_PARTIAL_HEX[50] = {
    "0x26ff6166f1e4b99e27eee6d352a8ce26f1daba01aad28021f11f38a70603afdc",
    "0x008e2faedcf76d08ad6591ff90e50fea79bcb5e18cfb7d954d5b89437bf64b7e",
    "0x19c9da2379b598ace3ad4d1872470830f6184a3cec71eeb632f98820eb353d78",
    "0x0f7c4eb15d8b0b62a8f6a090ec9610a2ab3dfcdb57e2539aa459a40583dfe96b",
    "0x18b99417dc26b5e079750eba282362d1d46900b47dd5ff809171588b08ac3983",
    "0x1ee044081160b3eee2d4493feab82141c73f1c054b76320a8848af08a8d91a26",
    "0x29bb95c8763efd3e0e87f5df12ee8a150455b6d7a14780d19122220366c258dc",
    "0x22c23eec9cb13ff8a3ee9a363d740653215e8991f7f9ec12067b4705e9a5c9fb",
    "0x23589e033a31a667680c8b18926c3be09115c7644c4f905cc7deefc1690b42dc",
    "0x304e99b887f2e1e92c9c0cde5f2bdd4764f60b98a219f1f0dd64ec938a6a247c",
    "0x22e817865236ad3a76fbe88bbdf31fcae792f326271d53a3a493b2de7f7d8b4c",
    "0x10c9efe573e86fa5b238a3f5c70a00bf02bc7dcfcc4878e026b77c881dc8b1c9",
    "0x0a94f16be920d85f4d6f80e745c6bddbc084f309edffef023ea283c72b89bbb6",
    "0x23ed72b4d01d14e3c7888fedb770494abc2c1ea81d6465b5df3da0ebcd69101a",
    "0x17c5115640e4cebeed0e6cbb511ac38498df815a77cb162de8d8f1022eb6bb74",
    "0x2e507fcca290d0d9cf765245750eb04773e09e1fc813959fb99680a82772e4fc",
    "0x0d4a98999f5b39176af6cce65c8d12162433f055cb71d70dfc8803013292bbbf",
    "0x238d8022cc09c21ab3c01261a03dc125321d829e22a7a3b7a1bd3c335eccfa21",
    "0x010cd8e4c2b7051cb81dc8292e35d8e943ce365613d5b39770e454ed9f4ae165",
    "0x088027e54f2a3604b11178cf0ea3c6aa861173a90fb231238e03539590ecc027",
    "0x1b840f5311a2b1d4b4cd7aa7e5a9a6d161165468daa938108302b73e464819db",
    "0x2bf51a5da1828a1cf9b764b1e16c15929a3a346e44198ea0cb366fcd8db78dc1",
    "0x206ad089d8d296ffe68a6a86767a7fe726b8872f9c7beef9d56a3a50f6f23827",
    "0x24d19193171494fa1a54e0a99ac16d05eaec4b6d617c7c199fc07ff88eac550c",
    "0x1dd654a2ca9d9f24f33d88246a40dfb32c40662278b9c0b995d9f9fbaf152138",
    "0x0d171025c925f6e259d20ecbd3a601108c85f05b0fe7793b8acf57f3789785e4",
    "0x055bef435a43aec245cd99ccb0f7c8791d9e8cf2b80d95dd98b9908fed877d55",
    "0x10d2ac8c61c8a2e88a2a3f42d9359a14be63d0ad4cfd9f203b75765d0e595f0e",
    "0x103479710e70996982a84057ec3ba6b2254d7966ddc41e85296e3d0790dcfa56",
    "0x2a366f0448fda3c05914ffb48c765da8de96f9aa340db1638225f8372921807b",
    "0x16be0fb8ef62da17919b6e0378d00594153bb8899aeb686c04626b63285837a4",
    "0x0417038500e9d06c60abbc7f0d0d24c32dec8a0b2aa5a4d52cfd8c78a15bc370",
    "0x26a6873b43ffd2ccf66ec6f4493ff9b54f4d76480bc486a3e5a0308fdd013812",
    "0x0a3314a838f32630a96251914fe5ad262f3db9b2aa8aa9f7391922d36278c498",
    "0x0fde0c5429a6beb07f462d4821f48f86aeadb46a090b15a044f4b59399027da4",
    "0x0abc2d5049972a6b9b357e4163793b0bb517e1eb535a984df11a1c89cda2c8a9",
    "0x0dab51d6e3ebfa661d21722fb21e55051b427a5f173f7f17735205dbb77c464e",
    "0x29c36622598b511d51af6cc37123652fb21be5c2d68fb8efe9b92e70a8c1ae03",
    "0x2c03ec80adac2a33ae846bc0b700d0bcc41c4096e53ac6990d6bbe7ea2fbc85c",
    "0x0918fdbe9cf3a59fbdb4c6852d065105317303116017d893b8b521e3cebe1e0d",
    "0x1f19ec22e69ca33f599dd13cd7e495a8176a79df4f7acf79a9d2135acabe2359",
    "0x1c4b037c8ae85ee1eb32b872eb7f76928c4c76b29ceb001346447b2911080704",
    "0x2b68900ed906616d6c826d0bde341766ba3131e04d420de5af0a69c534efd8db",
    "0x20ca92aa222fcc69448f8dac653c8daaa180ff6dfb397cef723d4f0c782bc7f0",
    "0x10d22d05bdff6bb375276fc82057db337045a5ab7ac053941f6186289b66b2b6",
    "0x0b1ffdbb529367bb98f32ba45784cb435aa910b4a00636d1e5ca79e88bdd6cd9",
    "0x2da32b38e7984bc2ed757ec705eccf8282c7b4f82e5e515f6f89bcc33022ce9f",
    "0x042593ad87403f6d2674b8b55a886725b87eb33958031e94d292cecc6abed1bb",
    "0x181fa1b4d067783a19d7367bf49b3f01051faedab463a6de9308fbd6e7d419f1",
    "0x15aaa6cc9b7900b15683c95515c26028a8e35b00ed8a815c34927188c60de660",
};

constexpr const char* P2_FULL_POST_HEX[3][2] = {
    { "0x1bf28a93209084bbbc63234f057254c280b1a636f5a0eced6787320212f75a7a",
      "0x1cdb8c8bee5426f02cd9e229776118f156273b312f805c8e6f8c9d81a620cb6f" },
    { "0x08299c0abf196d53162e0facb5f1876f516df2505cc387a0f8ea0e8760d5ca7e",
      "0x221643d205fe82778a7b7b58cb65c4962d76c0072cabd1124117269d7c710b8a" },
    { "0x2d036a95f81cf49bb7a0143a28c88767f6bd10c3f74b22db487920d43343dbff",
      "0x08a50897c06aafe6ea414fb1bceca2267cd4a39486729fbc6d5d1bb7a172ebd2" },
};

// Parse a "0x..." big-endian 32-byte hex string into a canonical U256 with
// little-endian limbs. Truncates / pads to 64 hex chars. Skips leading 0x.
inline U256 u256_from_be_hex(const char* s) {
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    // bytes[0] is MSB, bytes[31] is LSB.
    uint8_t bytes[32] = {0};
    int len = 0; while (s[len]) ++len;
    int pad = 64 - len;
    if (pad < 0) pad = 0;  // truncate input never expected for our 32B hex
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    for (int i = 0; i < len; ++i) {
        int nibble = hex(s[i]);
        int dst = (pad + i) / 2;
        if ((pad + i) % 2 == 0) bytes[dst] = (uint8_t)(nibble << 4);
        else bytes[dst] |= (uint8_t)nibble;
    }
    // limb 3 = bytes[0..7], limb 0 = bytes[24..31] (BE → LE limb layout).
    U256 r;
    for (int i = 0; i < 4; ++i) {
        const uint8_t* p = bytes + (3 - i) * 8;
        r.limbs[i] = ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) |
                     ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32) |
                     ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) |
                     ((uint64_t)p[6] <<  8) | ((uint64_t)p[7]);
    }
    return r;
}

// Round-key cache in Montgomery form. Parsed once on first use.
struct Poseidon2T2Keys {
    U256 full_pre[3][2];
    U256 partial[50];
    U256 full_post[3][2];
    bool loaded;
};

inline Poseidon2T2Keys& p2_keys() {
    static Poseidon2T2Keys k = {};
    if (!k.loaded) {
        for (int i = 0; i < 3; ++i) {
            k.full_pre[i][0]  = fr_to_mont(u256_from_be_hex(P2_FULL_PRE_HEX[i][0]));
            k.full_pre[i][1]  = fr_to_mont(u256_from_be_hex(P2_FULL_PRE_HEX[i][1]));
        }
        for (int i = 0; i < 50; ++i) {
            k.partial[i]      = fr_to_mont(u256_from_be_hex(P2_PARTIAL_HEX[i]));
        }
        for (int i = 0; i < 3; ++i) {
            k.full_post[i][0] = fr_to_mont(u256_from_be_hex(P2_FULL_POST_HEX[i][0]));
            k.full_post[i][1] = fr_to_mont(u256_from_be_hex(P2_FULL_POST_HEX[i][1]));
        }
        k.loaded = true;
    }
    return k;
}

// External matrix M_E = [[2,1],[1,2]]:
//   sum = s0 + s1; s0 += sum; s1 += sum  (operates on Montgomery form)
inline void p2_mat_external(U256& s0, U256& s1) {
    U256 sum = fr_add(s0, s1);
    s0 = fr_add(s0, sum);
    s1 = fr_add(s1, sum);
}

// Internal matrix M_I = [[2,1],[1,3]]:
//   sum = s0 + s1; s0 += sum; s1 = 2*s1 + sum
inline void p2_mat_internal(U256& s0, U256& s1) {
    U256 sum = fr_add(s0, s1);
    s0 = fr_add(s0, sum);
    U256 two_s1 = fr_add(s1, s1);
    s1 = fr_add(two_s1, sum);
}

// Poseidon2-BN254 (t=2) compress: gnark Compress(L, R) returns
//   permutation(L, R)[1] + R   (mod r)
// where L, R, and the return are canonical (non-Montgomery) Fr elements.
//
// Inputs and output of `poseidon2_compress` are canonical Fr (caller-side
// representation matching `cpu_op_poseidon2_hash`'s u64-limb little-endian).
inline void poseidon2_compress(U256* out, const U256* left, const U256* right) {
    const Poseidon2T2Keys& k = p2_keys();

    // Lift L, R into Montgomery form. Save original R (canonical) for the
    // post-permutation feed-forward sum.
    U256 s0 = fr_to_mont(*left);
    U256 s1 = fr_to_mont(*right);
    U256 r_mont = s1;  // == fr_to_mont(*right)

    // Initial external matrix (gnark performs M_E before the first round).
    p2_mat_external(s0, s1);

    // 3 pre-full rounds: addRK → sBox both → matExternal
    for (int i = 0; i < 3; ++i) {
        s0 = fr_add(s0, k.full_pre[i][0]);
        s1 = fr_add(s1, k.full_pre[i][1]);
        s0 = fr_pow5(s0);
        s1 = fr_pow5(s1);
        p2_mat_external(s0, s1);
    }

    // 50 partial rounds: addRK (lane 0 only) → sBox (lane 0 only) → matInternal
    for (int i = 0; i < 50; ++i) {
        s0 = fr_add(s0, k.partial[i]);
        s0 = fr_pow5(s0);
        p2_mat_internal(s0, s1);
    }

    // 3 post-full rounds: addRK → sBox both → matExternal
    for (int i = 0; i < 3; ++i) {
        s0 = fr_add(s0, k.full_post[i][0]);
        s1 = fr_add(s1, k.full_post[i][1]);
        s0 = fr_pow5(s0);
        s1 = fr_pow5(s1);
        p2_mat_external(s0, s1);
    }

    // Davies-Meyer feed-forward: out = s1 + R_mont  (all in Montgomery), then
    // convert out of Montgomery. Equivalently fr_to_mont(fr_from_mont(s1) + *right).
    U256 sum_mont = fr_add(s1, r_mont);
    *out = fr_from_mont(sum_mont);
}

// =============================================================================
// G1 Point Operations (Projective Coordinates)
// =============================================================================

struct G1Projective {
    U256 x, y, z;

    bool is_infinity() const { return z.is_zero(); }

    static G1Projective infinity() {
        G1Projective p;
        p.x = FP_R();  // 1
        p.y = FP_R();  // 1
        p.z = U256();  // 0
        return p;
    }

    static G1Projective generator() {
        G1Projective p;
        p.x = fp_to_mont(U256(1));
        p.y = fp_to_mont(U256(2));
        p.z = FP_R();
        return p;
    }
};

struct G1Affine {
    U256 x, y;
    bool infinity;

    static G1Affine identity() {
        G1Affine p;
        p.x = U256();
        p.y = U256();
        p.infinity = true;
        return p;
    }

    G1Projective to_projective() const {
        G1Projective p;
        if (infinity) {
            return G1Projective::infinity();
        }
        p.x = x;
        p.y = y;
        p.z = FP_R();
        return p;
    }
};

// Point doubling: 2P
inline G1Projective g1_double(const G1Projective& p) {
    if (p.is_infinity()) return p;

    U256 A = fp_square(p.x);
    U256 B = fp_square(p.y);
    U256 C = fp_square(B);

    U256 xpb = fp_add(p.x, B);
    U256 D = fp_double(fp_sub(fp_square(xpb), fp_add(A, C)));

    U256 E = fp_add(fp_double(A), A);  // 3*A (since a=0 for BN254)
    U256 F = fp_square(E);

    G1Projective r;
    r.x = fp_sub(F, fp_double(D));
    r.y = fp_sub(fp_mul(E, fp_sub(D, r.x)), fp_double(fp_double(fp_double(C))));
    r.z = fp_double(fp_mul(p.y, p.z));

    return r;
}

// Point addition: P + Q
inline G1Projective g1_add(const G1Projective& p, const G1Projective& q) {
    if (p.is_infinity()) return q;
    if (q.is_infinity()) return p;

    U256 z1z1 = fp_square(p.z);
    U256 z2z2 = fp_square(q.z);
    U256 u1 = fp_mul(p.x, z2z2);
    U256 u2 = fp_mul(q.x, z1z1);
    U256 s1 = fp_mul(fp_mul(p.y, q.z), z2z2);
    U256 s2 = fp_mul(fp_mul(q.y, p.z), z1z1);

    if (u1 == u2) {
        if (s1 == s2) {
            return g1_double(p);
        } else {
            return G1Projective::infinity();
        }
    }

    U256 h = fp_sub(u2, u1);
    U256 i = fp_square(fp_double(h));
    U256 j = fp_mul(h, i);
    U256 rr = fp_double(fp_sub(s2, s1));
    U256 v = fp_mul(u1, i);

    G1Projective result;
    result.x = fp_sub(fp_sub(fp_square(rr), j), fp_double(v));
    result.y = fp_sub(fp_mul(rr, fp_sub(v, result.x)), fp_double(fp_mul(s1, j)));
    result.z = fp_mul(fp_sub(fp_square(fp_add(p.z, q.z)), fp_add(z1z1, z2z2)), h);

    return result;
}

// Mixed addition (affine + projective)
inline G1Projective g1_add_mixed(const G1Projective& p, const G1Affine& q) {
    if (q.infinity) return p;
    if (p.is_infinity()) return q.to_projective();

    U256 z1z1 = fp_square(p.z);
    U256 u2 = fp_mul(q.x, z1z1);
    U256 s2 = fp_mul(fp_mul(q.y, p.z), z1z1);

    if (p.x == u2) {
        if (p.y == s2) {
            return g1_double(p);
        } else {
            return G1Projective::infinity();
        }
    }

    U256 h = fp_sub(u2, p.x);
    U256 hh = fp_square(h);
    U256 i = fp_double(fp_double(hh));
    U256 j = fp_mul(h, i);
    U256 rr = fp_double(fp_sub(s2, p.y));
    U256 v = fp_mul(p.x, i);

    G1Projective result;
    result.x = fp_sub(fp_sub(fp_square(rr), j), fp_double(v));
    result.y = fp_sub(fp_mul(rr, fp_sub(v, result.x)), fp_double(fp_mul(p.y, j)));
    result.z = fp_sub(fp_square(fp_add(p.z, h)), fp_add(z1z1, hh));

    return result;
}

// Scalar multiplication: k * P
inline G1Projective g1_scalar_mul(const G1Projective& p, const U256& k) {
    G1Projective result = G1Projective::infinity();
    G1Projective base = p;

    for (int i = 0; i < 256; i++) {
        if (k.bit(i)) {
            result = g1_add(result, base);
        }
        base = g1_double(base);
    }

    return result;
}

// Convert projective to affine
inline G1Affine g1_to_affine(const G1Projective& p) {
    G1Affine a;
    if (p.is_infinity()) {
        return G1Affine::identity();
    }

    U256 zinv = fp_inv(p.z);
    U256 zinv2 = fp_square(zinv);
    U256 zinv3 = fp_mul(zinv2, zinv);

    a.x = fp_mul(p.x, zinv2);
    a.y = fp_mul(p.y, zinv3);
    a.infinity = false;

    return a;
}

// =============================================================================
// On-curve validation
//
// BN254 G1 short Weierstrass: y² = x³ + 3 (a = 0, b = 3) over Fp.
// In Jacobian projective (X, Y, Z), the relation becomes
//   Y² = X³ + 3·Z⁶  (mod p)
// Point at infinity (Z = 0) is trivially on-curve. Single perimeter check
// guards downstream add / double / scalar-mul ladders by induction.
//
// All inputs are expected in Montgomery form (same convention as the rest
// of this file). The curve constant 3 is lifted to Montgomery once via
// fp_to_mont and cached.
// =============================================================================

inline const U256& g1_b_mont() {
    static const U256 b = fp_to_mont(U256(3));
    return b;
}

inline bool g1_is_on_curve(const G1Projective& p) {
    if (p.is_infinity()) return true;
    U256 y2  = fp_square(p.y);
    U256 x2  = fp_square(p.x);
    U256 x3  = fp_mul(x2, p.x);
    U256 z2  = fp_square(p.z);
    U256 z4  = fp_square(z2);
    U256 z6  = fp_mul(z4, z2);
    U256 bz6 = fp_mul(g1_b_mont(), z6);
    U256 rhs = fp_add(x3, bz6);
    return y2 == rhs;
}

inline bool g1_is_on_curve_affine(const G1Affine& p) {
    if (p.infinity) return true;
    U256 y2  = fp_square(p.y);
    U256 x2  = fp_square(p.x);
    U256 x3  = fp_mul(x2, p.x);
    U256 rhs = fp_add(x3, g1_b_mont());
    return y2 == rhs;
}

// =============================================================================
// Canonical Jacobian representation for cross-backend determinism.
//
// Problem: Jacobian projective (X, Y, Z) is non-unique — the same affine point
// has infinitely many (λ²X, λ³Y, λZ) representations for λ ≠ 0. Two backends
// that compute the same MSM via different addition orders will produce
// algebraically-equal projective points whose raw limbs differ, breaking
// consensus on a chain that compares result bytes byte-exact.
//
// Solution: canonicalize the output by converting to affine (Z=1) then promoting
// back into projective coordinates with Z = R mod p (Montgomery 1). This gives
// exactly ONE representative per curve point. The point at infinity canonicalizes
// to (0, 0, 0) so the all-zero-limbs comparison continues to be the infinity
// predicate that every backend tests against.
//
// Cost: one Fp inversion + a couple of multiplications. Negligible vs the MSM
// body itself, paid once at the end.
//
// Contract: matches the Montgomery-form layout used everywhere in this tree —
// `x_mont = x * R mod p`, `y_mont = y * R mod p`, `z = R mod p` for non-identity;
// `(0, 0, 0)` for identity.
// =============================================================================
inline G1Projective g1_canonicalize_proj(const G1Projective& p) {
    G1Projective r;
    if (p.is_infinity()) {
        // Identity → all-zero. Every backend agrees on this representation.
        r.x = U256();
        r.y = U256();
        r.z = U256();
        return r;
    }
    G1Affine a = g1_to_affine(p);
    r.x = a.x;
    r.y = a.y;
    r.z = FP_R();  // Montgomery 1
    return r;
}

} // namespace bn254
} // namespace lux

#endif // LUX_BN254_FIELD_HPP
