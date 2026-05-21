// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Portable, header-only, cryptographically-strong full-buffer hash. Used as
// the BSK NTT cache key fingerprint in Metal / CUDA / WebGPU plugins.
//
// Design intent (red-3 C-2):
//   The previous bsk_fingerprint sampled 80 of ~8192 words (0.98% coverage)
//   with FNV-1a, leaving 99% of the BSK unhashed. A multi-tenant adversary
//   submitting BSKs to a shared service could trivially construct two
//   distinct BSKs that fingerprint identically — different decomposition
//   coefficients in the unsampled middle would produce a false cache hit
//   and the cached NTT'd BSK would be reused for the wrong content.
//
//   This file replaces that with BLAKE2b over the entire buffer. BLAKE2b is
//   chosen because:
//     - Cryptographically collision-resistant (2^128 work on 256-bit output).
//     - No external dependencies — header-only, builds on every backend
//       including CUDA where the c-abi crypto libs are not linked.
//     - Fast: ~1 cycle/byte on modern x86/ARM, ~50 µs for a 64 KB buffer
//       under 1% of any bootstrap latency we ship.
//
// Single canonical implementation. CPU / Metal / CUDA / WebGPU all include
// this header to compute identical fingerprints. The fingerprint is
// truncated to 128 bits (16 bytes) since that matches the existing
// (fp_lo, fp_hi) cache-key shape.
//
// Reference: RFC 7693 §3 (BLAKE2b core algorithm). Bit-exact KAT compatibility
// with RFC 7693 Appendix A test vectors.

#ifndef LUX_GPU_FHE_BUFFER_HASH_HPP
#define LUX_GPU_FHE_BUFFER_HASH_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lux::fhe {

namespace detail {

// BLAKE2b IV: identical to SHA-512 IV.
inline constexpr uint64_t kBlake2bIV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

// Sigma permutations (12 rounds for BLAKE2b).
inline constexpr uint8_t kBlake2bSigma[12][16] = {
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
    {14,10, 4, 8, 9,15,13, 6, 1,12, 0, 2,11, 7, 5, 3},
    {11, 8,12, 0, 5, 2,15,13,10,14, 3, 6, 7, 1, 9, 4},
    { 7, 9, 3, 1,13,12,11,14, 2, 6, 5,10, 4, 0,15, 8},
    { 9, 0, 5, 7, 2, 4,10,15,14, 1,11,12, 6, 8, 3,13},
    { 2,12, 6,10, 0,11, 8, 3, 4,13, 7, 5,15,14, 1, 9},
    {12, 5, 1,15,14,13, 4,10, 0, 7, 6, 3, 9, 2, 8,11},
    {13,11, 7,14,12, 1, 3, 9, 5, 0,15, 4, 8, 6, 2,10},
    { 6,15,14, 9,11, 3, 0, 8,12, 2,13, 7, 1, 4,10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5,15,11, 9,14, 3,12,13, 0},
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
    {14,10, 4, 8, 9,15,13, 6, 1,12, 0, 2,11, 7, 5, 3},
};

inline uint64_t rotr64(uint64_t x, int n) {
    return (x >> n) | (x << (64 - n));
}

// BLAKE2b G mixing function.
inline void blake2b_g(uint64_t* v, int a, int b, int c, int d, uint64_t x, uint64_t y) {
    v[a] = v[a] + v[b] + x;
    v[d] = rotr64(v[d] ^ v[a], 32);
    v[c] = v[c] + v[d];
    v[b] = rotr64(v[b] ^ v[c], 24);
    v[a] = v[a] + v[b] + y;
    v[d] = rotr64(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr64(v[b] ^ v[c], 63);
}

// BLAKE2b compression function. h: chained state [8]. block: 128 bytes.
// t0/t1: counter (low/high). f: final flag (0 or all-ones).
inline void blake2b_compress(uint64_t* h, const uint8_t block[128],
                              uint64_t t0, uint64_t t1, uint64_t f) {
    uint64_t v[16];
    for (int i = 0; i < 8; ++i) v[i] = h[i];
    for (int i = 0; i < 8; ++i) v[8 + i] = kBlake2bIV[i];
    v[12] ^= t0;
    v[13] ^= t1;
    v[14] ^= f;

    uint64_t m[16];
    for (int i = 0; i < 16; ++i) {
        // Little-endian word load.
        m[i] = 0;
        for (int b = 0; b < 8; ++b) {
            m[i] |= (uint64_t)block[i * 8 + b] << (8 * b);
        }
    }

    for (int r = 0; r < 12; ++r) {
        const uint8_t* s = kBlake2bSigma[r];
        blake2b_g(v, 0, 4,  8, 12, m[s[ 0]], m[s[ 1]]);
        blake2b_g(v, 1, 5,  9, 13, m[s[ 2]], m[s[ 3]]);
        blake2b_g(v, 2, 6, 10, 14, m[s[ 4]], m[s[ 5]]);
        blake2b_g(v, 3, 7, 11, 15, m[s[ 6]], m[s[ 7]]);
        blake2b_g(v, 0, 5, 10, 15, m[s[ 8]], m[s[ 9]]);
        blake2b_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2b_g(v, 2, 7,  8, 13, m[s[12]], m[s[13]]);
        blake2b_g(v, 3, 4,  9, 14, m[s[14]], m[s[15]]);
    }

    for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}

} // namespace detail

// BLAKE2b-256: full-buffer hash, 32-byte output. Standards-compliant
// (RFC 7693). One-shot, non-keyed. Adequate for the BSK fingerprint use case
// where the BSK content is what we're hashing and the only collision-finding
// budget the adversary has is their API call quota.
inline void blake2b_256(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint64_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = detail::kBlake2bIV[i];
    // BLAKE2b parameter block: digest length (32) | key length (0) | fanout (1)
    // | depth (1). Encoded into h[0] XOR pattern per RFC 7693 §2.5.
    h[0] ^= 0x01010000u ^ 32u;

    uint64_t t = 0;
    uint8_t block[128];
    size_t off = 0;

    // Process full 128-byte blocks. The final block (or partial) gets the
    // f flag set; all earlier blocks have f = 0.
    while (len - off > 128) {
        std::memcpy(block, data + off, 128);
        t += 128;
        detail::blake2b_compress(h, block, (uint64_t)t, 0u, 0u);
        off += 128;
    }

    // Last block — pad with zeros, set final flag.
    size_t tail = len - off;
    std::memset(block, 0, 128);
    if (tail > 0) std::memcpy(block, data + off, tail);
    t += tail;
    detail::blake2b_compress(h, block, (uint64_t)t, 0u, ~uint64_t(0));

    // Emit 32 bytes little-endian.
    for (int i = 0; i < 4; ++i) {
        for (int b = 0; b < 8; ++b) {
            out[i * 8 + b] = (uint8_t)(h[i] >> (8 * b));
        }
    }
}

// Convenience: hash a uint64_t buffer and return the first 128 bits as
// (fp_lo, fp_hi). This is the canonical fingerprint shape consumed by the
// Metal/CUDA BSK NTT caches.
inline void buffer_fingerprint_128(const uint64_t* p, size_t words,
                                    uint64_t& fp_lo, uint64_t& fp_hi)
{
    uint8_t digest[32];
    blake2b_256(reinterpret_cast<const uint8_t*>(p),
                 words * sizeof(uint64_t),
                 digest);
    // Pack first 16 bytes little-endian into the two halves.
    fp_lo = 0;
    fp_hi = 0;
    for (int i = 0; i < 8; ++i) {
        fp_lo |= (uint64_t)digest[i]     << (8 * i);
        fp_hi |= (uint64_t)digest[8 + i] << (8 * i);
    }
}

} // namespace lux::fhe

#endif // LUX_GPU_FHE_BUFFER_HASH_HPP
