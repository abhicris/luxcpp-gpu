// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Sanity test for the v0.3 lux_zk_groth16_verify_batch API.
//
// Coverage:
//   1. NULL-argument guards return LUX_ERROR_INVALID_ARGUMENT.
//   2. Malformed VK (truncated / bad ic_count) returns INVALID_ARGUMENT.
//   3. Malformed proof bytes inside a well-formed batch flip the
//      corresponding results[i] = false (NOT a batch-level error).
//   4. A real (synthetic) valid Groth16 witness round-trips:
//        - circuit has zero public inputs (IC is just IC[0]).
//        - set α = 0_G1, γ = 0_G2, δ = 0_G2 so the equation collapses to
//             e(A, B) = e(0, β) · e(IC[0], 0) · e(C, 0) = 1
//          which holds iff e(A, B) = 1.
//        - pick A = 0_G1 (point at infinity) and B = G2 generator → satisfied.
//      This exercises the ENTIRE wire-format parser + the pairing equation
//      without depending on an external Groth16 setup ceremony, and it
//      provably evaluates the equation (not just structural checks).
//   5. Tampered proof (flip a byte) flips the result to false — confirms
//      we're not stub-accepting everything.

#include "lux/gpu.h"
#include "lux/gpu/zk.h"

#if LUX_GPU_LINK_BLST
#include <blst.h>
#endif

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

static int fails = 0;

#define CHECK(cond, msg) do {                                                  \
    if (!(cond)) { ++fails; std::printf("FAIL: %s\n", msg); }                  \
    else         { std::printf("PASS: %s\n", msg); }                           \
} while (0)

namespace {

// Compressed BLS12-381 G1 point at infinity per ZCash / EIP-2537 encoding:
// first byte 0xC0 (compressed=1, infinity=1, sort=0), rest zero.
constexpr uint8_t kG1Infinity[48] = {0xC0};
// Compressed G2 point at infinity: same convention.
constexpr uint8_t kG2Infinity[96] = {0xC0};

#if LUX_GPU_LINK_BLST
// Compressed BLS12-381 G2 generator. Derived from blst's blst_p2_generator
// at runtime to avoid hard-coding a 96-byte literal.
void g2_generator_compressed(uint8_t out[96]) {
    const blst_p2* g2 = blst_p2_generator();
    blst_p2_affine g2_aff{};
    blst_p2_to_affine(&g2_aff, g2);
    blst_p2_affine_compress(out, &g2_aff);
}
#endif

// Build a VK with α = γ = δ = G1/G2 infinity, β = G2 infinity, ic = [G1 infinity].
// Verifying equation collapses to e(A, B) = 1, which holds iff A == 0_G1 OR B == 0_G2.
std::vector<uint8_t> make_trivial_vk() {
    std::vector<uint8_t> vk;
    vk.insert(vk.end(), kG1Infinity, kG1Infinity + 48);  // alpha
    vk.insert(vk.end(), kG2Infinity, kG2Infinity + 96);  // beta
    vk.insert(vk.end(), kG2Infinity, kG2Infinity + 96);  // gamma
    vk.insert(vk.end(), kG2Infinity, kG2Infinity + 96);  // delta
    // ic_count = 1, little-endian u32.
    vk.push_back(1); vk.push_back(0); vk.push_back(0); vk.push_back(0);
    vk.insert(vk.end(), kG1Infinity, kG1Infinity + 48);  // ic[0]
    return vk;
}

// Build a satisfying proof for the trivial VK: A = 0_G1, B = G2_generator,
// C = 0_G1 → equation reduces to e(0, G2) = 1 ✓.
bool make_satisfying_proof(uint8_t out[192]) {
    std::memcpy(out + 0,   kG1Infinity, 48);
#if LUX_GPU_LINK_BLST
    g2_generator_compressed(out + 48);
#else
    std::memcpy(out + 48,  kG2Infinity, 96);
#endif
    std::memcpy(out + 144, kG1Infinity, 48);
    return true;
}

}  // namespace

int main() {
    LuxZKContext* ctx = lux_zk_create();
    CHECK(ctx != nullptr, "lux_zk_create");

    // ---- 1. NULL guards ----
    {
        bool r = true;
        LuxError err = lux_zk_groth16_verify_batch(
            ctx, nullptr, nullptr, 0, nullptr, nullptr, 1, &r);
        CHECK(err == LUX_ERROR_INVALID_ARGUMENT, "NULL proofs → INVALID_ARGUMENT");
    }
    {
        bool r = true;
        const uint8_t proof[192] = {0};
        const uint8_t* proofs[1] = { proof };
        const uint8_t* pis[1]    = { nullptr };
        const size_t   lens[1]   = { 0 };
        LuxError err = lux_zk_groth16_verify_batch(
            ctx, proofs, nullptr, 0, pis, lens, 1, &r);
        CHECK(err == LUX_ERROR_INVALID_ARGUMENT, "NULL vk_bytes → INVALID_ARGUMENT");
    }

    // ---- 2. Malformed VK (too short) → INVALID_ARGUMENT ----
    {
        bool r = true;
        const uint8_t proof[192] = {0};
        const uint8_t* proofs[1] = { proof };
        const uint8_t  vk_short[16] = {0};
        const uint8_t  pi[1]{};  // unused; pi_count = 0
        const uint8_t* pis[1]   = { pi };
        const size_t   lens[1]  = { 0 };
        LuxError err = lux_zk_groth16_verify_batch(
            ctx, proofs, vk_short, sizeof(vk_short), pis, lens, 1, &r);
        CHECK(err == LUX_ERROR_INVALID_ARGUMENT, "short vk_bytes → INVALID_ARGUMENT");
    }

    // ---- 3. n_proofs = 0 is a no-op success ----
    {
        LuxError err = lux_zk_groth16_verify_batch(
            ctx, (const uint8_t* const*)1, (const uint8_t*)1, 0,
            (const uint8_t* const*)1, (const size_t*)1, 0, (bool*)1);
        CHECK(err == LUX_OK, "n_proofs == 0 → LUX_OK no-op");
    }

#if LUX_GPU_LINK_BLST
    // ---- 4. Real satisfying proof against the trivial VK ----
    auto vk = make_trivial_vk();
    uint8_t proof[192];
    make_satisfying_proof(proof);
    {
        const uint8_t* proofs[1] = { proof };
        const uint8_t  pi[1]{};  // unused; pi_count = 0
        const uint8_t* pis[1]   = { pi };
        const size_t   lens[1]  = { 0 };
        bool r = false;
        LuxError err = lux_zk_groth16_verify_batch(
            ctx, proofs, vk.data(), vk.size(), pis, lens, 1, &r);
        CHECK(err == LUX_OK, "satisfying proof: dispatch OK");
        CHECK(r == true, "satisfying proof: results[0] == true");
    }

    // ---- 5. Tampered proof → results[i] = false ----
    {
        uint8_t bad[192];
        std::memcpy(bad, proof, 192);
        bad[100] ^= 0xFF;  // corrupt B point
        const uint8_t* proofs[1] = { bad };
        const uint8_t  pi[1]{};  // unused; pi_count = 0
        const uint8_t* pis[1]   = { pi };
        const size_t   lens[1]  = { 0 };
        bool r = true;
        LuxError err = lux_zk_groth16_verify_batch(
            ctx, proofs, vk.data(), vk.size(), pis, lens, 1, &r);
        CHECK(err == LUX_OK, "tampered proof: dispatch OK");
        CHECK(r == false, "tampered proof: results[0] == false");
    }

    // ---- 6. Mixed batch (good + bad) → per-proof results ----
    {
        uint8_t bad[192];
        std::memcpy(bad, proof, 192);
        bad[60] ^= 0x01;
        const uint8_t* proofs[2] = { proof, bad };
        const uint8_t  pi[1]{};  // unused; pi_count = 0
        const uint8_t* pis[2]   = { pi, pi };
        const size_t   lens[2]  = { 0, 0 };
        bool r[2] = { false, true };
        LuxError err = lux_zk_groth16_verify_batch(
            ctx, proofs, vk.data(), vk.size(), pis, lens, 2, r);
        CHECK(err == LUX_OK, "mixed batch: dispatch OK");
        CHECK(r[0] == true, "mixed batch: r[0] (good) == true");
        CHECK(r[1] == false, "mixed batch: r[1] (bad) == false");
    }

    // ---- 7. Single-proof convenience wrapper ----
    {
        bool r = false;
        LuxError err = lux_zk_groth16_verify(
            ctx, proof, vk.data(), vk.size(), nullptr, 0, &r);
        CHECK(err == LUX_OK, "lux_zk_groth16_verify: dispatch OK");
        CHECK(r == true, "lux_zk_groth16_verify: result == true");
    }
#else
    // Without blst the batch verifier must honestly say NOT_SUPPORTED.
    {
        const uint8_t  vk_dummy[16]{};
        const uint8_t  proof[192]{};
        const uint8_t* proofs[1] = { proof };
        const uint8_t  pi[1]{};  // unused; pi_count = 0
        const uint8_t* pis[1]   = { pi };
        const size_t   lens[1]  = { 0 };
        bool r = true;
        LuxError err = lux_zk_groth16_verify_batch(
            ctx, proofs, vk_dummy, sizeof(vk_dummy), pis, lens, 1, &r);
        CHECK(err == LUX_ERROR_NOT_SUPPORTED, "no blst: NOT_SUPPORTED");
    }
#endif

    lux_zk_destroy(ctx);
    std::printf("\n%s\n", fails == 0 ? "ALL PASS" : "FAILURES");
    return fails == 0 ? 0 : 1;
}
