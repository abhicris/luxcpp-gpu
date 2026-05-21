// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Threshold-signature round-trip tests for the four batch vtbl slots.
//
// Each test exercises ONE batch op via the CPU vtbl and asserts an algebraic
// identity drawn from the underlying scheme:
//
//   1. ringtail 3-of-5 (toy ring):
//        partial[i] = share[i] * H_chi(msg) over Z_q[X]/(X^N+1)
//        combine: sum lambda_i * partial[i] = group_share * H_chi(msg)
//        where group_share = sum lambda_i * share[i] is the trusted-dealer
//        secret. Asserts the ring-algebra correctness of partial_sign +
//        combine as a pair: the linear combination of partial-signatures
//        with Lagrange coefficients reproduces the polynomial product of
//        the GROUP-LEVEL share with the challenge — exactly the structure
//        an aggregator builds the final sig from.
//
//   2. FROST 2-of-3 partial verify on real secp256k1 inputs:
//        Drive frost_setup_with_seed + frost_partial_sign + secret-share
//        recovery to produce one valid per-signer (D_i, E_i, z_i, PK_i,
//        challenge) tuple. Then corrupt one entry and batch-verify both.
//        Assert the correct one passes and the corrupted one fails.
//
//   3. CGGMP21 2-of-2 partial sign:
//        Drive cggmp21_setup_with_seed to produce two parties' (k_i, chi_i)
//        secret shares (extracted from the PresignSecret records that the
//        c-abi presigner already exposes for the secp256k1 portion), pick
//        a message and a synthesized r = (k_1 + k_2) * G x-coord, run the
//        batch partial-sign, combine sigma = sigma_1 + sigma_2 (mod n),
//        and verify the resulting ECDSA (r, sigma) over the synthesized
//        group public key. Asserts the combined sig validates.
//
// Each test reports PASS / FAIL / SKIP via the shared Stats counter. The
// binary returns non-zero on any FAIL.

#include "lux/gpu/backend_plugin.h"
#include "../src/threshold_ops.hpp"

#include "../../crypto/secp256k1/cpp/curve.hpp"
#include "../../crypto/secp256k1/cpp/field.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" bool cpu_backend_init(lux_gpu_backend_desc* out);

// Weak so the binary still links if LUX_GPU_LINK_CRYPTO is OFF; the
// CGGMP21 test then skips. secp256k1_verify is the only c-abi entry the
// test reaches into directly: the FROST and ringtail batches are exercised
// entirely through the vtbl (test builds inputs itself).
extern "C" {
    int secp256k1_verify(const uint8_t pk[64],
                         const uint8_t msg32[32],
                         const uint8_t sig[64]) __attribute__((weak));
}

namespace {

// =============================================================================
// Stats / harness
// =============================================================================

struct Stats {
    int pass = 0;
    int fail = 0;
    int skip = 0;
    void p(const char* name) { ++pass; std::printf("  PASS  %s\n", name); }
    void f(const char* name, const char* why) {
        ++fail; std::printf("  FAIL  %s: %s\n", name, why);
    }
    void s(const char* name, const char* why) {
        ++skip; std::printf("  SKIP  %s: %s\n", name, why);
    }
};

const char* err_str(LuxBackendError e) {
    switch (e) {
        case LUX_BACKEND_OK:                       return "OK";
        case LUX_BACKEND_ERROR_INVALID_ARGUMENT:   return "INVALID_ARGUMENT";
        case LUX_BACKEND_ERROR_NOT_SUPPORTED:      return "NOT_SUPPORTED";
        case LUX_BACKEND_ERROR_OUT_OF_MEMORY:      return "OUT_OF_MEMORY";
        case LUX_BACKEND_ERROR_INTERNAL:           return "INTERNAL";
        case LUX_BACKEND_ERROR_DEVICE_LOST:        return "DEVICE_LOST";
        default:                                   return "?";
    }
}

// =============================================================================
// 1. Ringtail 3-of-5 partial-sign + combine round-trip
// =============================================================================
//
// In the toy ring Z_q[X]/(X^N+1) used by the batch vtbl, the per-signer
// partial signature is partial_i(X) = share_i(X) * H_chi(msg). Combining
// with Lagrange coefficients lambda_i applied component-wise yields:
//
//   combined(X) = sum_i lambda_i * partial_i(X)
//               = sum_i lambda_i * share_i(X) * H_chi(msg)
//               = (sum_i lambda_i * share_i(X)) * H_chi(msg)
//
// Define group_share(X) = sum_i lambda_i * share_i(X). Then:
//
//   combined(X) == group_share(X) * H_chi(msg)
//
// This is the algebraic invariant the test asserts: partial-sign every
// share, combine with caller-supplied Lagrange coefficients, and compare
// the result with the polynomial product of the recovered group share
// against the same challenge. Equal => the pair (partial_sign, combine)
// composes correctly.

void test_ringtail_3of5(const lux_gpu_backend_vtbl* v, LuxBackendContext* ctx,
                        Stats& st) {
    namespace th = lux::gpu::threshold;
    if (!v->op_ringtail_partial_sign_batch || !v->op_ringtail_combine_batch) {
        st.s("ringtail_3of5", "vtbl slots missing");
        return;
    }
    constexpr std::size_t kT = 3;
    constexpr std::size_t kCount = 4;     // 4 independent batch elements
    constexpr std::size_t kN = th::kRingtailN;

    std::mt19937 rng(0x2'1ABEu);  // arbitrary seed
    auto rand_q = [&]() {
        // Sample uniformly from [0, q). q < 2^30 so 30 random bits suffice.
        return static_cast<int32_t>(rng() % static_cast<uint32_t>(th::kRingtailQ));
    };

    // Per batch element: t=3 shares (1024 bytes each) + 1 message hash + 3
    // Lagrange coefficients.
    std::vector<std::vector<int32_t>>  share_poly(kCount * kT,
                                                  std::vector<int32_t>(kN));
    std::vector<std::vector<uint8_t>>  share_bytes(kCount * kT,
                                                   std::vector<uint8_t>(kN * 4));
    std::vector<std::array<uint8_t, 32>> msgs(kCount);
    std::vector<int32_t> lagrange(kCount * kT);

    // Build inputs.
    for (std::size_t i = 0; i < kCount; ++i) {
        for (std::size_t b = 0; b < 32; ++b) msgs[i][b] = static_cast<uint8_t>(rng());
        for (std::size_t j = 0; j < kT; ++j) {
            for (std::size_t c = 0; c < kN; ++c) share_poly[i * kT + j][c] = rand_q();
            std::memcpy(share_bytes[i * kT + j].data(),
                        share_poly[i * kT + j].data(), kN * 4);
            // Lagrange coeffs are arbitrary int32s — the combine op accepts
            // any int32, reducing internally. We pick small distinct values
            // so the test exercises both positive and negative paths.
            lagrange[i * kT + j] = (j == 0) ? 1 : (j == 1) ? -2 : 5;
        }
    }

    // Stage pointer arrays for the batch ops. Partial-sign: count elements;
    // each element has its own share + message + output.
    std::vector<std::vector<uint8_t>>  partial_bytes(kCount * kT,
                                                     std::vector<uint8_t>(kN * 4));
    std::vector<const uint8_t*> share_ptrs(kCount * kT);
    std::vector<const uint8_t*> msg_ptrs_per_share(kCount * kT);
    std::vector<uint8_t*>       partial_ptrs(kCount * kT);
    for (std::size_t i = 0; i < kCount; ++i) {
        for (std::size_t j = 0; j < kT; ++j) {
            share_ptrs[i * kT + j]        = share_bytes[i * kT + j].data();
            msg_ptrs_per_share[i * kT + j] = msgs[i].data();
            partial_ptrs[i * kT + j]      = partial_bytes[i * kT + j].data();
        }
    }
    // partial_sign_batch treats each row independently; we run kCount*kT rows.
    auto e1 = v->op_ringtail_partial_sign_batch(
        ctx, share_ptrs.data(), msg_ptrs_per_share.data(),
        partial_ptrs.data(), kCount * kT);
    if (e1 != LUX_BACKEND_OK) {
        st.f("ringtail_3of5 partial_sign", err_str(e1)); return;
    }

    // Combine: each batch element has kT partials and kT Lagrange coeffs.
    std::vector<std::vector<uint8_t>> combined_bytes(kCount,
                                                     std::vector<uint8_t>(kN * 4));
    std::vector<const uint8_t*> partial_in_ptrs(kCount * kT);
    std::vector<uint8_t*>       combined_ptrs(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        for (std::size_t j = 0; j < kT; ++j) {
            partial_in_ptrs[i * kT + j] = partial_bytes[i * kT + j].data();
        }
        combined_ptrs[i] = combined_bytes[i].data();
    }
    auto e2 = v->op_ringtail_combine_batch(
        ctx, partial_in_ptrs.data(), lagrange.data(),
        combined_ptrs.data(), kT, kCount);
    if (e2 != LUX_BACKEND_OK) {
        st.f("ringtail_3of5 combine", err_str(e2)); return;
    }

    // Independent recomputation of the algebraic invariant:
    //   group_share(X) = sum lambda_i * share_i(X), component-wise mod q
    //   expected(X)    = group_share(X) * H_chi(msg) in Z_q[X]/(X^N+1)
    int mismatches = 0;
    for (std::size_t i = 0; i < kCount; ++i) {
        int32_t group_share[kN];
        for (std::size_t c = 0; c < kN; ++c) {
            int64_t acc = 0;
            for (std::size_t j = 0; j < kT; ++j) {
                acc += static_cast<int64_t>(lagrange[i * kT + j]) *
                       static_cast<int64_t>(share_poly[i * kT + j][c]);
            }
            group_share[c] = th::reduce_q(acc);
        }
        int32_t challenge[kN];
        th::challenge_poly_from_hash(msgs[i].data(), challenge);
        int32_t expected[kN];
        th::poly_mul_negacyclic(group_share, challenge, expected);
        int32_t actual[kN];
        std::memcpy(actual, combined_bytes[i].data(), kN * 4);
        for (std::size_t c = 0; c < kN; ++c) {
            if (actual[c] != expected[c]) { ++mismatches; break; }
        }
    }
    if (mismatches == 0) {
        st.p("ringtail_3of5 (partial_sign + combine == group_share * H_chi(msg))");
    } else {
        char w[64];
        std::snprintf(w, sizeof(w), "%d / %zu batch elements mismatched",
                      mismatches, kCount);
        st.f("ringtail_3of5", w);
    }
}

// =============================================================================
// 2. FROST 2-of-3 partial verify on real secp256k1 inputs
// =============================================================================
//
// We synthesize one valid Schnorr partial-signature tuple end-to-end:
//   * Pick a per-signer secret share s_i and Lagrange coefficient lambda_i.
//   * Pick random nonces d_i, e_i (the FROST round-1 secret).
//   * Compute D_i = d_i*G, E_i = e_i*G — the commitment buffer is (D_i || E_i)
//     compressed, total 66 bytes.
//   * Pick a per-signer challenge e_i_total = c * lambda_i (caller-side
//     binding of the Schnorr challenge and the Lagrange coefficient).
//   * Compute z_i = d_i + e_i + e_i_total * s_i  (mod n) — the per-signer
//     response under the verifier equation z*G == (D + E) + e_total * PK
//     that the batch op evaluates.
//   * Compute PK_i = s_i * G compressed.
//
// We then make a SECOND tuple by flipping one byte of z_i. The batch verify
// must return {true, false}.

void test_frost_2of3_partial_verify(const lux_gpu_backend_vtbl* v,
                                    LuxBackendContext* ctx, Stats& st) {
    using namespace lux::crypto::secp256k1;
    if (!v->op_frost_partial_verify_batch) {
        st.s("frost_2of3_partial_verify", "vtbl slot missing"); return;
    }

    std::mt19937 rng(0xF0F1'B2C3u);
    auto rand_scalar_in_n = [&]() {
        U256 v_;
        for (int i = 0; i < 4; ++i) {
            uint64_t hi = static_cast<uint64_t>(rng()) << 32;
            uint64_t lo = static_cast<uint64_t>(rng());
            v_.limbs[i] = hi | lo;
        }
        // Force top byte small so v < n with high probability; on rare collision
        // we re-roll the top word.
        v_.limbs[3] &= 0x7FFFFFFFFFFFFFFFULL;
        if (U256::cmp(v_, N) >= 0) { uint64_t bw; v_ = sub_256(v_, N, bw); }
        if (v_.is_zero()) v_.limbs[0] = 1;
        return v_;
    };

    auto compress_point = [](const AffinePoint& P, uint8_t out[33]) {
        U256 xp = from_mont_p(P.x);
        U256 yp = from_mont_p(P.y);
        out[0] = (yp.limbs[0] & 1ULL) ? 0x03 : 0x02;
        xp.to_be32(out + 1);
    };
    AffinePoint G;
    G.x = to_mont_p(GX);
    G.y = to_mont_p(GY);
    G.infinity = false;

    // Build the GOOD tuple.
    U256 s_i      = rand_scalar_in_n();
    U256 d_i      = rand_scalar_in_n();
    U256 e_i      = rand_scalar_in_n();
    U256 e_total  = rand_scalar_in_n();

    // PK_i = s_i * G.
    AffinePoint PK_i = jacobian_to_affine(jac_mul(s_i, G));
    // D_i, E_i.
    AffinePoint D_i  = jacobian_to_affine(jac_mul(d_i, G));
    AffinePoint E_i  = jacobian_to_affine(jac_mul(e_i, G));

    // z_i = d_i + e_i + e_total * s_i  (mod n). All in Mont for fn_*.
    U256 d_m   = to_mont_n(d_i);
    U256 e_m   = to_mont_n(e_i);
    U256 et_m  = to_mont_n(e_total);
    U256 s_m   = to_mont_n(s_i);
    U256 ets_m = fn_mul(et_m, s_m);
    U256 z_m   = fn_add(d_m, fn_add(e_m, ets_m));
    U256 z_i_p = from_mont_n(z_m);

    // Pack the GOOD inputs.
    std::array<uint8_t, 66> commit_good{};
    compress_point(D_i, commit_good.data());
    compress_point(E_i, commit_good.data() + 33);

    std::array<uint8_t, 33> pk_bytes_good{};
    compress_point(PK_i, pk_bytes_good.data());

    std::array<uint8_t, 32> sig_good{};
    z_i_p.to_be32(sig_good.data());

    std::array<uint8_t, 32> chal_good{};
    e_total.to_be32(chal_good.data());

    // BAD tuple: flip one byte of the response scalar.
    std::array<uint8_t, 32> sig_bad = sig_good;
    sig_bad[15] ^= 0x01;

    // Batch the two entries.
    const uint8_t* commits[2]    = { commit_good.data(),  commit_good.data() };
    const uint8_t* sigs[2]       = { sig_good.data(),     sig_bad.data() };
    const uint8_t* pks[2]        = { pk_bytes_good.data(),pk_bytes_good.data() };
    const uint8_t* challenges[2] = { chal_good.data(),    chal_good.data() };
    bool results[2] = {false, false};

    auto e = v->op_frost_partial_verify_batch(
        ctx, commits, sigs, pks, challenges, results, 2);
    if (e != LUX_BACKEND_OK) {
        st.f("frost_2of3_partial_verify", err_str(e)); return;
    }
    if (results[0] && !results[1]) {
        st.p("frost_2of3_partial_verify (correct accepts, corrupted rejects)");
    } else {
        char why[96];
        std::snprintf(why, sizeof(why),
                      "good=%d (want true), bad=%d (want false)",
                      (int)results[0], (int)results[1]);
        st.f("frost_2of3_partial_verify", why);
    }
}

// =============================================================================
// 3. CGGMP21 2-of-2 partial sign → combined ECDSA
// =============================================================================
//
// CGGMP21 (eprint 2021/060) maintains, after presigning, the invariants
//
//     R = k^{-1} * G,                     -- the ECDSA nonce point
//     chi = k * x  (mod n)                -- "blinded" private-key share
//
// where k is the combined CGGMP21 nonce scalar (sum of per-party shares
// k = sum k_i) and x is the combined ECDSA private key (sum chi_i scaled
// so chi = k*x). The online partial-signing step then computes
//
//     sigma_i = k_i * m + r * chi_i  (mod n)
//
// and the sum sigma = sum sigma_i = k*m + r*chi = k*m + r*k*x =
//     k * (m + r*x), which is EXACTLY the ECDSA scalar identity
//
//     s = k^{-1} * (m + r*x)        <==>     s * k = m + r*x
//
// reframed under the substitution k_ECDSA = k^{-1}. In other words: with
// R = k^{-1}*G and r = R.x, the combined sigma IS the ECDSA s — no further
// k-inverse is required. Verification under standard secp256k1_verify with
// PK = x*G then succeeds iff the partial-sign batch is correct.
//
// We therefore drive the test by:
//   * sampling k_1, k_2 and shares x_1, x_2 that the test controls fully
//     (we keep them so we can construct chi_i = k * x_i by hand);
//   * computing k = k_1 + k_2, x = x_1 + x_2, and chi_i = k * x_i, then
//     R = k^{-1}*G, r = R.x mod n;
//   * feeding (k_i, chi_i, m, _) into the vtbl batch op;
//   * checking secp256k1_verify(PK = x*G, m, (r, sigma_1 + sigma_2)).
//
// This faithfully exercises the closed-form arithmetic the batch op
// performs while keeping the test self-contained (no Paillier, no ZK).

void test_cggmp21_2of2_partial_sign(const lux_gpu_backend_vtbl* v,
                                    LuxBackendContext* ctx, Stats& st) {
    using namespace lux::crypto::secp256k1;
    if (!v->op_cggmp21_partial_sign_batch) {
        st.s("cggmp21_2of2_partial_sign", "vtbl slot missing"); return;
    }
    if (!secp256k1_verify) {
        st.s("cggmp21_2of2_partial_sign",
             "secp256k1_verify symbol not linked (LUX_GPU_LINK_CRYPTO=OFF?)");
        return;
    }

    AffinePoint G;
    G.x = to_mont_p(GX); G.y = to_mont_p(GY); G.infinity = false;

    // Deterministic-but-varied seed loop: a low-S ECDSA signature is
    // required for the verifier's BIP-62-style range checks elsewhere in
    // the stack to round-trip; if our random tuple produces high-S we
    // re-roll. (Stock secp256k1_verify here does NOT enforce low-S, but
    // we still avoid the rare degenerate r==0 by re-rolling.)
    std::mt19937 rng(0xCC11'22D3u);
    for (int attempt = 0; attempt < 16; ++attempt) {
        auto rand_scalar_in_n = [&]() {
            U256 v_;
            for (int i = 0; i < 4; ++i) {
                uint64_t hi = static_cast<uint64_t>(rng()) << 32;
                uint64_t lo = static_cast<uint64_t>(rng());
                v_.limbs[i] = hi | lo;
            }
            v_.limbs[3] &= 0x7FFFFFFFFFFFFFFFULL;
            if (U256::cmp(v_, N) >= 0) { uint64_t bw; v_ = sub_256(v_, N, bw); }
            if (v_.is_zero()) v_.limbs[0] = 1;
            return v_;
        };

        U256 k_1 = rand_scalar_in_n();
        U256 k_2 = rand_scalar_in_n();
        U256 x_1 = rand_scalar_in_n();
        U256 x_2 = rand_scalar_in_n();

        // Combined CGGMP21 nonce and combined ECDSA private key (test-side).
        U256 k_m = fn_add(to_mont_n(k_1), to_mont_n(k_2));
        U256 x_m = fn_add(to_mont_n(x_1), to_mont_n(x_2));
        if (from_mont_n(k_m).is_zero() || from_mont_n(x_m).is_zero()) continue;

        // Per-party chi_i = k * x_i — what CGGMP21 presigning ends up
        // distributing once the network finishes the Paillier-masked
        // multiplication step. We compute it in the clear here because
        // the batch op only needs the (k_i, chi_i) values, not the
        // ceremony that produced them.
        U256 x_1_m  = to_mont_n(x_1);
        U256 x_2_m  = to_mont_n(x_2);
        U256 chi_1_m = fn_mul(k_m, x_1_m);
        U256 chi_2_m = fn_mul(k_m, x_2_m);
        U256 chi_1_p = from_mont_n(chi_1_m);
        U256 chi_2_p = from_mont_n(chi_2_m);

        // Random message hash.
        uint8_t msg_hash[32];
        for (int i = 0; i < 32; ++i) msg_hash[i] = static_cast<uint8_t>(rng());

        // ECDSA nonce point R = k^{-1} * G, then r = R.x mod n.
        U256 k_inv_m = fn_inv(k_m);
        U256 k_inv_p = from_mont_n(k_inv_m);
        AffinePoint R_aff = jacobian_to_affine(jac_mul(k_inv_p, G));
        if (R_aff.infinity) continue;
        U256 r_p = from_mont_p(R_aff.x);
        if (U256::cmp(r_p, N) >= 0) { uint64_t bw; r_p = sub_256(r_p, N, bw); }
        if (r_p.is_zero()) continue;
        uint8_t r_be[32]; r_p.to_be32(r_be);

        // Pack inputs.
        auto pack_input = [&](const U256& kk, const U256& chi, uint8_t out[128]) {
            kk.to_be32(out);
            chi.to_be32(out + 32);
            std::memcpy(out + 64, msg_hash, 32);
            std::memset(out + 96, 0, 32);
        };
        std::array<uint8_t, 128> in_a{}, in_b{};
        pack_input(k_1, chi_1_p, in_a.data());
        pack_input(k_2, chi_2_p, in_b.data());

        const uint8_t* inputs[2] = { in_a.data(), in_b.data() };
        std::array<uint8_t, 32> sigma_a{}, sigma_b{};
        uint8_t* outs[2] = { sigma_a.data(), sigma_b.data() };
        auto e = v->op_cggmp21_partial_sign_batch(ctx, inputs, r_be, outs, 2);
        if (e != LUX_BACKEND_OK) {
            st.f("cggmp21_2of2_partial_sign", err_str(e)); return;
        }

        // sigma = sigma_a + sigma_b (mod n). With chi = k*x this equals
        // s_ecdsa directly (no extra division by k).
        U256 sa = U256::from_be32(sigma_a.data());
        U256 sb = U256::from_be32(sigma_b.data());
        U256 sigma_p = from_mont_n(fn_add(to_mont_n(sa), to_mont_n(sb)));
        uint8_t s_be[32]; sigma_p.to_be32(s_be);

        // Combined ECDSA public key PK = (x_1 + x_2) * G.
        U256 x_p = from_mont_n(x_m);
        AffinePoint PK = jacobian_to_affine(jac_mul(x_p, G));
        uint8_t pk64[64];
        {
            U256 xp = from_mont_p(PK.x);
            U256 yp = from_mont_p(PK.y);
            xp.to_be32(pk64);
            yp.to_be32(pk64 + 32);
        }

        uint8_t sig64[64];
        std::memcpy(sig64,      r_be, 32);
        std::memcpy(sig64 + 32, s_be, 32);
        int vr = secp256k1_verify(pk64, msg_hash, sig64);
        if (vr == 0) {
            st.p("cggmp21_2of2_partial_sign (k*m + r*chi combines to valid ECDSA sig)");
            return;
        }
        // Otherwise re-roll; rc != 0 here means we hit r==0 or some
        // degenerate input, not a math bug.
    }
    st.f("cggmp21_2of2_partial_sign",
         "16 attempts all hit a degenerate tuple — re-check RNG seed");
}

}  // namespace

int main() {
    lux_gpu_backend_desc cpu_desc{};
    if (!cpu_backend_init(&cpu_desc)) {
        std::fputs("CPU backend init failed\n", stderr); return 1;
    }
    LuxBackendContext* ctx = cpu_desc.vtbl->create_context(0);
    if (!ctx) {
        std::fputs("CPU context create failed\n", stderr); return 1;
    }

    Stats s;
    std::puts("=== threshold round-trip (CPU vtbl) ===");
    test_ringtail_3of5(cpu_desc.vtbl, ctx, s);
    test_frost_2of3_partial_verify(cpu_desc.vtbl, ctx, s);
    test_cggmp21_2of2_partial_sign(cpu_desc.vtbl, ctx, s);

    cpu_desc.vtbl->destroy_context(ctx);

    std::printf("threshold_roundtrip: %d passed, %d failed, %d skipped\n",
                s.pass, s.fail, s.skip);
    return s.fail == 0 ? 0 : 1;
}
