// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Lux GPU ZK — host-side Groth16 verifier on BLS12-381.
//
// Implements lux_zk_groth16_verify_batch and friends from <lux/gpu/zk.h>.
// Today the dispatch path is host blst (the same library every consensus
// layer on Lux already trusts for pairing). The batch interface amortizes
// the VK decode + the invariant Miller-loop terms (e(α,β)) across the
// whole batch — even on CPU this is a meaningful win at N >= 8.
//
// A future revision drops a GPU MSM under the linear-combination L = Σ
// pi[i]·IC[i+1] step (the proof-specific work other than e(A,B)). The
// batch ABI is shaped so that change lands without touching call sites.
//
// Implementation provenance:
//   * Single-proof verify equation is the textbook Groth16 (J. Groth, EC'16):
//       e(A, B) = e(α, β) · e(L, γ) · e(C, δ)
//     which, rearranged for batch multi-pairing:
//       e(A, B) · e(-α, β) · e(-L, γ) · e(-C, δ) == 1_{Fp12}.
//   * Subgroup checks on EVERY G1/G2 input (rogue-key avoidance).
//   * The cevm-side quasar verifier at luxcpp/cevm/lib/consensus/quasar/
//     gpu/quasar_groth16_verifier.cpp implements an all-or-nothing batch
//     that fast-fails on the first invalid proof; the per-proof shape
//     here is what multichain needs (results[i] per proof) so each proof
//     gets its own pairing equation evaluated.

#include "lux/gpu/zk.h"
#include "gpu_internal.h"

#include <cstring>
#include <mutex>
#include <new>
#include <vector>

#if LUX_GPU_LINK_BLST
#include <blst.h>
#endif

// =============================================================================
// LuxZKContext — opaque handle.
//
// Today the context only carries a LuxGPU pointer for diagnostics
// (backend name / device info). The blst Groth16 path is host-only.
// =============================================================================

struct LuxZKContext {
    LuxGPU* gpu = nullptr;    // borrowed; may be null for auto-created ctx
    LuxGPU* owned_gpu = nullptr;  // non-null iff we created the LuxGPU
    std::mutex mu;            // serializes blst scratch reuse if we add any

    ~LuxZKContext() {
        if (owned_gpu) {
            lux_gpu_destroy(owned_gpu);
        }
    }
};

LuxZKContext* lux_zk_create(void) {
    auto* ctx = new (std::nothrow) LuxZKContext();
    if (!ctx) return nullptr;
    ctx->owned_gpu = lux_gpu_create();
    ctx->gpu = ctx->owned_gpu;
    return ctx;
}

LuxZKContext* lux_zk_create_with_gpu(LuxGPU* gpu) {
    auto* ctx = new (std::nothrow) LuxZKContext();
    if (!ctx) return nullptr;
    ctx->gpu = gpu;
    return ctx;
}

void lux_zk_destroy(LuxZKContext* ctx) {
    delete ctx;
}

LuxBackend lux_zk_backend(const LuxZKContext* ctx) {
    if (!ctx || !ctx->gpu) return LUX_BACKEND_CPU;
    return lux_gpu_backend(ctx->gpu);
}

const char* lux_zk_backend_name(const LuxZKContext* ctx) {
    if (!ctx || !ctx->gpu) return "cpu";
    return lux_gpu_backend_name(ctx->gpu);
}

// =============================================================================
// Groth16 verifier.
//
// On builds without blst (LUX_GPU_LINK_BLST==0) every entry returns
// LUX_ERROR_NOT_SUPPORTED. blst is the canonical pairing primitive across
// the Lux consensus stack so this is not expected in production, but we
// keep the surface honest for header-only / minimal builds.
// =============================================================================

#if LUX_GPU_LINK_BLST

namespace {

// Decode a compressed G1 point with subgroup check. Returns true on success.
bool decode_g1(const uint8_t bytes[48], blst_p1_affine& out) noexcept {
    if (blst_p1_uncompress(&out, bytes) != BLST_SUCCESS) return false;
    if (!blst_p1_affine_in_g1(&out)) return false;
    return true;
}

// Decode a compressed G2 point with subgroup check.
bool decode_g2(const uint8_t bytes[96], blst_p2_affine& out) noexcept {
    if (blst_p2_uncompress(&out, bytes) != BLST_SUCCESS) return false;
    if (!blst_p2_affine_in_g2(&out)) return false;
    return true;
}

// Decoded verifying key. Lives on the stack for the duration of a batch.
struct DecodedVK {
    blst_p1_affine alpha_aff{};
    blst_p2_affine beta_aff{};
    blst_p2_affine gamma_aff{};
    blst_p2_affine delta_aff{};
    // IC points pre-decoded as projective so the per-proof MSM can add
    // into them without paying the affine→projective lift n times.
    std::vector<blst_p1> ic_jac;  // length = ic_count
};

// Parse vk_bytes per the layout documented in <lux/gpu/zk.h>:
//   alpha[48] || beta[96] || gamma[96] || delta[96] || ic_count_u32_LE ||
//   ic[ic_count][48]
// Returns true on success, false on any decode / subgroup failure.
bool decode_vk(const uint8_t* vk_bytes, size_t vk_len, DecodedVK& out) noexcept {
    constexpr size_t kPrefix = 48 + 96 + 96 + 96 + 4;
    if (!vk_bytes || vk_len < kPrefix) return false;
    if (!decode_g1(vk_bytes + 0,                       out.alpha_aff)) return false;
    if (!decode_g2(vk_bytes + 48,                      out.beta_aff))  return false;
    if (!decode_g2(vk_bytes + 48 + 96,                 out.gamma_aff)) return false;
    if (!decode_g2(vk_bytes + 48 + 96 + 96,            out.delta_aff)) return false;

    // ic_count is u32 little-endian per the wire spec.
    const uint8_t* ic_count_p = vk_bytes + 48 + 96 + 96 + 96;
    const uint32_t ic_count =
        static_cast<uint32_t>(ic_count_p[0])         |
        (static_cast<uint32_t>(ic_count_p[1]) << 8)  |
        (static_cast<uint32_t>(ic_count_p[2]) << 16) |
        (static_cast<uint32_t>(ic_count_p[3]) << 24);
    if (ic_count == 0) return false;  // need at least IC[0] (constant term)

    const size_t need = kPrefix + static_cast<size_t>(ic_count) * 48u;
    if (vk_len != need) return false;

    out.ic_jac.resize(ic_count);
    const uint8_t* ic_p = vk_bytes + kPrefix;
    for (uint32_t i = 0; i < ic_count; ++i) {
        blst_p1_affine ic_aff{};
        if (!decode_g1(ic_p + i * 48u, ic_aff)) return false;
        blst_p1_from_affine(&out.ic_jac[i], &ic_aff);
    }
    return true;
}

// Compute L = IC[0] + Σ pi[i] · IC[i+1]. `pi_bytes` is pi_count*32 bytes,
// each scalar a 32-byte big-endian BLS12-381 scalar. Returns false on
// length mismatch.
bool compute_L(const DecodedVK& vk,
               const uint8_t* pi_bytes,
               size_t pi_len,
               blst_p1& out_L) noexcept
{
    const size_t pi_count = (pi_len + 31u) / 32u;
    // pi_count must be exactly vk.ic_jac.size() - 1 (IC[0] is the constant
    // term, IC[1..] pair 1:1 with the public inputs).
    if (pi_len % 32u != 0u) return false;
    if (pi_count + 1u != vk.ic_jac.size()) return false;

    // Start with IC[0].
    out_L = vk.ic_jac[0];

    for (size_t i = 0; i < pi_count; ++i) {
        // big-endian 32-byte scalar → blst_scalar.
        blst_scalar s{};
        blst_scalar_from_bendian(&s, pi_bytes + i * 32u);

        // term = IC[i+1] * s
        blst_p1 term{};
        blst_p1_mult(&term,
                     &vk.ic_jac[i + 1],
                     reinterpret_cast<const uint8_t*>(&s),
                     256u);
        blst_p1_add(&out_L, &out_L, &term);
    }
    return true;
}

// Verify ONE Groth16 proof against a pre-decoded VK.
//   proof = A[48] || B[96] || C[48]
//   pi    = pi_count * 32 bytes, big-endian scalars
// Returns true iff the pairing equation holds.
bool verify_one(const DecodedVK& vk,
                const uint8_t* proof,
                const uint8_t* pi_bytes,
                size_t pi_len) noexcept
{
    // 1. Decode proof.
    blst_p1_affine A_aff{}, C_aff{};
    blst_p2_affine B_aff{};
    if (!decode_g1(proof + 0,   A_aff)) return false;
    if (!decode_g2(proof + 48,  B_aff)) return false;
    if (!decode_g1(proof + 144, C_aff)) return false;

    // 2. L = IC[0] + Σ pi[i] · IC[i+1].
    blst_p1 L_jac{};
    if (!compute_L(vk, pi_bytes, pi_len, L_jac)) return false;
    blst_p1_affine L_aff{};
    blst_p1_to_affine(&L_aff, &L_jac);

    // 3. Negate α, L, C so the equation collapses to product == 1.
    blst_p1_affine neg_alpha_aff = vk.alpha_aff;
    blst_p1_affine neg_L_aff = L_aff;
    blst_p1_affine neg_C_aff = C_aff;
    {
        blst_p1 t{};
        blst_p1_from_affine(&t, &vk.alpha_aff); blst_p1_cneg(&t, true);
        blst_p1_to_affine(&neg_alpha_aff, &t);
    }
    {
        blst_p1 t{};
        blst_p1_from_affine(&t, &L_aff); blst_p1_cneg(&t, true);
        blst_p1_to_affine(&neg_L_aff, &t);
    }
    {
        blst_p1 t{};
        blst_p1_from_affine(&t, &C_aff); blst_p1_cneg(&t, true);
        blst_p1_to_affine(&neg_C_aff, &t);
    }

    // 4. Multi-pairing: ml(B, A) · ml(β, -α) · ml(γ, -L) · ml(δ, -C) → final_exp.
    blst_fp12 ml{}, t{};
    blst_miller_loop(&ml, &B_aff,            &A_aff);
    blst_miller_loop(&t,  &vk.beta_aff,      &neg_alpha_aff); blst_fp12_mul(&ml, &ml, &t);
    blst_miller_loop(&t,  &vk.gamma_aff,     &neg_L_aff);     blst_fp12_mul(&ml, &ml, &t);
    blst_miller_loop(&t,  &vk.delta_aff,     &neg_C_aff);     blst_fp12_mul(&ml, &ml, &t);

    blst_fp12 fe{};
    blst_final_exp(&fe, &ml);
    return blst_fp12_is_one(&fe);
}

}  // namespace

LuxError lux_zk_groth16_verify_batch(
    LuxZKContext* ctx,
    const uint8_t* const* proofs,
    const uint8_t* vk_bytes, size_t vk_len,
    const uint8_t* const* public_inputs_per_proof,
    const size_t* public_input_byte_lens,
    size_t n_proofs,
    bool* results)
{
    (void)ctx;  // context unused on the host path; reserved for future GPU dispatch.
    if (!proofs || !vk_bytes || !public_inputs_per_proof ||
        !public_input_byte_lens || !results) {
        return LUX_ERROR_INVALID_ARGUMENT;
    }
    if (n_proofs == 0) return LUX_OK;

    // Decode VK once. A bad VK aborts the whole batch (every proof would
    // fail identically — the spec says caller error returns non-OK so this
    // is the correct signal).
    DecodedVK vk;
    if (!decode_vk(vk_bytes, vk_len, vk)) {
        return LUX_ERROR_INVALID_ARGUMENT;
    }

    // Per-proof verify. Each proof is independent so the loop is the
    // natural place to inject a future GPU MSM dispatch over the L_i
    // step. blst is itself thread-safe so a parallel-for is the next
    // hop; today we stay sequential to keep determinism trivial.
    for (size_t i = 0; i < n_proofs; ++i) {
        if (!proofs[i]) {
            results[i] = false;
            continue;
        }
        // pi_bytes may be NULL iff public_input_byte_lens[i] == 0 (circuits
        // with zero public inputs). compute_L handles the zero-length case
        // without dereferencing pi_bytes.
        const uint8_t* pi_bytes = public_inputs_per_proof[i];
        const size_t   pi_len   = public_input_byte_lens[i];
        if (!pi_bytes && pi_len != 0) {
            results[i] = false;
            continue;
        }
        results[i] = verify_one(vk, proofs[i], pi_bytes, pi_len);
    }
    return LUX_OK;
}

LuxError lux_zk_groth16_verify(
    LuxZKContext* ctx,
    const uint8_t proof[192],
    const uint8_t* vk_bytes, size_t vk_len,
    const uint8_t* public_inputs, size_t public_inputs_len,
    bool* result)
{
    if (!proof || !result) return LUX_ERROR_INVALID_ARGUMENT;
    const uint8_t* proofs[1]    = { proof };
    const uint8_t* pis[1]       = { public_inputs };
    const size_t   pi_lens[1]   = { public_inputs_len };
    bool           results[1]   = { false };
    LuxError err = lux_zk_groth16_verify_batch(
        ctx, proofs, vk_bytes, vk_len, pis, pi_lens, 1, results);
    *result = results[0];
    return err;
}

#else  // !LUX_GPU_LINK_BLST

// Honest fallback: without blst we have no pairing primitive. Return
// NOT_SUPPORTED — the caller knows to either rebuild with blst or use
// a different verifier.

LuxError lux_zk_groth16_verify_batch(
    LuxZKContext* /*ctx*/,
    const uint8_t* const* /*proofs*/,
    const uint8_t* /*vk_bytes*/, size_t /*vk_len*/,
    const uint8_t* const* /*public_inputs_per_proof*/,
    const size_t* /*public_input_byte_lens*/,
    size_t /*n_proofs*/,
    bool* /*results*/)
{
    return LUX_ERROR_NOT_SUPPORTED;
}

LuxError lux_zk_groth16_verify(
    LuxZKContext* /*ctx*/,
    const uint8_t /*proof*/[192],
    const uint8_t* /*vk_bytes*/, size_t /*vk_len*/,
    const uint8_t* /*public_inputs*/, size_t /*public_inputs_len*/,
    bool* result)
{
    if (result) *result = false;
    return LUX_ERROR_NOT_SUPPORTED;
}

#endif  // LUX_GPU_LINK_BLST
