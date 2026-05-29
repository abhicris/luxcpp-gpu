// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// HQC host orchestration — batch keypair / encaps / decaps.
//
// HQC's per-op cost is fundamentally serial (one Karatsuba GF2-polymul
// per op, one Reed-Solomon decode per op, both with irregular control
// flow that doesn't SIMD-parallelise well at the inner-loop level).
// The GPU speedup comes from processing **many independent ops at
// once** — N keypairs, N encaps, N decaps — across compute units in
// parallel.
//
// Each batch slot has its own thread-local seed buffer (see
// hqc_seed_rng.c). The host loops over slots, installs the seed,
// invokes the PQClean reference, clears the seed. With OpenMP
// enabled we run the loop in parallel — each thread keeps its own
// TLS seed slot, so there is zero shared mutable state between
// threads inside the inner C call.
//
// Determinism: seeds[i*N : (i+1)*N] determines slot i's keypair /
// ciphertext bit-for-bit. Replay the same seed slice -> identical
// output. Validators on chain rely on this.

#include "lux/gpu/hqc.h"
#include "hqc_pqclean_bridge.h"

#include <cstring>

#if defined(_OPENMP)
#include <omp.h>
#endif

// =============================================================================
// Parameter Query
// =============================================================================

extern "C" LuxHQCError lux_hqc_params(LuxHQCMode mode, LuxHQCParams* out) {
    if (out == nullptr) {
        return LUX_HQC_ERROR_INVALID_ARG;
    }
    switch (mode) {
        case LUX_HQC_128:
            out->public_key_bytes    = 2249;
            out->secret_key_bytes    = 2305;
            out->ciphertext_bytes    = 4433;
            out->shared_secret_bytes = 64;
            out->param_n             = 17669;
            out->param_n1            = 46;
            out->param_n2            = 384;
            out->param_k             = 16;
            out->param_delta         = 15;
            out->param_fft           = 4;
            out->vec_n_size_64       = (17669 + 63) / 64;   // 277
            out->vec_n1n2_size_64    = (17664 + 63) / 64;   // 276
            return LUX_HQC_OK;
        case LUX_HQC_192:
            out->public_key_bytes    = 4522;
            out->secret_key_bytes    = 4586;
            out->ciphertext_bytes    = 8978;
            out->shared_secret_bytes = 64;
            out->param_n             = 35851;
            out->param_n1            = 56;
            out->param_n2            = 640;
            out->param_k             = 24;
            out->param_delta         = 16;
            out->param_fft           = 5;
            out->vec_n_size_64       = (35851 + 63) / 64;   // 561
            out->vec_n1n2_size_64    = (35840 + 63) / 64;   // 560
            return LUX_HQC_OK;
        case LUX_HQC_256:
            out->public_key_bytes    = 7245;
            out->secret_key_bytes    = 7317;
            out->ciphertext_bytes    = 14421;
            out->shared_secret_bytes = 64;
            out->param_n             = 57637;
            out->param_n1            = 90;
            out->param_n2            = 640;
            out->param_k             = 32;
            out->param_delta         = 29;
            out->param_fft           = 5;
            out->vec_n_size_64       = (57637 + 63) / 64;   // 901
            out->vec_n1n2_size_64    = (57600 + 63) / 64;   // 900
            return LUX_HQC_OK;
        default:
            return LUX_HQC_ERROR_INVALID_MODE;
    }
}

// =============================================================================
// Single-item helpers (dispatch on mode without re-querying params)
// =============================================================================

namespace {

// Per-mode dispatch tables. Avoids a switch in the hot inner loop.
struct ModeImpl {
    int (*keypair)(uint8_t*, uint8_t*);
    int (*encaps)(uint8_t*, uint8_t*, const uint8_t*);
    int (*decaps)(uint8_t*, const uint8_t*, const uint8_t*);
    size_t pk_bytes;
    size_t sk_bytes;
    size_t ct_bytes;
    size_t ss_bytes;
};

constexpr ModeImpl IMPL_128 = {
    PQCLEAN_HQC128_CLEAN_crypto_kem_keypair,
    PQCLEAN_HQC128_CLEAN_crypto_kem_enc,
    PQCLEAN_HQC128_CLEAN_crypto_kem_dec,
    2249, 2305, 4433, 64,
};

constexpr ModeImpl IMPL_192 = {
    PQCLEAN_HQC192_CLEAN_crypto_kem_keypair,
    PQCLEAN_HQC192_CLEAN_crypto_kem_enc,
    PQCLEAN_HQC192_CLEAN_crypto_kem_dec,
    4522, 4586, 8978, 64,
};

constexpr ModeImpl IMPL_256 = {
    PQCLEAN_HQC256_CLEAN_crypto_kem_keypair,
    PQCLEAN_HQC256_CLEAN_crypto_kem_enc,
    PQCLEAN_HQC256_CLEAN_crypto_kem_dec,
    7245, 7317, 14421, 64,
};

const ModeImpl* mode_impl(LuxHQCMode mode) {
    switch (mode) {
        case LUX_HQC_128: return &IMPL_128;
        case LUX_HQC_192: return &IMPL_192;
        case LUX_HQC_256: return &IMPL_256;
        default: return nullptr;
    }
}

// Seed sizes consumed per op. PQClean reads from `randombytes()` in
// this exact sequence (see crypto_kem/hqc-N/clean/hqc.c and kem.c):
//
//   keypair (hqc_pke_keygen):
//      randombytes(sk_seed,       40)    SEED_BYTES
//      randombytes(sigma,         K)     VEC_K_SIZE_BYTES (= PARAM_K)
//      randombytes(pk_seed,       40)    SEED_BYTES
//      total = 80 + PARAM_K
//
//   encaps (crypto_kem_enc):
//      randombytes(m,             K)     VEC_K_SIZE_BYTES (= PARAM_K)
//      randombytes(salt,          16)    SALT_SIZE_BYTES
//      total = 16 + PARAM_K
//
// PARAM_K is 16 (HQC-128), 24 (HQC-192), 32 (HQC-256). The maximum
// across all three modes determines the buffer we expose to callers:
//
//      SEED_PER_KEYPAIR = 80 + 32 = 112
//      SEED_PER_ENCAPS  = 16 + 32 = 48
//
// Slots in the batched seed buffer are exactly this many bytes apart.
// Under-provisioning surfaces as LUX_HQC_ERROR_RNG_FAILED because the
// randombytes shim runs out of seed bytes mid-op. Over-provisioning
// is fine — unused bytes are zeroised on clear.
constexpr size_t SEED_PER_KEYPAIR = 112;
constexpr size_t SEED_PER_ENCAPS  = 48;

} // namespace

// =============================================================================
// Batch entry points
// =============================================================================

extern "C" LuxHQCError lux_hqc_keypair_batch(LuxHQCMode mode,
                                            uint8_t* pks,
                                            uint8_t* sks,
                                            const uint8_t* seeds,
                                            size_t count) {
    if (pks == nullptr || sks == nullptr || seeds == nullptr) {
        return LUX_HQC_ERROR_INVALID_ARG;
    }
    if (count == 0) {
        return LUX_HQC_OK;
    }
    const ModeImpl* impl = mode_impl(mode);
    if (impl == nullptr) {
        return LUX_HQC_ERROR_INVALID_MODE;
    }

    // Per-slot exit status. We can't early-return out of a parallel
    // loop, so each iteration records its result and we reduce after.
    LuxHQCError final_status = LUX_HQC_OK;

#if defined(_OPENMP)
    #pragma omp parallel for shared(final_status)
#endif
    for (long long i = 0; i < static_cast<long long>(count); ++i) {
        const uint8_t* seed_i = seeds + static_cast<size_t>(i) * SEED_PER_KEYPAIR;
        uint8_t* pk_i = pks + static_cast<size_t>(i) * impl->pk_bytes;
        uint8_t* sk_i = sks + static_cast<size_t>(i) * impl->sk_bytes;

        // Install the per-slot seed into TLS, run the op, clear.
        lux_hqc_install_seed(seed_i, SEED_PER_KEYPAIR);
        int rc = impl->keypair(pk_i, sk_i);
        lux_hqc_clear_seed();

        if (rc != 0) {
#if defined(_OPENMP)
            #pragma omp critical
#endif
            {
                if (final_status == LUX_HQC_OK) {
                    final_status = LUX_HQC_ERROR_RNG_FAILED;
                }
            }
        }
    }

    return final_status;
}

extern "C" LuxHQCError lux_hqc_encaps_batch(LuxHQCMode mode,
                                           uint8_t* cts,
                                           uint8_t* sss,
                                           const uint8_t* pks,
                                           const uint8_t* seeds,
                                           size_t count) {
    if (cts == nullptr || sss == nullptr || pks == nullptr || seeds == nullptr) {
        return LUX_HQC_ERROR_INVALID_ARG;
    }
    if (count == 0) {
        return LUX_HQC_OK;
    }
    const ModeImpl* impl = mode_impl(mode);
    if (impl == nullptr) {
        return LUX_HQC_ERROR_INVALID_MODE;
    }

    LuxHQCError final_status = LUX_HQC_OK;

#if defined(_OPENMP)
    #pragma omp parallel for shared(final_status)
#endif
    for (long long i = 0; i < static_cast<long long>(count); ++i) {
        const uint8_t* seed_i = seeds + static_cast<size_t>(i) * SEED_PER_ENCAPS;
        const uint8_t* pk_i = pks + static_cast<size_t>(i) * impl->pk_bytes;
        uint8_t* ct_i = cts + static_cast<size_t>(i) * impl->ct_bytes;
        uint8_t* ss_i = sss + static_cast<size_t>(i) * impl->ss_bytes;

        lux_hqc_install_seed(seed_i, SEED_PER_ENCAPS);
        int rc = impl->encaps(ct_i, ss_i, pk_i);
        lux_hqc_clear_seed();

        if (rc != 0) {
#if defined(_OPENMP)
            #pragma omp critical
#endif
            {
                if (final_status == LUX_HQC_OK) {
                    final_status = LUX_HQC_ERROR_RNG_FAILED;
                }
            }
        }
    }

    return final_status;
}

extern "C" LuxHQCError lux_hqc_decaps_batch(LuxHQCMode mode,
                                           uint8_t* sss,
                                           const uint8_t* cts,
                                           const uint8_t* sks,
                                           size_t count) {
    if (sss == nullptr || cts == nullptr || sks == nullptr) {
        return LUX_HQC_ERROR_INVALID_ARG;
    }
    if (count == 0) {
        return LUX_HQC_OK;
    }
    const ModeImpl* impl = mode_impl(mode);
    if (impl == nullptr) {
        return LUX_HQC_ERROR_INVALID_MODE;
    }

    // Decapsulation consumes no entropy (FO-transform re-encryption
    // is deterministic given sk + ct). Implicit rejection means we
    // ignore the return code — a tampered ciphertext yields a
    // pseudorandom ss, not an error. So this loop is the simplest
    // of the three.

#if defined(_OPENMP)
    #pragma omp parallel for
#endif
    for (long long i = 0; i < static_cast<long long>(count); ++i) {
        const uint8_t* sk_i = sks + static_cast<size_t>(i) * impl->sk_bytes;
        const uint8_t* ct_i = cts + static_cast<size_t>(i) * impl->ct_bytes;
        uint8_t* ss_i = sss + static_cast<size_t>(i) * impl->ss_bytes;
        // Return code is the rejection indicator — both the
        // accept-path and reject-path produce a valid 64-byte
        // shared secret; the caller compares to detect rejection.
        (void) impl->decaps(ss_i, ct_i, sk_i);
    }

    return LUX_HQC_OK;
}
