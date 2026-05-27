// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// ABI v7 smoke — exercises the 9 new public C API functions added
// alongside LUX_GPU_BACKEND_ABI_VERSION 7:
//
//   lux_bls12_381_g1add_eip2537            (op_bls12_381_g1add_eip2537)
//   lux_bls12_381_g1msm_eip2537            (op_bls12_381_g1msm_eip2537)
//   lux_bls12_381_g2add_eip2537            (op_bls12_381_g2add_eip2537)
//   lux_bls12_381_g2msm_eip2537            (op_bls12_381_g2msm_eip2537)
//   lux_bls12_381_pairing_eip2537          (op_bls12_381_pairing_eip2537)
//   lux_bls12_381_map_fp_to_g1_eip2537     (op_bls12_381_map_fp_to_g1_eip2537)
//   lux_bls12_381_map_fp2_to_g2_eip2537    (op_bls12_381_map_fp2_to_g2_eip2537)
//   lux_kzg_verify_eip4844                 (op_kzg_verify_eip4844)
//   lux_dex_match_clob                     (op_dex_match_clob)
//
// CPU vtbl returns NOT_SUPPORTED for each (the canonical CPU bodies live
// in cevm; lux-gpu is the consumer's consumer so the dep arrow can't
// reverse without a cycle). The cevm wrapper layer handles fallback.
//
// This test asserts the API exists, the vtbl dispatch fires, and the
// argument guards reject bad inputs. When a backend plugin specialises
// any op, swap the corresponding NOT_SUPPORTED assertion for a positive
// KAT vector.

#include "lux/gpu.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static int g_passed = 0;
static int g_failed = 0;

#define EXPECT(name, cond) do {                                            \
    if (!(cond)) {                                                         \
        std::fprintf(stderr, "  FAIL %s — %s\n", (name), #cond);           \
        ++g_failed;                                                        \
    } else {                                                               \
        std::printf("  ok  %s\n", (name));                                 \
        ++g_passed;                                                        \
    }                                                                      \
} while (0)

int main() {
    LuxGPU* gpu = lux_gpu_create_with_backend(LUX_BACKEND_CPU);
    if (!gpu) {
        std::fprintf(stderr, "FATAL: lux_gpu_create_with_backend(CPU) returned null\n");
        return 1;
    }

    std::printf("ABI v7 vtbl dispatch (CPU backend):\n");

    // ─── BLS12-381 EIP-2537 (7 ops) ────────────────────────────────────
    {
        uint8_t in[512] = {0};
        uint8_t out[256] = {0};
        EXPECT("lux_bls12_381_g1add_eip2537 (CPU returns NOT_SUPPORTED)",
               lux_bls12_381_g1add_eip2537(gpu, in, out) == LUX_ERROR_NOT_SUPPORTED);
        EXPECT("lux_bls12_381_g1msm_eip2537 (CPU returns NOT_SUPPORTED)",
               lux_bls12_381_g1msm_eip2537(gpu, in, 0, out) == LUX_ERROR_NOT_SUPPORTED);
        EXPECT("lux_bls12_381_g2add_eip2537 (CPU returns NOT_SUPPORTED)",
               lux_bls12_381_g2add_eip2537(gpu, in, out) == LUX_ERROR_NOT_SUPPORTED);
        EXPECT("lux_bls12_381_g2msm_eip2537 (CPU returns NOT_SUPPORTED)",
               lux_bls12_381_g2msm_eip2537(gpu, in, 0, out) == LUX_ERROR_NOT_SUPPORTED);
        EXPECT("lux_bls12_381_pairing_eip2537 (CPU returns NOT_SUPPORTED)",
               lux_bls12_381_pairing_eip2537(gpu, in, 0, out) == LUX_ERROR_NOT_SUPPORTED);
        EXPECT("lux_bls12_381_map_fp_to_g1_eip2537 (CPU returns NOT_SUPPORTED)",
               lux_bls12_381_map_fp_to_g1_eip2537(gpu, in, out) == LUX_ERROR_NOT_SUPPORTED);
        EXPECT("lux_bls12_381_map_fp2_to_g2_eip2537 (CPU returns NOT_SUPPORTED)",
               lux_bls12_381_map_fp2_to_g2_eip2537(gpu, in, out) == LUX_ERROR_NOT_SUPPORTED);
    }

    // ─── KZG EIP-4844 ──────────────────────────────────────────────────
    {
        uint8_t commit[48] = {0};
        uint8_t z[32] = {0};
        uint8_t y[32] = {0};
        uint8_t proof[48] = {0};
        bool valid = true;
        EXPECT("lux_kzg_verify_eip4844 (CPU returns NOT_SUPPORTED)",
               lux_kzg_verify_eip4844(gpu, commit, z, y, proof, &valid)
                   == LUX_ERROR_NOT_SUPPORTED);
    }

    // ─── DEX CLOB matcher ──────────────────────────────────────────────
    {
        uint8_t in[8] = {0};
        uint8_t out[32] = {0};
        size_t out_len = 999;
        EXPECT("lux_dex_match_clob (CPU returns NOT_SUPPORTED)",
               lux_dex_match_clob(gpu, in, sizeof(in), out, sizeof(out), &out_len)
                   == LUX_ERROR_NOT_SUPPORTED);
    }

    // ─── Argument guards ───────────────────────────────────────────────
    std::printf("\nArgument guards (must reject nullptr):\n");
    {
        uint8_t commit[48] = {0};
        uint8_t z[32] = {0};
        uint8_t y[32] = {0};
        uint8_t proof[48] = {0};
        bool valid = false;

        EXPECT("KZG: nullptr gpu",
               lux_kzg_verify_eip4844(nullptr, commit, z, y, proof, &valid)
                   == LUX_ERROR_INVALID_ARGUMENT);
        EXPECT("KZG: nullptr commit",
               lux_kzg_verify_eip4844(gpu, nullptr, z, y, proof, &valid)
                   == LUX_ERROR_INVALID_ARGUMENT);
        EXPECT("KZG: nullptr out_valid",
               lux_kzg_verify_eip4844(gpu, commit, z, y, proof, nullptr)
                   == LUX_ERROR_INVALID_ARGUMENT);

        uint8_t in[256] = {0};
        uint8_t out[128] = {0};
        EXPECT("BLS: nullptr gpu",
               lux_bls12_381_g1add_eip2537(nullptr, in, out)
                   == LUX_ERROR_INVALID_ARGUMENT);
        EXPECT("BLS: nullptr in",
               lux_bls12_381_g1add_eip2537(gpu, nullptr, out)
                   == LUX_ERROR_INVALID_ARGUMENT);
        EXPECT("BLS: nullptr out",
               lux_bls12_381_g1add_eip2537(gpu, in, nullptr)
                   == LUX_ERROR_INVALID_ARGUMENT);

        uint8_t dex_in[8] = {0};
        uint8_t dex_out[32] = {0};
        size_t out_len = 0;
        EXPECT("DEX: nullptr gpu",
               lux_dex_match_clob(nullptr, dex_in, 8, dex_out, 32, &out_len)
                   == LUX_ERROR_INVALID_ARGUMENT);
        EXPECT("DEX: nullptr out_len",
               lux_dex_match_clob(gpu, dex_in, 8, dex_out, 32, nullptr)
                   == LUX_ERROR_INVALID_ARGUMENT);
    }

    // ─── v6 regression — modexp + bn254 pairing still work ─────────────
    std::printf("\nv6 regression:\n");
    {
        uint8_t base[1] = {3};
        uint8_t exp[1]  = {4};
        uint8_t mod[1]  = {7};
        uint8_t out[1]  = {0};
        const LuxError err = lux_modexp(gpu, base, 1, exp, 1, mod, 1, out);
        EXPECT("v6 lux_modexp(3^4 mod 7) returns LUX_OK", err == LUX_OK);
        EXPECT("v6 lux_modexp(3^4 mod 7) = 4", out[0] == 4);
    }
    {
        uint8_t out[32] = {0};
        const LuxError err = lux_bn254_pairing(gpu, nullptr, out, 0);
        EXPECT("v6 lux_bn254_pairing(empty) returns LUX_OK", err == LUX_OK);
        EXPECT("v6 lux_bn254_pairing(empty) = 1 (identity)", out[31] == 1);
    }

    lux_gpu_destroy(gpu);

    std::printf("\n────────────────────────────────────────\n");
    std::printf("ABI v7 smoke: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
