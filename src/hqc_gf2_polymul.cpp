// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// HQC GF(2)^N polynomial multiplication kernel.
//
// HQC's hot path is multiplication of two polynomials over GF(2)
// modulo X^N - 1 (where N is 17669, 35851, or 57637 depending on
// parameter set). The reference algorithm is bit-sliced Karatsuba
// with a 64-bit PCLMUL-shaped base case, identical to the PQClean
// reference implementation under crypto_kem/hqc-N/clean/gf2x.c.
//
// We delegate to PQClean for byte-equal correctness — this is the
// canonical answer every backend must produce. Metal/CUDA kernels
// override lux_hqc_gf2_polymul with bit-parallel SIMD variants but
// MUST return the same uint64[VEC_N_SIZE_64] result.
//
// Threading: PQClean's vect_mul is stack-allocated and has no
// internal locks. Multiple threads may call this entry point
// concurrently as long as their buffers don't alias.

#include "lux/gpu/hqc.h"
#include "hqc_pqclean_bridge.h"
#include <cstring>

extern "C" LuxHQCError lux_hqc_gf2_polymul(LuxHQCMode mode,
                                          uint64_t* c,
                                          const uint64_t* a,
                                          const uint64_t* b) {
    if (c == nullptr || a == nullptr || b == nullptr) {
        return LUX_HQC_ERROR_INVALID_ARG;
    }
    // Defensive: the inputs MUST be distinct from the output. PQClean
    // assumes no aliasing — overwriting `a` mid-Karatsuba corrupts the
    // recursion. We don't have a portable way to check this without
    // pointer comparison; we just enforce it.
    if (c == a || c == b) {
        return LUX_HQC_ERROR_INVALID_ARG;
    }
    switch (mode) {
        case LUX_HQC_128:
            PQCLEAN_HQC128_CLEAN_vect_mul(c, a, b);
            return LUX_HQC_OK;
        case LUX_HQC_192:
            PQCLEAN_HQC192_CLEAN_vect_mul(c, a, b);
            return LUX_HQC_OK;
        case LUX_HQC_256:
            PQCLEAN_HQC256_CLEAN_vect_mul(c, a, b);
            return LUX_HQC_OK;
        default:
            return LUX_HQC_ERROR_INVALID_MODE;
    }
}
