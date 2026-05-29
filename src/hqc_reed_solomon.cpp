// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// HQC Reed-Solomon decode kernel.
//
// HQC's outer code is Reed-Solomon over GF(2^8). The decoder uses
// Berlekamp's simplified algorithm in its constant-time form, the
// additive FFT for finding error locator roots, then computes error
// values via the Forney algorithm.
//
// Correcting capacity (PARAM_DELTA):
//   HQC-128: 15
//   HQC-192: 16
//   HQC-256: 29
//
// We delegate to the PQClean reference — that is the byte-equal
// canonical answer. The kernel takes a single PARAM_N1-byte codeword
// (note: the PQClean decode mutates `cdw` in place during error
// correction, so we copy into a stack buffer for the kernel's own
// safety; the caller's input is preserved).
//
// Constant-time: PQClean's compute_elp and compute_error_values are
// branch-free (see the explicit mask1/mask2/mask12 commentary in
// reed_solomon.c). The additive FFT (fft.c) is likewise branch-free.

#include "lux/gpu/hqc.h"
#include "hqc_pqclean_bridge.h"
#include <cstring>

// PARAM_N1 (the Reed-Solomon code length in bytes) is:
//   128 -> 46
//   192 -> 56
//   256 -> 90
// We dispatch via the params query rather than #include parameters.h
// to keep this TU independent of PQClean's macros (which conflict
// across modes if you include all three parameters.h's in one file).
static constexpr size_t HQC128_PARAM_N1 = 46;
static constexpr size_t HQC192_PARAM_N1 = 56;
static constexpr size_t HQC256_PARAM_N1 = 90;

// Largest PARAM_N1 across all modes — sizes the on-stack scratch.
static constexpr size_t HQC_MAX_PARAM_N1 = HQC256_PARAM_N1;

extern "C" LuxHQCError lux_hqc_reed_solomon_decode(LuxHQCMode mode,
                                                  uint8_t* msg,
                                                  uint8_t* cdw) {
    if (msg == nullptr || cdw == nullptr) {
        return LUX_HQC_ERROR_INVALID_ARG;
    }
    // Copy codeword to scratch — PQClean's reed_solomon_decode mutates
    // its `cdw` argument (the error correction step XORs error values
    // into the codeword). We honour the caller's "read-only" expectation.
    uint8_t scratch[HQC_MAX_PARAM_N1];
    size_t n1;
    switch (mode) {
        case LUX_HQC_128: n1 = HQC128_PARAM_N1; break;
        case LUX_HQC_192: n1 = HQC192_PARAM_N1; break;
        case LUX_HQC_256: n1 = HQC256_PARAM_N1; break;
        default: return LUX_HQC_ERROR_INVALID_MODE;
    }
    std::memcpy(scratch, cdw, n1);

    switch (mode) {
        case LUX_HQC_128:
            PQCLEAN_HQC128_CLEAN_reed_solomon_decode(msg, scratch);
            return LUX_HQC_OK;
        case LUX_HQC_192:
            PQCLEAN_HQC192_CLEAN_reed_solomon_decode(msg, scratch);
            return LUX_HQC_OK;
        case LUX_HQC_256:
            PQCLEAN_HQC256_CLEAN_reed_solomon_decode(msg, scratch);
            return LUX_HQC_OK;
        default:
            return LUX_HQC_ERROR_INVALID_MODE;
    }
}
