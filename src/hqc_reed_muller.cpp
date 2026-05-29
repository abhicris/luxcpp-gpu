// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// HQC Reed-Muller decode kernel.
//
// HQC's inner code is the first-order Reed-Muller code RM(1,7),
// duplicated MULTIPLICITY = ceil(PARAM_N2 / 128) times. Each
// PARAM_N1 byte of the Reed-Solomon codeword is expanded into
// PARAM_N2 bits of the concatenated codeword.
//
// Decoder: collect copies, run the Fast Hadamard Transform, find
// the peak. PQClean reference at reed_muller.c. We delegate to that
// reference for byte-equal correctness.
//
// All three modes use the same RM(1,7) base code — only the
// MULTIPLICITY differs:
//   HQC-128: PARAM_N2=384  -> MULTIPLICITY=3
//   HQC-192: PARAM_N2=640  -> MULTIPLICITY=5
//   HQC-256: PARAM_N2=640  -> MULTIPLICITY=5

#include "lux/gpu/hqc.h"
#include "hqc_pqclean_bridge.h"

extern "C" LuxHQCError lux_hqc_reed_muller_decode(LuxHQCMode mode,
                                                 uint8_t* msg,
                                                 const uint64_t* cdw) {
    if (msg == nullptr || cdw == nullptr) {
        return LUX_HQC_ERROR_INVALID_ARG;
    }
    switch (mode) {
        case LUX_HQC_128:
            PQCLEAN_HQC128_CLEAN_reed_muller_decode(msg, cdw);
            return LUX_HQC_OK;
        case LUX_HQC_192:
            PQCLEAN_HQC192_CLEAN_reed_muller_decode(msg, cdw);
            return LUX_HQC_OK;
        case LUX_HQC_256:
            PQCLEAN_HQC256_CLEAN_reed_muller_decode(msg, cdw);
            return LUX_HQC_OK;
        default:
            return LUX_HQC_ERROR_INVALID_MODE;
    }
}
