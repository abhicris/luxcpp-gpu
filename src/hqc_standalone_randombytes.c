// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone `randombytes` shim for libluxgpu_hqc.
//
// PQClean's HQC reference declares `extern int randombytes(...)` with
// the assumption that the host application provides it. For
// standalone use of the library (tests, benchmarks, command-line
// tools), we provide a simple shim that forwards to the canonical
// TLS-seed-buffer reader.
//
// When libluxgpu_hqc is linked into a binary that ALREADY provides
// `randombytes` (e.g. luxfi/crypto/hqc with cgo), this TU is omitted
// from the link by passing -DLUX_GPU_HQC_NO_STANDALONE_RNG=1 to the
// CMake configure step. The Lux build system already does this when
// the static lib is being consumed by the Go binding.

#include <stddef.h>
#include <stdint.h>

extern int lux_hqc_randombytes(uint8_t* x, size_t xlen);

int randombytes(uint8_t* x, size_t xlen);
int randombytes(uint8_t* x, size_t xlen) {
    return lux_hqc_randombytes(x, xlen);
}
