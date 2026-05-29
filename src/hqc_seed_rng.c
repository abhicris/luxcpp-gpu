// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// HQC seed RNG glue.
//
// PQClean's HQC reference declares an external `randombytes(out, n)`
// that the linker resolves to whatever the host application provides.
// Our host application is the lux GPU library — we install a
// per-thread seed buffer and serve bytes from it.
//
// This gives us:
//   1. Determinism. Same seed -> byte-identical keypair/ciphertext.
//      Validators on chain reach consensus on ciphertext bytes.
//   2. Batch independence. The batch entry point sets a fresh seed
//      slice per item, so item N's RNG state never leaks into item
//      N+1's output.
//   3. No global lock for the inner C call: the seed lives in
//      thread-local storage. Different goroutines / threads on the
//      Go/C++ boundary cannot collide.
//
// The implementation is C (not C++) so it can be linked into a plain
// C TU and so the PQClean reference resolves `randombytes` the same
// way it would in PQClean's own test harness.

#include "hqc_pqclean_bridge.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Thread-local seed buffer. PQClean HQC consumes at most ~80 bytes per
// op (SEED_BYTES=40 for keygen, VEC_K_SIZE_BYTES + SALT_SIZE_BYTES =
// 16+16=32 for enc-128, up to 32+16=48 for enc-256). 256 bytes leaves
// headroom for any future PQClean revision.
//
// We use __thread (GCC/Clang) and fall back to MSVC's __declspec
// equivalent. Both are well-supported on every platform the GPU
// library targets.
#if defined(_MSC_VER)
#define HQC_TLS __declspec(thread)
#else
#define HQC_TLS __thread
#endif

#define HQC_SEED_BUF_SIZE 512

static HQC_TLS uint8_t  hqc_seed_buf[HQC_SEED_BUF_SIZE];
static HQC_TLS size_t   hqc_seed_len = 0;
static HQC_TLS size_t   hqc_seed_pos = 0;

void lux_hqc_install_seed(const uint8_t* seed, size_t seed_len) {
    if (seed_len > HQC_SEED_BUF_SIZE) {
        seed_len = HQC_SEED_BUF_SIZE;
    }
    if (seed != NULL && seed_len > 0) {
        memcpy(hqc_seed_buf, seed, seed_len);
    }
    hqc_seed_len = seed_len;
    hqc_seed_pos = 0;
}

void lux_hqc_clear_seed(void) {
    // Zeroise on clear — we treat the buffer as secret material
    // because the seed determines the private key on keygen.
    if (hqc_seed_len > 0) {
        // volatile pointer prevents the compiler from eliding the
        // memset as dead-store (the buffer is TLS and the function
        // returns immediately afterwards).
        volatile uint8_t* p = hqc_seed_buf;
        for (size_t i = 0; i < HQC_SEED_BUF_SIZE; ++i) {
            p[i] = 0;
        }
    }
    hqc_seed_len = 0;
    hqc_seed_pos = 0;
}

// lux_hqc_seed_has_bytes — non-zero when the TLS seed buffer has
// unread bytes. Used by downstream randombytes shims to decide
// whether to serve from the buffer or fall back to their own source.
int lux_hqc_seed_has_bytes(void);
int lux_hqc_seed_has_bytes(void) {
    return (hqc_seed_pos < hqc_seed_len) ? 1 : 0;
}

// lux_hqc_randombytes — serves bytes from the TLS seed buffer. This
// is the canonical reader for the lux GPU library's HQC kernels.
// Standalone binaries (e.g. the MLX test_hqc executable) install a
// separate randombytes shim that simply forwards to this function;
// see test_hqc_randombytes.c. Go binaries that link crypto/hqc do
// NOT use this directly — they install a more capable randombytes
// that dispatches between the TLS buffer and a Go io.Reader.
int lux_hqc_randombytes(uint8_t* x, size_t xlen);
int lux_hqc_randombytes(uint8_t* x, size_t xlen) {
    if (xlen == 0) {
        return 0;
    }
    if (x == NULL) {
        return -1;
    }
    if (hqc_seed_pos + xlen > hqc_seed_len) {
        return -1;
    }
    memcpy(x, hqc_seed_buf + hqc_seed_pos, xlen);
    hqc_seed_pos += xlen;
    return 0;
}
