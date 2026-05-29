// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PQClean HQC reference symbol bridge.
//
// We do NOT relink PQClean inside the GPU library — the canonical
// source of truth lives at luxfi/crypto/hqc/pqclean/. Instead, the
// kernels here declare the symbols they need and link against the
// PQClean amalgamators built into the luxgpu_hqc_pqclean object
// library.
//
// All three parameter sets coexist because PQClean namespaces every
// function (PQCLEAN_HQC128_CLEAN_*, PQCLEAN_HQC192_CLEAN_*, etc.).

#ifndef LUX_GPU_SRC_HQC_PQCLEAN_BRIDGE_H
#define LUX_GPU_SRC_HQC_PQCLEAN_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// -----------------------------------------------------------------------------
// HQC-128
// -----------------------------------------------------------------------------
int PQCLEAN_HQC128_CLEAN_crypto_kem_keypair(uint8_t* pk, uint8_t* sk);
int PQCLEAN_HQC128_CLEAN_crypto_kem_enc(uint8_t* ct, uint8_t* ss, const uint8_t* pk);
int PQCLEAN_HQC128_CLEAN_crypto_kem_dec(uint8_t* ss, const uint8_t* ct, const uint8_t* sk);
void PQCLEAN_HQC128_CLEAN_vect_mul(uint64_t* o, const uint64_t* v1, const uint64_t* v2);
void PQCLEAN_HQC128_CLEAN_reed_solomon_decode(uint8_t* msg, uint8_t* cdw);
void PQCLEAN_HQC128_CLEAN_reed_muller_decode(uint8_t* msg, const uint64_t* cdw);

// -----------------------------------------------------------------------------
// HQC-192
// -----------------------------------------------------------------------------
int PQCLEAN_HQC192_CLEAN_crypto_kem_keypair(uint8_t* pk, uint8_t* sk);
int PQCLEAN_HQC192_CLEAN_crypto_kem_enc(uint8_t* ct, uint8_t* ss, const uint8_t* pk);
int PQCLEAN_HQC192_CLEAN_crypto_kem_dec(uint8_t* ss, const uint8_t* ct, const uint8_t* sk);
void PQCLEAN_HQC192_CLEAN_vect_mul(uint64_t* o, const uint64_t* v1, const uint64_t* v2);
void PQCLEAN_HQC192_CLEAN_reed_solomon_decode(uint8_t* msg, uint8_t* cdw);
void PQCLEAN_HQC192_CLEAN_reed_muller_decode(uint8_t* msg, const uint64_t* cdw);

// -----------------------------------------------------------------------------
// HQC-256
// -----------------------------------------------------------------------------
int PQCLEAN_HQC256_CLEAN_crypto_kem_keypair(uint8_t* pk, uint8_t* sk);
int PQCLEAN_HQC256_CLEAN_crypto_kem_enc(uint8_t* ct, uint8_t* ss, const uint8_t* pk);
int PQCLEAN_HQC256_CLEAN_crypto_kem_dec(uint8_t* ss, const uint8_t* ct, const uint8_t* sk);
void PQCLEAN_HQC256_CLEAN_vect_mul(uint64_t* o, const uint64_t* v1, const uint64_t* v2);
void PQCLEAN_HQC256_CLEAN_reed_solomon_decode(uint8_t* msg, uint8_t* cdw);
void PQCLEAN_HQC256_CLEAN_reed_muller_decode(uint8_t* msg, const uint64_t* cdw);

// -----------------------------------------------------------------------------
// Custom RNG glue. PQClean's reference resolves `randombytes` at link
// time; the linker pulls our shim, which calls back to a per-thread
// reader. The reader is installed by the C++ HQC host functions and
// reads from a deterministic seed slice (so a batch operation feeds
// distinct seeds to distinct items).
//
// hqc_install_seed sets the next N bytes the linker's randombytes()
// will return. After N bytes are consumed the reader returns -1.
// -----------------------------------------------------------------------------
void lux_hqc_install_seed(const uint8_t* seed, size_t seed_len);
void lux_hqc_clear_seed(void);

// lux_hqc_randombytes serves bytes from the TLS seed buffer installed
// via lux_hqc_install_seed. Returns 0 on success, non-zero on seed
// exhaustion. Downstream randombytes shims call this when they want
// to honour a caller-provided deterministic seed (vs falling back to
// a Go io.Reader or system entropy).
int lux_hqc_randombytes(uint8_t* out, size_t n);

// lux_hqc_seed_has_bytes returns 1 iff the TLS seed buffer has unread
// bytes pending. Used to dispatch between the seed-buffer path and a
// fallback entropy source.
int lux_hqc_seed_has_bytes(void);

#ifdef __cplusplus
}
#endif

#endif // LUX_GPU_SRC_HQC_PQCLEAN_BRIDGE_H
