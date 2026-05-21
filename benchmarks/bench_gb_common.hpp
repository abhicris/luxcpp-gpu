// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Google-Benchmark based suite — common helpers.
//
// This is a SEPARATE harness from bench_common.hpp (which uses a hand-rolled
// chrono timer). The two coexist:
//   - bench_common.hpp    : feeds bench_all / bench_crypto / bench_fhe (existing)
//   - bench_gb_common.hpp : feeds bench_gb_main (new, google-benchmark based)
//
// The new suite compares luxgpu CPU + Metal against reference libraries
// linked in directly from luxcpp/crypto static archives.
//
// Design:
//   - LuxFixture: holds one LuxGPU* per backend (created once per benchmark
//     instance, destroyed at teardown).
//   - REGISTER_LUXGPU_BENCH(name, op, arg): registers (CPU, Metal) variants.
//   - REGISTER_REF_BENCH(name, op): registers a reference-lib variant.
//   - Result reporter: a custom BenchmarkReporter that writes a tabular
//     Markdown file (alongside the default console output) when the env var
//     LUXGPU_BENCH_MD is set.
//
// References linked:
//   - libbn254.a   (luxcpp/crypto bn254 — single-thread CPU reference)
//   - libbls.a     (luxcpp/crypto bls — wraps blst internally; this is the
//                   blst-based reference for BLS12-381)
//   - libkeccak.a  (xkcp-based keccak256)
//   - libblake3.a  (Blake3 official C reference)
//   - libsecp256k1.a (CPU secp256k1)
//   - libed25519.a (ed25519-donna based)
//   - libmldsa.a / libmlkem.a / libslhdsa.a (NIST PQC reference)
//   - libposeidon.a (Poseidon2 BN254 + Goldilocks reference)
//   - libntt.a     (NTT reference, Goldilocks-friendly)

#pragma once

#include "lux/gpu.h"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

// =============================================================================
// Reference library declarations (link from luxcpp/crypto/build/*.a)
// =============================================================================
//
// Only declare what we benchmark. Keep this list minimal so the suite still
// links even when some refs are missing — guarded calls fall back to N/A.

extern "C" {
// crypto.h dispatcher
uint64_t crypto_status(void);

// hashes
int blake3(const uint8_t* in, size_t in_len, uint8_t out[32]);
int blake3_batch(const uint8_t* const* in, const size_t* in_len,
                 size_t n, uint8_t* out_flat);
int keccak256_batch(const uint8_t* const* in, const size_t* in_len,
                    size_t n, uint8_t* out_flat);
// poseidon
int poseidon_bn254(const uint8_t* in, size_t in_len, uint8_t out[32]);
int poseidon_goldilocks(const uint8_t* in, size_t in_len, uint8_t out[32]);

// EC classical
int bn254_add(const uint8_t in[128], uint8_t out[64]);
int bn254_mul(const uint8_t in[96], uint8_t out[64]);
int bls_sign(const uint8_t sk[32], const uint8_t* msg, size_t msg_len, uint8_t sig[96]);
int bls_verify(const uint8_t pk[48], const uint8_t* msg, size_t msg_len, const uint8_t sig[96]);
int bls_keygen(const uint8_t seed[32], uint8_t sk[32]);
int bls_sk_to_pk(const uint8_t sk[32], uint8_t pk[48]);

// signatures
int secp256k1_recover(const uint8_t msg32[32], const uint8_t sig[65], uint8_t pubkey[64]);
int secp256k1_verify(const uint8_t pk[64], const uint8_t msg32[32], const uint8_t sig[64]);

int ed25519_keygen(const uint8_t seed[32], uint8_t sk[32], uint8_t pk[32]);
int ed25519_sign(const uint8_t sk[32], const uint8_t* msg, size_t msg_len, uint8_t sig[64]);
int ed25519_verify(const uint8_t pk[32], const uint8_t* msg, size_t msg_len, const uint8_t sig[64]);

// PQ
int mldsa_keygen(int mode, const uint8_t seed[32], uint8_t* pk, uint8_t* sk);
int mldsa_sign(int mode, const uint8_t* sk, const uint8_t* msg, size_t msg_len,
               uint8_t* sig, size_t* sig_len);
int mldsa_verify(int mode, const uint8_t* pk, const uint8_t* msg, size_t msg_len,
                 const uint8_t* sig, size_t sig_len);

int mlkem_keygen(int mode, const uint8_t seed[32], uint8_t* pk, uint8_t* sk);
int mlkem_encap(int mode, const uint8_t* pk, uint8_t* ct, uint8_t ss[32]);
int mlkem_decap(int mode, const uint8_t* sk, const uint8_t* ct, uint8_t ss[32]);

int slhdsa_keygen(int mode, const uint8_t seed[32], uint8_t* pk, uint8_t* sk);
int slhdsa_sign(int mode, const uint8_t* sk, const uint8_t* msg, size_t msg_len,
                uint8_t* sig, size_t* sig_len);
int slhdsa_verify(int mode, const uint8_t* pk, const uint8_t* msg, size_t msg_len,
                  const uint8_t* sig, size_t sig_len);

// NTT
int ntt_forward(uint64_t* coeffs, size_t n, uint64_t modulus, uint64_t root);
int ntt_inverse(uint64_t* coeffs, size_t n, uint64_t modulus, uint64_t root_inv);
}

namespace luxbench {

// =============================================================================
// Deterministic byte filler — every benchmark uses the same seed so runs are
// reproducible. Pass a unique key per call site to decorrelate streams.
// =============================================================================

inline void fill_bytes(uint8_t* dst, std::size_t n, std::uint64_t key) {
    // splitmix64 — branchless, deterministic, no extra state.
    std::uint64_t s = key ^ 0x9E3779B97F4A7C15ULL;
    std::size_t i = 0;
    while (i + 8 <= n) {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        std::memcpy(dst + i, &z, 8);
        i += 8;
    }
    if (i < n) {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        std::uint8_t buf[8];
        std::memcpy(buf, &z, 8);
        std::memcpy(dst + i, buf, n - i);
    }
}

inline void fill_u64(std::uint64_t* dst, std::size_t n,
                     std::uint64_t modulus, std::uint64_t key) {
    std::uint64_t s = key ^ 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < n; ++i) {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        dst[i] = modulus ? (z % modulus) : z;
    }
}

// =============================================================================
// Backend lifetime — share ONE LuxGPU per backend across the whole process.
//
// Creating + destroying a Metal context per benchmark call corrupts the
// MTLCommandQueueDescriptorInternal cache on Apple Silicon (observed:
// "Method cache corrupted ... 'enableLowLatencyWaitSharedEvent'" the moment
// the second per-bench Metal context is created). Holding ONE Metal context
// for the lifetime of the process avoids the teardown race entirely and
// also amortizes the plugin-load + pipeline-compile cost across hundreds
// of small benchmarks (where it would otherwise dominate).
//
// We intentionally never destroy the singletons — they live until process
// exit. macOS reclaims the Metal device on exit; this is a fine pattern
// for a one-shot benchmark binary.
// =============================================================================

inline LuxGPU* get_shared_gpu(LuxBackend b) {
    // Per-backend slot. Two backends in the suite (CPU, Metal); the rest
    // never instantiate.
    static LuxGPU* slots[4] = {nullptr, nullptr, nullptr, nullptr};
    static bool   tried[4]  = {false, false, false, false};
    const int idx = static_cast<int>(b);
    if (idx < 0 || idx >= 4) return nullptr;
    if (tried[idx]) return slots[idx];
    tried[idx] = true;
    if (!lux_backend_available(b)) return nullptr;
    slots[idx] = lux_gpu_create_with_backend(b);
    return slots[idx];
}

struct GpuHandle {
    LuxGPU* gpu{nullptr};
    bool ok{false};
    LuxBackend backend{LUX_BACKEND_CPU};

    explicit GpuHandle(LuxBackend b) : backend(b) {
        gpu = get_shared_gpu(b);
        ok = (gpu != nullptr);
    }
    GpuHandle(const GpuHandle&) = delete;
    GpuHandle& operator=(const GpuHandle&) = delete;
    // No destructor — slot is process-shared and reused by the next bench.
    ~GpuHandle() = default;
};

inline const char* backend_tag(LuxBackend b) {
    switch (b) {
        case LUX_BACKEND_CPU:   return "luxgpu_cpu";
        case LUX_BACKEND_METAL: return "luxgpu_metal";
        case LUX_BACKEND_CUDA:  return "luxgpu_cuda";
        case LUX_BACKEND_DAWN:  return "luxgpu_webgpu";
        default:                return "luxgpu_unk";
    }
}

// =============================================================================
// Skip helper — when a backend or reference library isn't available we want
// the benchmark to be recorded but marked as N/A in the Markdown report.
// Calling state.SkipWithError() does both.
// =============================================================================

inline void skip_unavail(benchmark::State& state, const char* what) {
    state.SkipWithError((std::string("unavailable: ") + what).c_str());
}

} // namespace luxbench
