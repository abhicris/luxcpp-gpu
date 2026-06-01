// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Canonical host-side SLH-DSA / Magnetar (FIPS 205) batch surface.
//
// Decomplection note (Hickey):
//   SLH-DSA sign decomposes hierarchically into structurally-independent
//   sub-trees of hash work. Concretely, for SLH-DSA-SHA2-192f (canonical
//   Magnetar profile per Lux PQ naming lock):
//
//     a. R = PRF(skPrf, opt_rand, msg)         — serial, single SHAKE call
//     b. digest = H_msg(R, pk, msg)            — serial
//     c. FORS signature: k=33 trees, each tree
//        has 2^a = 256 leaves. Per leaf: a
//        SHA-256 invocation. Each tree is
//        INDEPENDENT of the others.            — parallel: k × 256 hashes
//     d. Hypertree XMSS: d=8 layers, each
//        layer has 2^h' = 8 leaves, each leaf
//        is a WOTS+ public key. Each WOTS+
//        public key is ~67 chains × 16 hashes.
//        Layers are SERIAL (each layer's
//        message is the next layer's root)
//        but within each layer the leaves
//        and chains are INDEPENDENT.            — parallel within layer
//
//   Total hash count for 192f sign: O(1M) SHA-256 invocations. ~80% are
//   independent at the chain granularity. This is exactly the workload
//   pattern a GPU dispatches as N workgroups (workgroup = WOTS+ chain).
//
//   The current implementation parallelizes the OUTERMOST dimension only —
//   across the batch of N signatures. Intra-signature parallelism (FORS
//   trees, WOTS+ chains) requires writing a Metal/CUDA kernel substrate
//   from scratch (~2000 lines per backend). That kernel lives at
//   luxcpp/crypto/slhdsa/gpu/{metal,cuda}/sign.{metal,cu} and is tracked
//   separately. When it lands, this host wrapper becomes the CPU
//   correctness oracle and the M1 CPU floor.
//
//   Why batch-only on CPU? Because the PQClean reference (which
//   cloudflare/circl wraps) serializes everything for portability. Calling
//   it from inside a parallel-for is the textbook batch parallelism
//   pattern: N independent (sk_i, msg_i) → sig_i function evaluations with
//   zero cross-evaluation data hazards.
//
// Mode encoding (mirrors luxcpp/crypto/slhdsa C ABI + lux/accel/c_api.h):
//   2  → SLH-DSA-SHA2-128f   pk=32   sk=64    sig=17088   NIST L1
//   3  → SLH-DSA-SHA2-192f   pk=48   sk=96    sig=35664   NIST L3   (canonical)
//   5  → SLH-DSA-SHA2-256f   pk=64   sk=128   sig=49856   NIST L5
//   12 → SLH-DSA-SHAKE-128f  pk=32   sk=64    sig=17088   NIST L1
//   13 → SLH-DSA-SHAKE-192f  pk=48   sk=96    sig=35664   NIST L3
//   15 → SLH-DSA-SHAKE-256f  pk=64   sk=128   sig=49856   NIST L5
//
// Equivalence:
//   SLH-DSA-SHA2 sign is DETERMINISTIC under the FIPS 205 SignDeterministic
//   entrypoint (opt_rand = 0^n). Two evaluations of (sk, msg) → sigma
//   produce byte-equal sigma. This wrapper exclusively dispatches to the
//   deterministic entrypoint so the parallel-batch is byte-equal to the
//   serial reference on every invocation.

#pragma once

#include <cstddef>
#include <cstdint>

namespace lux {
namespace slhdsa {

// ---- size pins (FIPS 205) -----------------------------------------------------
// Per FIPS 205 §10.2 the f / s suffix distinguishes fast vs small variants;
// both have the same pk/sk size and differ only in signature size and tree
// shape. Here we cover the 'f' variants which are the only ones the Lux
// substrate dispatches to via GPU.

constexpr std::size_t kPK128  = 32;
constexpr std::size_t kSK128  = 64;
constexpr std::size_t kSig128f = 17088;

constexpr std::size_t kPK192  = 48;
constexpr std::size_t kSK192  = 96;
constexpr std::size_t kSig192f = 35664;

constexpr std::size_t kPK256  = 64;
constexpr std::size_t kSK256  = 128;
constexpr std::size_t kSig256f = 49856;

// ---- C ABI status codes (mirror lux/accel/c_api.h + dilithium_host.hpp) -------

enum class Status : int {
  Ok               = 0,
  InvalidArgument  = 3,
  NotSupported     = 4,
  KernelError      = 6,
};

// ---- Batch sign ---------------------------------------------------------------
//
// sign_batch signs n FIPS 205 messages in parallel.
//
//   mode       : 2/3/5 (SHA2) or 12/13/15 (SHAKE)
//   n          : batch size
//   msgs       : msgs[i*msg_width .. (i+1)*msg_width]
//   msg_width  : width of each msg row (right-padded with zeros)
//   msg_lens   : per-row actual length (nullptr ⇒ assume msg_width)
//   sks        : sks[i*sk_size  .. (i+1)*sk_size]
//   sigs       : sigs[i*sig_size .. (i+1)*sig_size] — written
//   sig_lens   : per-row actual signature length (out param; nullptr ok)
//
// Determinism:
//   This wrapper invokes the FIPS 205 SignDeterministic entrypoint — no
//   per-call entropy is consumed. The same (sk, msg) input always produces
//   the same sigma bytes across all dispatch tiers.
Status sign_batch(int mode,
                  std::size_t n,
                  const std::uint8_t* msgs,
                  std::size_t msg_width,
                  const std::size_t* msg_lens,
                  const std::uint8_t* sks,
                  std::uint8_t* sigs,
                  std::size_t* sig_lens);

// ---- Batch verify (for completeness; the existing lux-accel
//      lux_slhdsa_verify_batch already dispatches at the c_api.cpp level) ------
Status verify_batch(int mode,
                    std::size_t n,
                    const std::uint8_t* msgs,
                    std::size_t msg_width,
                    const std::size_t* msg_lens,
                    const std::uint8_t* sigs,
                    const std::uint8_t* pks,
                    std::uint8_t* results);

// ---- Size helpers -------------------------------------------------------------

constexpr std::size_t pk_size_for_mode(int mode) noexcept {
  switch (mode) {
    case 2: case 12: return kPK128;
    case 3: case 13: return kPK192;
    case 5: case 15: return kPK256;
    default: return 0;
  }
}

constexpr std::size_t sk_size_for_mode(int mode) noexcept {
  switch (mode) {
    case 2: case 12: return kSK128;
    case 3: case 13: return kSK192;
    case 5: case 15: return kSK256;
    default: return 0;
  }
}

constexpr std::size_t sig_size_for_mode(int mode) noexcept {
  switch (mode) {
    case 2: case 12: return kSig128f;
    case 3: case 13: return kSig192f;
    case 5: case 15: return kSig256f;
    default: return 0;
  }
}

}  // namespace slhdsa
}  // namespace lux
