// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Canonical host-side ML-DSA / Dilithium (FIPS 204) batch surface.
//
// Decomplection note (Hickey):
//   FIPS 204 Verify decomposes into:
//
//     1. NTT(t1) public-key matrix lift                   — independent per pk
//     2. Sample c̃ (challenge polynomial) from msg + ρ    — independent per (msg,pk)
//     3. Compute w'_1 = HighBits(A · z - 2^d c · t1)      — independent per (sig,pk)
//     4. Recompute c̃' = H(μ || w'_1) and compare to c̃    — independent per element
//
//   Every step is data-parallel across the batch dimension. The only
//   cross-element dependency is none. This is the textbook GPU dispatch
//   pattern: one warp per signature, NTT kernels on a thread block.
//
//   On the host this becomes a parallel-for over the batch with the inner
//   per-signature work done via the PQClean reference. The host wrapper
//   exists to:
//
//     (a) Provide the C ABI that lux-accel's lux_mldsa_*_batch can dispatch
//         into (replacing the current NOT_SUPPORTED stub).
//     (b) Be the single place the Metal/CUDA plugins can mirror — same byte
//         layout (Mode + flat pk/sig/msg tensors) and same per-element call
//         signature. When a plugin loads it overrides the weak symbol; the
//         host wrapper is the CPU floor and the byte-equivalence oracle.
//
// Mode encoding (matches lux/accel/c_api.h MLDSAVerifyBatch):
//   2 → ML-DSA-44   pk=1312  sk=2560  sig=2420   (NIST L2, compat tier)
//   3 → ML-DSA-65   pk=1952  sk=4032  sig=3309   (NIST L3, canonical)
//   5 → ML-DSA-87   pk=2592  sk=4896  sig=4627   (NIST L5, high-value)
//
// Equivalence contract:
//   For any (sk, msg) the host wrapper produces the same signature bytes as
//   `lux::crypto::mldsa::sign_{44,65,87}` invoked directly. For any
//   (pk, msg, sig) it produces the same accept/reject decision as
//   `lux::crypto::mldsa::verify_{44,65,87}`. The wrapper does NOT re-
//   implement FIPS 204; it parallelizes invocations of the PQClean reference.
//
// Concurrency:
//   We use libdispatch (Grand Central Dispatch) on Apple platforms — it
//   schedules onto the high-performance cores by default and uses the
//   global concurrent queue at QOS_CLASS_USER_INITIATED. On Linux the
//   fallback is std::thread with a worker pool sized at
//   std::thread::hardware_concurrency().
//
//   No data dependency between batch elements ⇒ no synchronization beyond
//   the dispatch_apply barrier (or wait-group on Linux). Per-element work
//   writes to its own row of the output tensor.

#pragma once

#include <cstddef>
#include <cstdint>

namespace lux {
namespace dilithium {

// ---- size pins (FIPS 204) -----------------------------------------------------

constexpr std::size_t kPK44   = 1312;
constexpr std::size_t kSK44   = 2560;
constexpr std::size_t kSig44  = 2420;
constexpr std::size_t kPK65   = 1952;
constexpr std::size_t kSK65   = 4032;
constexpr std::size_t kSig65  = 3309;
constexpr std::size_t kPK87   = 2592;
constexpr std::size_t kSK87   = 4896;
constexpr std::size_t kSig87  = 4627;

// ---- C ABI status codes (mirror lux/accel/c_api.h) ----------------------------

enum class Status : int {
  Ok               = 0,
  InvalidArgument  = 3,
  NotSupported     = 4,
  KernelError      = 6,
};

// ---- Batch verify -------------------------------------------------------------
//
// verify_batch verifies n FIPS 204 signatures in parallel.
//
//   mode      : 2 / 3 / 5 (see header doc)
//   n         : batch size
//   msgs      : msgs[i*msg_width .. (i+1)*msg_width]
//   msg_width : width of each msg row (right-padded with zeros for short msgs)
//   msg_lens  : per-row actual length (msg_lens[i] <= msg_width); if nullptr
//               we treat every row as msg_width bytes long
//   sigs      : sigs[i*sig_size .. (i+1)*sig_size]
//   pks       : pks[i*pk_size  .. (i+1)*pk_size]
//   results   : results[i] ∈ {0, 1} — set to 1 iff the i-th signature verifies
//
// Returns Ok on a clean dispatch; results vector is dense. Returns
// InvalidArgument if any pointer is null and n>0, or if mode is not in {2,3,5}.
Status verify_batch(int mode,
                    std::size_t n,
                    const std::uint8_t* msgs,
                    std::size_t msg_width,
                    const std::size_t* msg_lens,
                    const std::uint8_t* sigs,
                    const std::uint8_t* pks,
                    std::uint8_t* results);

// ---- Batch sign ---------------------------------------------------------------
//
// sign_batch signs n FIPS 204 messages in parallel.
//
//   mode      : 2 / 3 / 5
//   n         : batch size
//   msgs      : msgs[i*msg_width .. (i+1)*msg_width]
//   msg_width : width of each msg row (right-padded with zeros for short msgs)
//   msg_lens  : per-row actual length (msg_lens[i] <= msg_width); if nullptr
//               we treat every row as msg_width bytes long
//   sks       : sks[i*sk_size .. (i+1)*sk_size]
//   sigs      : sigs[i*sig_size .. (i+1)*sig_size] — written
//   sig_lens  : per-row actual signature length (out param); if nullptr we
//               trust the caller-provided sig_size buffer to be the max
//
// FIPS 204 signing pulls fresh entropy via PQClean's randombytes hook. For
// determistic-mode signing (KAT replay), callers should set the appropriate
// PQClean compile flag at build time; this wrapper does not expose a
// deterministic-flag toggle.
Status sign_batch(int mode,
                  std::size_t n,
                  const std::uint8_t* msgs,
                  std::size_t msg_width,
                  const std::size_t* msg_lens,
                  const std::uint8_t* sks,
                  std::uint8_t* sigs,
                  std::size_t* sig_lens);

// ---- Size helpers -------------------------------------------------------------

// pk_size_for_mode returns the FIPS 204 pk byte length for mode ∈ {2,3,5}, or
// 0 for unrecognized modes.
constexpr std::size_t pk_size_for_mode(int mode) noexcept {
  switch (mode) {
    case 2: return kPK44;
    case 3: return kPK65;
    case 5: return kPK87;
    default: return 0;
  }
}

// sk_size_for_mode mirrors pk_size_for_mode for secret keys.
constexpr std::size_t sk_size_for_mode(int mode) noexcept {
  switch (mode) {
    case 2: return kSK44;
    case 3: return kSK65;
    case 5: return kSK87;
    default: return 0;
  }
}

// sig_size_for_mode mirrors pk_size_for_mode for signatures.
constexpr std::size_t sig_size_for_mode(int mode) noexcept {
  switch (mode) {
    case 2: return kSig44;
    case 3: return kSig65;
    case 5: return kSig87;
    default: return 0;
  }
}

}  // namespace dilithium
}  // namespace lux
