// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Canonical host-side ML-DSA / Dilithium (FIPS 204) batch implementation.
//
// See dilithium_host.hpp for the architectural rationale. This translation
// unit is the SINGLE place in the GPU stack where FIPS 204 verify is wired.
// CPU, Metal, and CUDA backends all funnel through here when the
// per-substrate kernel returns NotSupported or is not loaded.
//
// Implementation strategy:
//
//   The PQClean reference (vendored at luxcpp/pqclean/crypto_sign/ml-dsa-*)
//   provides the only first-party FIPS 204 implementation in the Lux stack
//   that has full CAVP coverage. We invoke it via lux::crypto::mldsa::*
//   wrappers (luxcpp/crypto/mldsa/cpp/mldsa.hpp). The wrapper exists in
//   luxcpp/crypto; this translation unit lives in luxcpp/gpu (= lux/mlx)
//   so we don't take a hard dep on luxcpp/crypto at link time. Instead we
//   declare the wrapper signatures here and let the link step resolve them.
//
// Parallelism:
//
//   On Apple (libdispatch is always available), we use dispatch_apply_f
//   with the QOS_CLASS_USER_INITIATED concurrent queue. This is the same
//   primitive Metal command-buffer submission uses — when this code path
//   migrates to Metal it'll be a trivial swap to a compute pass.
//
//   On Linux we fall back to a thread-pool sized at hardware_concurrency().
//   A single C++20 std::jthread per chunk is sufficient here — we don't
//   need an explicit work-stealing scheduler because the batch is balanced
//   (each FIPS 204 verify takes ~constant time given a fixed parameter set).
//
// Failure semantics:
//
//   * mode ∉ {2,3,5}                 → InvalidArgument (no work done)
//   * any pointer null while n > 0   → InvalidArgument
//   * per-element PQClean reject     → results[i] = 0 (NOT a fatal error)
//   * any worker crash               → Status::KernelError, results undefined
//
//   Crash-policy: a verify failure (sig invalid) is a per-element bool, NOT
//   a function-level error. The function returns Status::Ok and the caller
//   reads results[]. This matches the FIPS 204 spec where verify is a
//   total function returning Accept/Reject.

#include "dilithium_host.hpp"

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

// Forward-declare the PQClean wrappers. At link time these resolve to
// luxcpp/crypto/mldsa/cpp/mldsa.cpp (lux_crypto_mldsa target).
namespace lux::crypto::mldsa {

bool sign_44(std::uint8_t* sig, std::size_t* siglen,
             const std::uint8_t* msg, std::size_t mlen,
             const std::uint8_t* sk);
bool sign_65(std::uint8_t* sig, std::size_t* siglen,
             const std::uint8_t* msg, std::size_t mlen,
             const std::uint8_t* sk);
bool sign_87(std::uint8_t* sig, std::size_t* siglen,
             const std::uint8_t* msg, std::size_t mlen,
             const std::uint8_t* sk);

bool verify_44(const std::uint8_t* sig, std::size_t siglen,
               const std::uint8_t* msg, std::size_t mlen,
               const std::uint8_t* pk);
bool verify_65(const std::uint8_t* sig, std::size_t siglen,
               const std::uint8_t* msg, std::size_t mlen,
               const std::uint8_t* pk);
bool verify_87(const std::uint8_t* sig, std::size_t siglen,
               const std::uint8_t* msg, std::size_t mlen,
               const std::uint8_t* pk);

}  // namespace lux::crypto::mldsa

namespace lux {
namespace dilithium {

namespace {

// dispatch_kind is the dispatcher selector. On Apple we have libdispatch
// available unconditionally — the host has Grand Central Dispatch in its
// libc. On Linux we use std::jthread.
enum class dispatch_kind {
#if defined(__APPLE__)
  GCD = 0,
#endif
  STD_THREAD = 1,
};

// pick_dispatch_kind chooses the active dispatcher for this build.
constexpr dispatch_kind pick_dispatch_kind() {
#if defined(__APPLE__)
  return dispatch_kind::GCD;
#else
  return dispatch_kind::STD_THREAD;
#endif
}

// verify_one dispatches a single FIPS 204 verify to the PQClean wrapper.
// Returns 1 on accept, 0 on reject. Never throws.
inline std::uint8_t verify_one(int mode,
                               const std::uint8_t* msg, std::size_t mlen,
                               const std::uint8_t* sig, std::size_t siglen,
                               const std::uint8_t* pk) noexcept {
  bool ok = false;
  switch (mode) {
    case 2: ok = lux::crypto::mldsa::verify_44(sig, siglen, msg, mlen, pk); break;
    case 3: ok = lux::crypto::mldsa::verify_65(sig, siglen, msg, mlen, pk); break;
    case 5: ok = lux::crypto::mldsa::verify_87(sig, siglen, msg, mlen, pk); break;
    default: return 0;
  }
  return ok ? 1 : 0;
}

// sign_one dispatches a single FIPS 204 sign to the PQClean wrapper.
// Writes the signature to *sig and the length to *siglen. Returns true on
// success.
inline bool sign_one(int mode,
                     std::uint8_t* sig, std::size_t* siglen,
                     const std::uint8_t* msg, std::size_t mlen,
                     const std::uint8_t* sk) noexcept {
  switch (mode) {
    case 2: return lux::crypto::mldsa::sign_44(sig, siglen, msg, mlen, sk);
    case 3: return lux::crypto::mldsa::sign_65(sig, siglen, msg, mlen, sk);
    case 5: return lux::crypto::mldsa::sign_87(sig, siglen, msg, mlen, sk);
    default: return false;
  }
}

}  // namespace

// ---- verify_batch -------------------------------------------------------------

Status verify_batch(int mode,
                    std::size_t n,
                    const std::uint8_t* msgs,
                    std::size_t msg_width,
                    const std::size_t* msg_lens,
                    const std::uint8_t* sigs,
                    const std::uint8_t* pks,
                    std::uint8_t* results) {
  const std::size_t pk_size = pk_size_for_mode(mode);
  const std::size_t sig_size = sig_size_for_mode(mode);
  if (pk_size == 0 || sig_size == 0) return Status::InvalidArgument;

  if (n == 0) return Status::Ok;
  if (msgs == nullptr || sigs == nullptr || pks == nullptr || results == nullptr) {
    return Status::InvalidArgument;
  }

  // Per-element verify closure. Captures by-const-ref so each worker sees
  // the same view of the input tensors.
  auto worker = [=](std::size_t i) {
    const std::uint8_t* msg = msgs + i * msg_width;
    const std::size_t   mlen = msg_lens ? msg_lens[i] : msg_width;
    const std::uint8_t* sig = sigs + i * sig_size;
    const std::uint8_t* pk  = pks  + i * pk_size;
    results[i] = verify_one(mode, msg, mlen, sig, sig_size, pk);
  };

#if defined(__APPLE__)
  if constexpr (pick_dispatch_kind() == dispatch_kind::GCD) {
    // libdispatch's dispatch_apply runs an iteration on the global
    // concurrent queue at QOS_CLASS_USER_INITIATED. It scales to all
    // performance cores and joins before returning.
    static auto* fn = +[](void* ctx, std::size_t i) {
      auto& w = *static_cast<decltype(worker)*>(ctx);
      w(i);
    };
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &worker, fn);
    return Status::Ok;
  }
#endif

  // std::jthread fallback. Chunk the batch evenly across hardware_concurrency().
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned workers = (hw == 0 || hw > n) ? static_cast<unsigned>(n) : hw;
  if (workers <= 1) {
    for (std::size_t i = 0; i < n; ++i) worker(i);
    return Status::Ok;
  }
  std::vector<std::thread> pool;
  pool.reserve(workers);
  const std::size_t chunk = (n + workers - 1) / workers;
  for (unsigned w = 0; w < workers; ++w) {
    const std::size_t lo = w * chunk;
    if (lo >= n) break;
    const std::size_t hi = std::min(lo + chunk, n);
    pool.emplace_back([lo, hi, &worker]() {
      for (std::size_t i = lo; i < hi; ++i) worker(i);
    });
  }
  for (auto& t : pool) t.join();
  return Status::Ok;
}

// ---- sign_batch ---------------------------------------------------------------

Status sign_batch(int mode,
                  std::size_t n,
                  const std::uint8_t* msgs,
                  std::size_t msg_width,
                  const std::size_t* msg_lens,
                  const std::uint8_t* sks,
                  std::uint8_t* sigs,
                  std::size_t* sig_lens) {
  const std::size_t sk_size = sk_size_for_mode(mode);
  const std::size_t sig_size = sig_size_for_mode(mode);
  if (sk_size == 0 || sig_size == 0) return Status::InvalidArgument;

  if (n == 0) return Status::Ok;
  if (msgs == nullptr || sks == nullptr || sigs == nullptr) {
    return Status::InvalidArgument;
  }

  std::atomic<bool> any_failed{false};

  auto worker = [=, &any_failed](std::size_t i) {
    const std::uint8_t* msg = msgs + i * msg_width;
    const std::size_t   mlen = msg_lens ? msg_lens[i] : msg_width;
    const std::uint8_t* sk  = sks  + i * sk_size;
    std::uint8_t*       sig = sigs + i * sig_size;
    std::size_t         out_len = sig_size;
    if (!sign_one(mode, sig, &out_len, msg, mlen, sk)) {
      any_failed.store(true, std::memory_order_relaxed);
      return;
    }
    if (sig_lens) sig_lens[i] = out_len;
  };

#if defined(__APPLE__)
  if constexpr (pick_dispatch_kind() == dispatch_kind::GCD) {
    static auto* fn = +[](void* ctx, std::size_t i) {
      auto& w = *static_cast<decltype(worker)*>(ctx);
      w(i);
    };
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &worker, fn);
    return any_failed.load() ? Status::KernelError : Status::Ok;
  }
#endif

  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned workers = (hw == 0 || hw > n) ? static_cast<unsigned>(n) : hw;
  if (workers <= 1) {
    for (std::size_t i = 0; i < n; ++i) worker(i);
    return any_failed.load() ? Status::KernelError : Status::Ok;
  }
  std::vector<std::thread> pool;
  pool.reserve(workers);
  const std::size_t chunk = (n + workers - 1) / workers;
  for (unsigned w = 0; w < workers; ++w) {
    const std::size_t lo = w * chunk;
    if (lo >= n) break;
    const std::size_t hi = std::min(lo + chunk, n);
    pool.emplace_back([lo, hi, &worker]() {
      for (std::size_t i = lo; i < hi; ++i) worker(i);
    });
  }
  for (auto& t : pool) t.join();
  return any_failed.load() ? Status::KernelError : Status::Ok;
}

}  // namespace dilithium
}  // namespace lux

// =============================================================================
// C ABI: lux_dilithium_verify_batch / lux_dilithium_sign_batch
// =============================================================================
//
// These are the symbols lux-accel's lux_mldsa_verify_batch / lux_mldsa_sign_batch
// will resolve to once the lux-accel target adds a private dep on this
// translation unit. Until then they live in the gpu translation unit
// independently and can be unit-tested in isolation via the test in
// luxcpp/gpu/test/test_dilithium_host.cpp.
//
// The signatures are intentionally identical to the lux-accel C ABI so the
// future wire-in is a one-line dispatch.

extern "C" {

int lux_dilithium_host_verify_batch(int mode,
                                    std::size_t n,
                                    const std::uint8_t* msgs,
                                    std::size_t msg_width,
                                    const std::size_t* msg_lens,
                                    const std::uint8_t* sigs,
                                    const std::uint8_t* pks,
                                    std::uint8_t* results) {
  return static_cast<int>(
      lux::dilithium::verify_batch(mode, n, msgs, msg_width, msg_lens, sigs, pks, results));
}

int lux_dilithium_host_sign_batch(int mode,
                                  std::size_t n,
                                  const std::uint8_t* msgs,
                                  std::size_t msg_width,
                                  const std::size_t* msg_lens,
                                  const std::uint8_t* sks,
                                  std::uint8_t* sigs,
                                  std::size_t* sig_lens) {
  return static_cast<int>(
      lux::dilithium::sign_batch(mode, n, msgs, msg_width, msg_lens, sks, sigs, sig_lens));
}

}  // extern "C"
