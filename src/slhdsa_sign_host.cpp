// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Canonical host-side SLH-DSA / Magnetar (FIPS 205) batch implementation.
//
// See slhdsa_sign_host.hpp for the architectural rationale.
//
// Implementation strategy:
//
//   Parallelize across the batch dimension. Each (sk_i, msg_i) → sig_i
//   is an independent SLH-DSA SignDeterministic invocation. The PQClean
//   reference (luxcpp/pqclean/crypto_sign/sphincs-*) is thread-safe per
//   call because every per-call buffer is on the stack — no shared state.
//
//   Dispatcher:
//     macOS  : libdispatch (dispatch_apply_f) at QOS_CLASS_USER_INITIATED.
//     Linux  : std::jthread pool sized at hardware_concurrency().
//
// On intra-signature parallelism:
//
//   This translation unit DOES NOT parallelize within a single signature.
//   The reference impl's WOTS+ chains and FORS trees are computed in
//   serial because the call graph runs through a flat PQClean function.
//   To exploit intra-signature parallelism we need a Metal/CUDA kernel
//   that lays out:
//
//     - 1 workgroup per FORS tree (k=33 for 192f)        × ~256 hashes
//     - 1 workgroup per WOTS+ chain (~67 per leaf)        × 16 hashes
//     - Hypertree layers serial (8 layers for 192f),
//       but within each layer 8 leaves can run in parallel
//
//   Expected speedup on Apple M1 Max GPU for a SINGLE 192f sign:
//     ~10x over CPU single-thread (limited by the 8 hypertree layers'
//     serial dependency chain).
//
//   That kernel is filed at luxcpp/crypto/slhdsa/gpu/{metal,cuda}/sign.{metal,cu}
//   and is tracked as a separate PR. This translation unit is the CPU
//   correctness oracle the kernel must agree with byte-for-byte.

#include "slhdsa_sign_host.hpp"

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

// Forward-declare the PQClean wrappers. At link time these resolve to
// luxcpp/crypto/slhdsa/cpp/slhdsa.cpp (lux_crypto_slhdsa target).
namespace lux::crypto::slhdsa {

bool sign_sha2_128f(std::uint8_t* sig, std::size_t* siglen,
                    const std::uint8_t* msg, std::size_t mlen,
                    const std::uint8_t* sk);
bool sign_sha2_192f(std::uint8_t* sig, std::size_t* siglen,
                    const std::uint8_t* msg, std::size_t mlen,
                    const std::uint8_t* sk);
bool sign_sha2_256f(std::uint8_t* sig, std::size_t* siglen,
                    const std::uint8_t* msg, std::size_t mlen,
                    const std::uint8_t* sk);
bool sign_shake_128f(std::uint8_t* sig, std::size_t* siglen,
                     const std::uint8_t* msg, std::size_t mlen,
                     const std::uint8_t* sk);
bool sign_shake_192f(std::uint8_t* sig, std::size_t* siglen,
                     const std::uint8_t* msg, std::size_t mlen,
                     const std::uint8_t* sk);
bool sign_shake_256f(std::uint8_t* sig, std::size_t* siglen,
                     const std::uint8_t* msg, std::size_t mlen,
                     const std::uint8_t* sk);

bool verify_sha2_128f(const std::uint8_t* sig, std::size_t siglen,
                      const std::uint8_t* msg, std::size_t mlen,
                      const std::uint8_t* pk);
bool verify_sha2_192f(const std::uint8_t* sig, std::size_t siglen,
                      const std::uint8_t* msg, std::size_t mlen,
                      const std::uint8_t* pk);
bool verify_sha2_256f(const std::uint8_t* sig, std::size_t siglen,
                      const std::uint8_t* msg, std::size_t mlen,
                      const std::uint8_t* pk);
bool verify_shake_128f(const std::uint8_t* sig, std::size_t siglen,
                       const std::uint8_t* msg, std::size_t mlen,
                       const std::uint8_t* pk);
bool verify_shake_192f(const std::uint8_t* sig, std::size_t siglen,
                       const std::uint8_t* msg, std::size_t mlen,
                       const std::uint8_t* pk);
bool verify_shake_256f(const std::uint8_t* sig, std::size_t siglen,
                       const std::uint8_t* msg, std::size_t mlen,
                       const std::uint8_t* pk);

}  // namespace lux::crypto::slhdsa

namespace lux {
namespace slhdsa {

namespace {

// sign_one dispatches a single SLH-DSA sign to the PQClean wrapper.
inline bool sign_one(int mode,
                     std::uint8_t* sig, std::size_t* siglen,
                     const std::uint8_t* msg, std::size_t mlen,
                     const std::uint8_t* sk) noexcept {
  switch (mode) {
    case 2:  return lux::crypto::slhdsa::sign_sha2_128f(sig, siglen, msg, mlen, sk);
    case 3:  return lux::crypto::slhdsa::sign_sha2_192f(sig, siglen, msg, mlen, sk);
    case 5:  return lux::crypto::slhdsa::sign_sha2_256f(sig, siglen, msg, mlen, sk);
    case 12: return lux::crypto::slhdsa::sign_shake_128f(sig, siglen, msg, mlen, sk);
    case 13: return lux::crypto::slhdsa::sign_shake_192f(sig, siglen, msg, mlen, sk);
    case 15: return lux::crypto::slhdsa::sign_shake_256f(sig, siglen, msg, mlen, sk);
    default: return false;
  }
}

// verify_one dispatches a single SLH-DSA verify to the PQClean wrapper.
inline std::uint8_t verify_one(int mode,
                               const std::uint8_t* msg, std::size_t mlen,
                               const std::uint8_t* sig, std::size_t siglen,
                               const std::uint8_t* pk) noexcept {
  bool ok = false;
  switch (mode) {
    case 2:  ok = lux::crypto::slhdsa::verify_sha2_128f(sig, siglen, msg, mlen, pk);  break;
    case 3:  ok = lux::crypto::slhdsa::verify_sha2_192f(sig, siglen, msg, mlen, pk);  break;
    case 5:  ok = lux::crypto::slhdsa::verify_sha2_256f(sig, siglen, msg, mlen, pk);  break;
    case 12: ok = lux::crypto::slhdsa::verify_shake_128f(sig, siglen, msg, mlen, pk); break;
    case 13: ok = lux::crypto::slhdsa::verify_shake_192f(sig, siglen, msg, mlen, pk); break;
    case 15: ok = lux::crypto::slhdsa::verify_shake_256f(sig, siglen, msg, mlen, pk); break;
    default: return 0;
  }
  return ok ? 1 : 0;
}

}  // namespace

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
    const std::uint8_t* msg  = msgs + i * msg_width;
    const std::size_t   mlen = msg_lens ? msg_lens[i] : msg_width;
    const std::uint8_t* sk   = sks  + i * sk_size;
    std::uint8_t*       sig  = sigs + i * sig_size;
    std::size_t         out_len = sig_size;
    if (!sign_one(mode, sig, &out_len, msg, mlen, sk)) {
      any_failed.store(true, std::memory_order_relaxed);
      return;
    }
    if (sig_lens) sig_lens[i] = out_len;
  };

#if defined(__APPLE__)
  static auto* fn = +[](void* ctx, std::size_t i) {
    auto& w = *static_cast<decltype(worker)*>(ctx);
    w(i);
  };
  dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   &worker, fn);
  return any_failed.load() ? Status::KernelError : Status::Ok;
#else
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
#endif
}

// ---- verify_batch -------------------------------------------------------------
//
// Same parallelism strategy as sign_batch — the per-element FIPS 205 Verify
// is independent across the batch dimension.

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

  auto worker = [=](std::size_t i) {
    const std::uint8_t* msg = msgs + i * msg_width;
    const std::size_t   mlen = msg_lens ? msg_lens[i] : msg_width;
    const std::uint8_t* sig = sigs + i * sig_size;
    const std::uint8_t* pk  = pks  + i * pk_size;
    results[i] = verify_one(mode, msg, mlen, sig, sig_size, pk);
  };

#if defined(__APPLE__)
  static auto* fn = +[](void* ctx, std::size_t i) {
    auto& w = *static_cast<decltype(worker)*>(ctx);
    w(i);
  };
  dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   &worker, fn);
  return Status::Ok;
#else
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
#endif
}

}  // namespace slhdsa
}  // namespace lux

// =============================================================================
// C ABI: lux_slhdsa_host_{sign,verify}_batch
// =============================================================================
//
// Identical wire to lux-accel's lux_slhdsa_{sign,verify}_batch. When lux-accel
// links against this translation unit, its c_api.cpp dispatches via a thin
// indirection that copies tensor buffers to host memory, calls these symbols,
// and copies results back. Until then this translation unit is independently
// usable and unit-tested in luxcpp/gpu/test/test_slhdsa_sign_host.cpp.

extern "C" {

int lux_slhdsa_host_sign_batch(int mode,
                               std::size_t n,
                               const std::uint8_t* msgs,
                               std::size_t msg_width,
                               const std::size_t* msg_lens,
                               const std::uint8_t* sks,
                               std::uint8_t* sigs,
                               std::size_t* sig_lens) {
  return static_cast<int>(
      lux::slhdsa::sign_batch(mode, n, msgs, msg_width, msg_lens, sks, sigs, sig_lens));
}

int lux_slhdsa_host_verify_batch(int mode,
                                 std::size_t n,
                                 const std::uint8_t* msgs,
                                 std::size_t msg_width,
                                 const std::size_t* msg_lens,
                                 const std::uint8_t* sigs,
                                 const std::uint8_t* pks,
                                 std::uint8_t* results) {
  return static_cast<int>(
      lux::slhdsa::verify_batch(mode, n, msgs, msg_width, msg_lens, sigs, pks, results));
}

}  // extern "C"
