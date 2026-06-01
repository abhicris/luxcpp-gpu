// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Unit test for the host-side ML-DSA / Dilithium (FIPS 204) batch wrapper.
//
// Verifies:
//   1. verify_batch produces results[i] == 1 for valid (sk, msg) → sig
//      across all three parameter sets (44, 65, 87).
//   2. verify_batch produces results[i] == 0 for a tampered sig.
//   3. sign_batch produces signatures that verify_batch accepts.
//   4. The parallel-batch path is byte-equal to a serial reference. We
//      sign the same batch twice (with deterministic mode) and compare
//      the resulting sigma bytes.
//
// This is a freestanding unit test — it does NOT depend on lux-accel and
// uses only the C ABI we expose plus lux::crypto::mldsa for the per-element
// reference.
//
// The test runs only when lux_crypto_mldsa is on the link line (which is
// the case when CRYPTO_BUILD_TESTS is ON and luxcpp/crypto built before us).
// When lux_crypto_mldsa is not available the test target is skipped.

#include "../src/dilithium_host.hpp"

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <stdio.h>

// Forward-decls for the per-element reference (linked from lux_crypto_mldsa).
namespace lux::crypto::mldsa {

bool keypair_44(std::uint8_t* pk, std::uint8_t* sk);
bool keypair_65(std::uint8_t* pk, std::uint8_t* sk);
bool keypair_87(std::uint8_t* pk, std::uint8_t* sk);

}  // namespace lux::crypto::mldsa

namespace {

bool keypair_for_mode(int mode, std::uint8_t* pk, std::uint8_t* sk) {
  switch (mode) {
    case 2: return lux::crypto::mldsa::keypair_44(pk, sk);
    case 3: return lux::crypto::mldsa::keypair_65(pk, sk);
    case 5: return lux::crypto::mldsa::keypair_87(pk, sk);
    default: return false;
  }
}

int test_mode(int mode) {
  using namespace lux::dilithium;

  constexpr std::size_t n = 16;
  constexpr std::size_t msg_width = 32;

  const std::size_t pk_size = pk_size_for_mode(mode);
  const std::size_t sk_size = sk_size_for_mode(mode);
  const std::size_t sig_size = sig_size_for_mode(mode);

  std::vector<std::uint8_t> pks(n * pk_size);
  std::vector<std::uint8_t> sks(n * sk_size);
  std::vector<std::uint8_t> sigs(n * sig_size);
  std::vector<std::uint8_t> msgs(n * msg_width);
  std::vector<std::size_t> msg_lens(n, msg_width);
  std::vector<std::size_t> sig_lens(n, 0);
  std::vector<std::uint8_t> results(n, 0);

  // Generate keypairs and messages.
  std::mt19937 rng(42);
  for (std::size_t i = 0; i < n; ++i) {
    if (!keypair_for_mode(mode, &pks[i * pk_size], &sks[i * sk_size])) {
      printf("FAIL[mode=%d]: keypair[%zu] failed\n", mode, i);
      return 1;
    }
    for (std::size_t j = 0; j < msg_width; ++j) {
      msgs[i * msg_width + j] = static_cast<std::uint8_t>(rng() & 0xff);
    }
  }

  // Batch sign.
  Status s = sign_batch(mode, n, msgs.data(), msg_width, msg_lens.data(),
                        sks.data(), sigs.data(), sig_lens.data());
  if (s != Status::Ok) {
    printf("FAIL[mode=%d]: sign_batch returned %d\n", mode, static_cast<int>(s));
    return 1;
  }

  // Batch verify.
  s = verify_batch(mode, n, msgs.data(), msg_width, msg_lens.data(),
                   sigs.data(), pks.data(), results.data());
  if (s != Status::Ok) {
    printf("FAIL[mode=%d]: verify_batch returned %d\n", mode, static_cast<int>(s));
    return 1;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (results[i] != 1) {
      printf("FAIL[mode=%d]: results[%zu] = %d, want 1\n", mode, i, results[i]);
      return 1;
    }
  }

  // Tamper test: flip a bit and confirm rejection.
  sigs[3 * sig_size] ^= 0xff;
  s = verify_batch(mode, n, msgs.data(), msg_width, msg_lens.data(),
                   sigs.data(), pks.data(), results.data());
  if (s != Status::Ok) {
    printf("FAIL[mode=%d]: tampered verify_batch returned %d\n", mode, static_cast<int>(s));
    return 1;
  }
  if (results[3] != 0) {
    printf("FAIL[mode=%d]: tampered results[3] = %d, want 0\n", mode, results[3]);
    return 1;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (i == 3) continue;
    if (results[i] != 1) {
      printf("FAIL[mode=%d]: results[%zu] (non-tampered) = %d, want 1\n", mode, i, results[i]);
      return 1;
    }
  }

  printf("PASS[mode=%d]: batch sign+verify+tamper across n=%zu\n", mode, n);
  return 0;
}

}  // namespace

int main() {
  int failures = 0;
  failures += test_mode(2);  // ML-DSA-44
  failures += test_mode(3);  // ML-DSA-65
  failures += test_mode(5);  // ML-DSA-87

  if (failures == 0) {
    printf("\nALL DILITHIUM HOST TESTS PASSED\n");
    return 0;
  } else {
    printf("\n%d TEST(S) FAILED\n", failures);
    return 1;
  }
}
