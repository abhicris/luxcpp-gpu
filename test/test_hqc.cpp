// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: Apache-2.0
//
// HQC kernel tests.
//
// Verifies the lux_hqc_* public API:
//   1. Parameter query returns the NIST-fixed sizes.
//   2. Single keypair / encaps / decaps round-trip yields the same
//      shared secret on both sides.
//   3. Determinism: same seed produces byte-identical output.
//   4. Batch parallelism: a batch of N independent ops produces the
//      same per-slot outputs as N independent single-op invocations
//      (i.e. cross-slot TLS isolation works).
//   5. Implicit rejection: a flipped ciphertext byte yields a
//      different (but valid) shared secret on the decap side — the
//      handshake fails because the secrets don't match, not because
//      the op errored.
//
// All three parameter sets are exercised.

#include "lux/gpu/hqc.h"

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <random>

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) printf("  %-60s ", name)
#define PASS() do { printf("[PASS]\n"); tests_passed++; } while(0)
#define FAIL(msg) do { printf("[FAIL] %s\n", msg); tests_failed++; } while(0)
#define CHECK(cond, msg) do { if (cond) PASS(); else FAIL(msg); } while(0)

// Deterministic seed buffer used across the test cases. The PRNG is
// seeded with a known value so a failure is reproducible without
// having to scrape the actual seed bytes out of the test log.
static std::mt19937_64 g_rng(0xCAFEBABEDEADBEEFULL);

static void fill_random(uint8_t* buf, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        buf[i] = static_cast<uint8_t>(g_rng() & 0xFF);
    }
}

// =============================================================================
// Test 1 — Parameter query
// =============================================================================

static void test_params() {
    printf("\n=== HQC Parameters ===\n");

    LuxHQCParams p;

    TEST("lux_hqc_params(HQC-128)");
    LuxHQCError err = lux_hqc_params(LUX_HQC_128, &p);
    CHECK(err == LUX_HQC_OK
          && p.public_key_bytes == 2249
          && p.secret_key_bytes == 2305
          && p.ciphertext_bytes == 4433
          && p.shared_secret_bytes == 64
          && p.param_n == 17669
          && p.param_n1 == 46
          && p.param_n2 == 384
          && p.param_k == 16
          && p.param_delta == 15,
          "HQC-128 sizes mismatch");

    TEST("lux_hqc_params(HQC-192)");
    err = lux_hqc_params(LUX_HQC_192, &p);
    CHECK(err == LUX_HQC_OK
          && p.public_key_bytes == 4522
          && p.secret_key_bytes == 4586
          && p.ciphertext_bytes == 8978
          && p.shared_secret_bytes == 64
          && p.param_n == 35851
          && p.param_n1 == 56
          && p.param_n2 == 640
          && p.param_k == 24
          && p.param_delta == 16,
          "HQC-192 sizes mismatch");

    TEST("lux_hqc_params(HQC-256)");
    err = lux_hqc_params(LUX_HQC_256, &p);
    CHECK(err == LUX_HQC_OK
          && p.public_key_bytes == 7245
          && p.secret_key_bytes == 7317
          && p.ciphertext_bytes == 14421
          && p.shared_secret_bytes == 64
          && p.param_n == 57637
          && p.param_n1 == 90
          && p.param_n2 == 640
          && p.param_k == 32
          && p.param_delta == 29,
          "HQC-256 sizes mismatch");

    TEST("lux_hqc_params rejects invalid mode");
    err = lux_hqc_params(static_cast<LuxHQCMode>(99), &p);
    CHECK(err == LUX_HQC_ERROR_INVALID_MODE, "should reject mode 99");

    TEST("lux_hqc_params rejects nullptr");
    err = lux_hqc_params(LUX_HQC_128, nullptr);
    CHECK(err == LUX_HQC_ERROR_INVALID_ARG, "should reject nullptr out");
}

// =============================================================================
// Test 2 — Single round-trip per mode
// =============================================================================

static void test_round_trip(LuxHQCMode mode, const char* name) {
    printf("\n=== %s round-trip ===\n", name);

    LuxHQCParams p;
    LuxHQCError err = lux_hqc_params(mode, &p);
    if (err != LUX_HQC_OK) {
        printf("  params failed for %s\n", name);
        tests_failed++;
        return;
    }

    std::vector<uint8_t> seed_keygen(112);
    std::vector<uint8_t> seed_encaps(48);
    std::vector<uint8_t> pk(p.public_key_bytes);
    std::vector<uint8_t> sk(p.secret_key_bytes);
    std::vector<uint8_t> ct(p.ciphertext_bytes);
    std::vector<uint8_t> ss_enc(p.shared_secret_bytes);
    std::vector<uint8_t> ss_dec(p.shared_secret_bytes);

    fill_random(seed_keygen.data(), seed_keygen.size());
    fill_random(seed_encaps.data(), seed_encaps.size());

    TEST("keypair_batch(count=1)");
    err = lux_hqc_keypair_batch(mode, pk.data(), sk.data(), seed_keygen.data(), 1);
    CHECK(err == LUX_HQC_OK, "keypair returned error");

    TEST("encaps_batch(count=1)");
    err = lux_hqc_encaps_batch(mode, ct.data(), ss_enc.data(),
                               pk.data(), seed_encaps.data(), 1);
    CHECK(err == LUX_HQC_OK, "encaps returned error");

    TEST("decaps_batch(count=1)");
    err = lux_hqc_decaps_batch(mode, ss_dec.data(),
                               ct.data(), sk.data(), 1);
    CHECK(err == LUX_HQC_OK, "decaps returned error");

    TEST("shared secret round-trip");
    CHECK(std::memcmp(ss_enc.data(), ss_dec.data(), p.shared_secret_bytes) == 0,
          "enc/dec shared secret mismatch");
}

// =============================================================================
// Test 3 — Determinism (same seed -> same key/ct)
// =============================================================================

static void test_determinism(LuxHQCMode mode, const char* name) {
    printf("\n=== %s determinism ===\n", name);

    LuxHQCParams p;
    lux_hqc_params(mode, &p);

    std::vector<uint8_t> seed_kg(112);
    fill_random(seed_kg.data(), seed_kg.size());

    std::vector<uint8_t> pk1(p.public_key_bytes), pk2(p.public_key_bytes);
    std::vector<uint8_t> sk1(p.secret_key_bytes), sk2(p.secret_key_bytes);

    lux_hqc_keypair_batch(mode, pk1.data(), sk1.data(), seed_kg.data(), 1);
    lux_hqc_keypair_batch(mode, pk2.data(), sk2.data(), seed_kg.data(), 1);

    TEST("keypair determinism (same seed -> same pk)");
    CHECK(std::memcmp(pk1.data(), pk2.data(), p.public_key_bytes) == 0,
          "deterministic seed produced different pk");

    TEST("keypair determinism (same seed -> same sk)");
    CHECK(std::memcmp(sk1.data(), sk2.data(), p.secret_key_bytes) == 0,
          "deterministic seed produced different sk");

    // Encaps determinism — given the same pk and same encaps seed,
    // ciphertext must be byte-identical.
    std::vector<uint8_t> seed_enc(48);
    fill_random(seed_enc.data(), seed_enc.size());

    std::vector<uint8_t> ct1(p.ciphertext_bytes), ct2(p.ciphertext_bytes);
    std::vector<uint8_t> ss1(64), ss2(64);

    lux_hqc_encaps_batch(mode, ct1.data(), ss1.data(), pk1.data(), seed_enc.data(), 1);
    lux_hqc_encaps_batch(mode, ct2.data(), ss2.data(), pk1.data(), seed_enc.data(), 1);

    TEST("encaps determinism (same pk+seed -> same ct)");
    CHECK(std::memcmp(ct1.data(), ct2.data(), p.ciphertext_bytes) == 0,
          "deterministic encaps produced different ct");

    TEST("encaps determinism (same pk+seed -> same ss)");
    CHECK(std::memcmp(ss1.data(), ss2.data(), 64) == 0,
          "deterministic encaps produced different ss");
}

// =============================================================================
// Test 4 — Batch parity vs sequential single-op
// =============================================================================

static void test_batch_parity(LuxHQCMode mode, const char* name) {
    printf("\n=== %s batch parity ===\n", name);

    LuxHQCParams p;
    lux_hqc_params(mode, &p);

    const size_t N = 8;
    std::vector<uint8_t> seeds_kg(112 * N);
    std::vector<uint8_t> seeds_enc(48 * N);
    fill_random(seeds_kg.data(), seeds_kg.size());
    fill_random(seeds_enc.data(), seeds_enc.size());

    // Batch run.
    std::vector<uint8_t> batch_pks(p.public_key_bytes * N);
    std::vector<uint8_t> batch_sks(p.secret_key_bytes * N);
    std::vector<uint8_t> batch_cts(p.ciphertext_bytes * N);
    std::vector<uint8_t> batch_ss(64 * N);
    std::vector<uint8_t> batch_ss_dec(64 * N);

    lux_hqc_keypair_batch(mode, batch_pks.data(), batch_sks.data(),
                          seeds_kg.data(), N);
    lux_hqc_encaps_batch(mode, batch_cts.data(), batch_ss.data(),
                         batch_pks.data(), seeds_enc.data(), N);
    lux_hqc_decaps_batch(mode, batch_ss_dec.data(), batch_cts.data(),
                         batch_sks.data(), N);

    // Sequential ground-truth.
    std::vector<uint8_t> seq_pks(p.public_key_bytes * N);
    std::vector<uint8_t> seq_sks(p.secret_key_bytes * N);
    std::vector<uint8_t> seq_cts(p.ciphertext_bytes * N);
    std::vector<uint8_t> seq_ss(64 * N);

    for (size_t i = 0; i < N; ++i) {
        lux_hqc_keypair_batch(mode,
                              seq_pks.data() + i * p.public_key_bytes,
                              seq_sks.data() + i * p.secret_key_bytes,
                              seeds_kg.data() + i * 112,
                              1);
        lux_hqc_encaps_batch(mode,
                             seq_cts.data() + i * p.ciphertext_bytes,
                             seq_ss.data() + i * 64,
                             seq_pks.data() + i * p.public_key_bytes,
                             seeds_enc.data() + i * 48,
                             1);
    }

    TEST("batch keypair byte-equal to sequential");
    CHECK(std::memcmp(batch_pks.data(), seq_pks.data(),
                      p.public_key_bytes * N) == 0
          && std::memcmp(batch_sks.data(), seq_sks.data(),
                         p.secret_key_bytes * N) == 0,
          "batch keypair diverged from sequential");

    TEST("batch encaps byte-equal to sequential");
    CHECK(std::memcmp(batch_cts.data(), seq_cts.data(),
                      p.ciphertext_bytes * N) == 0
          && std::memcmp(batch_ss.data(), seq_ss.data(), 64 * N) == 0,
          "batch encaps diverged from sequential");

    TEST("batch decaps recovers all shared secrets");
    bool all_match = true;
    for (size_t i = 0; i < N; ++i) {
        if (std::memcmp(batch_ss.data() + i * 64,
                        batch_ss_dec.data() + i * 64, 64) != 0) {
            all_match = false;
            break;
        }
    }
    CHECK(all_match, "at least one decap mismatch");
}

// =============================================================================
// Test 5 — Implicit rejection on tampered ciphertext
// =============================================================================

static void test_implicit_rejection(LuxHQCMode mode, const char* name) {
    printf("\n=== %s implicit rejection ===\n", name);

    LuxHQCParams p;
    lux_hqc_params(mode, &p);

    std::vector<uint8_t> seed_kg(112), seed_enc(48);
    fill_random(seed_kg.data(), seed_kg.size());
    fill_random(seed_enc.data(), seed_enc.size());

    std::vector<uint8_t> pk(p.public_key_bytes), sk(p.secret_key_bytes);
    std::vector<uint8_t> ct(p.ciphertext_bytes), ss_enc(64), ss_dec(64), ss_dec_tampered(64);

    lux_hqc_keypair_batch(mode, pk.data(), sk.data(), seed_kg.data(), 1);
    lux_hqc_encaps_batch(mode, ct.data(), ss_enc.data(), pk.data(), seed_enc.data(), 1);

    // Decap clean -> should recover ss_enc.
    lux_hqc_decaps_batch(mode, ss_dec.data(), ct.data(), sk.data(), 1);

    // Flip a byte in the ciphertext.
    std::vector<uint8_t> ct_bad = ct;
    ct_bad[100] ^= 0x55;

    LuxHQCError err = lux_hqc_decaps_batch(mode, ss_dec_tampered.data(),
                                          ct_bad.data(), sk.data(), 1);

    TEST("decap of tampered ct returns OK (implicit reject)");
    CHECK(err == LUX_HQC_OK, "tampered decap should not error");

    TEST("decap of tampered ct yields different ss");
    CHECK(std::memcmp(ss_enc.data(), ss_dec_tampered.data(), 64) != 0,
          "tampered ct returned matching ss — implicit reject broken");

    TEST("decap of clean ct still matches encaps ss");
    CHECK(std::memcmp(ss_enc.data(), ss_dec.data(), 64) == 0,
          "clean decap diverged from encaps");
}

// =============================================================================
// Test 6 — Low-level kernels (gf2 polymul, RS decode, RM decode)
// =============================================================================

static void test_low_level_kernels() {
    printf("\n=== Low-level kernels ===\n");

    // GF(2)^N polymul — feed random a, b, run the kernel, verify it
    // returns LUX_HQC_OK and produces non-zero output.
    {
        LuxHQCParams p;
        lux_hqc_params(LUX_HQC_128, &p);
        std::vector<uint64_t> a(p.vec_n_size_64), b(p.vec_n_size_64), c(p.vec_n_size_64);
        for (size_t i = 0; i < p.vec_n_size_64; ++i) {
            a[i] = g_rng();
            b[i] = g_rng();
        }
        // Mask off bits above PARAM_N in the high word (the PQClean
        // contract: input vectors are PARAM_N bits, the trailing bits
        // of the final uint64 are zero).
        a[p.vec_n_size_64 - 1] &= 0x1F;  // RED_MASK for HQC-128
        b[p.vec_n_size_64 - 1] &= 0x1F;

        TEST("hqc_gf2_polymul(HQC-128) returns OK");
        LuxHQCError err = lux_hqc_gf2_polymul(LUX_HQC_128, c.data(), a.data(), b.data());
        CHECK(err == LUX_HQC_OK, "polymul errored");

        // Mathematical sanity: polymul(a, 0) == 0.
        std::vector<uint64_t> zero(p.vec_n_size_64, 0);
        TEST("hqc_gf2_polymul(a, 0) == 0");
        lux_hqc_gf2_polymul(LUX_HQC_128, c.data(), a.data(), zero.data());
        bool all_zero = true;
        for (auto x : c) if (x != 0) { all_zero = false; break; }
        CHECK(all_zero, "polymul(a,0) != 0");

        // Commutative: polymul(a, b) == polymul(b, a).
        std::vector<uint64_t> ab(p.vec_n_size_64), ba(p.vec_n_size_64);
        lux_hqc_gf2_polymul(LUX_HQC_128, ab.data(), a.data(), b.data());
        lux_hqc_gf2_polymul(LUX_HQC_128, ba.data(), b.data(), a.data());
        TEST("hqc_gf2_polymul commutativity");
        CHECK(std::memcmp(ab.data(), ba.data(), p.vec_n_size_64 * 8) == 0,
              "polymul not commutative");
    }

    // Reed-Solomon decode — encode an arbitrary codeword (zero is a
    // valid codeword since RS is linear), then decode and verify
    // recovery.
    {
        // PARAM_N1=46 for HQC-128, PARAM_K=16
        uint8_t cdw[46] = {0};
        uint8_t msg[16] = {0};
        TEST("hqc_reed_solomon_decode(zero codeword)");
        LuxHQCError err = lux_hqc_reed_solomon_decode(LUX_HQC_128, msg, cdw);
        bool all_zero = (err == LUX_HQC_OK);
        for (size_t i = 0; i < 16 && all_zero; ++i) {
            if (msg[i] != 0) all_zero = false;
        }
        CHECK(all_zero, "RS decode of zero codeword should yield zero message");
    }

    // Reed-Muller decode — same property: zero codeword -> zero message.
    {
        uint64_t cdw[276] = {0};  // VEC_N1N2_SIZE_64 for HQC-128
        uint8_t msg[46] = {0};
        TEST("hqc_reed_muller_decode(zero codeword)");
        LuxHQCError err = lux_hqc_reed_muller_decode(LUX_HQC_128, msg, cdw);
        bool all_zero = (err == LUX_HQC_OK);
        for (size_t i = 0; i < 46 && all_zero; ++i) {
            if (msg[i] != 0) all_zero = false;
        }
        CHECK(all_zero, "RM decode of zero codeword should yield zero message");
    }
}

// =============================================================================
// Test 7 — Argument validation
// =============================================================================

static void test_arg_validation() {
    printf("\n=== Argument validation ===\n");

    uint8_t buf[256] = {0};

    TEST("keypair_batch rejects nullptr pks");
    LuxHQCError err = lux_hqc_keypair_batch(LUX_HQC_128, nullptr, buf, buf, 1);
    CHECK(err == LUX_HQC_ERROR_INVALID_ARG, "should reject nullptr pks");

    TEST("encaps_batch rejects nullptr cts");
    err = lux_hqc_encaps_batch(LUX_HQC_128, nullptr, buf, buf, buf, 1);
    CHECK(err == LUX_HQC_ERROR_INVALID_ARG, "should reject nullptr cts");

    TEST("decaps_batch rejects nullptr sss");
    err = lux_hqc_decaps_batch(LUX_HQC_128, nullptr, buf, buf, 1);
    CHECK(err == LUX_HQC_ERROR_INVALID_ARG, "should reject nullptr sss");

    TEST("encaps_batch count=0 succeeds (no-op)");
    err = lux_hqc_encaps_batch(LUX_HQC_128, buf, buf, buf, buf, 0);
    CHECK(err == LUX_HQC_OK, "count=0 should be a no-op");

    TEST("gf2_polymul rejects aliasing output");
    uint64_t aliased[256] = {0};
    err = lux_hqc_gf2_polymul(LUX_HQC_128, aliased, aliased, aliased);
    CHECK(err == LUX_HQC_ERROR_INVALID_ARG, "should reject c==a");
}

// =============================================================================
// Main
// =============================================================================

int main() {
    printf("=========================================\n");
    printf("Lux GPU HQC Kernel Test Suite\n");
    printf("=========================================\n");

    test_params();
    test_arg_validation();
    test_low_level_kernels();

    test_round_trip(LUX_HQC_128, "HQC-128");
    test_round_trip(LUX_HQC_192, "HQC-192");
    test_round_trip(LUX_HQC_256, "HQC-256");

    test_determinism(LUX_HQC_128, "HQC-128");
    test_determinism(LUX_HQC_192, "HQC-192");
    test_determinism(LUX_HQC_256, "HQC-256");

    test_batch_parity(LUX_HQC_128, "HQC-128");
    test_batch_parity(LUX_HQC_192, "HQC-192");
    test_batch_parity(LUX_HQC_256, "HQC-256");

    test_implicit_rejection(LUX_HQC_128, "HQC-128");
    test_implicit_rejection(LUX_HQC_192, "HQC-192");
    test_implicit_rejection(LUX_HQC_256, "HQC-256");

    printf("\n=========================================\n");
    printf("Results: %d passed, %d failed\n", tests_passed, tests_failed);
    printf("=========================================\n");

    return tests_failed == 0 ? 0 : 1;
}
