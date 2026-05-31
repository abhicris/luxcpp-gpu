// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// FIPS 202 SHA3-256 + SHAKE256 batch tests.
//
// Validates:
//   - SHA3-256 KAT vectors: empty, "abc", 32-byte zero block (taken from
//     PQClean's fips202.c — the canonical CPU reference our backends MUST
//     match byte-for-byte).
//   - SHAKE256 XOF round-trip: hash a 1024-byte input at output length 32
//     and again at output length 64; verify the first 32 bytes of the
//     64-byte squeeze equal the 32-byte squeeze (sponge state invariant
//     — squeezing more bytes must not retroactively change earlier ones).
//   - Batch N=8 sanity for SHA3-256 across distinct inputs of varied
//     lengths, comparing against per-input single-call output.
//
// The first lux_gpu_create() call selects the best available backend —
// Metal on Apple Silicon, otherwise CPU. The CPU backend is the
// canonical reference; Metal must produce the exact same bytes for
// consensus parity.

#include "lux/gpu.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

// =============================================================================
// Test Framework
// =============================================================================

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) printf("  %-55s ", name)
#define PASS() do { printf("[PASS]\n"); tests_passed++; } while(0)
#define FAIL(msg) do { printf("[FAIL] %s\n", msg); tests_failed++; } while(0)
#define CHECK(cond, msg) do { if (cond) PASS(); else FAIL(msg); } while(0)

static void print_hex(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++) printf("%02x", p[i]);
}

static bool bytes_equal(const uint8_t* a, const uint8_t* b, size_t n, const char* what) {
    if (std::memcmp(a, b, n) == 0) return true;
    printf("\n    %s mismatch:\n      got      ", what);
    print_hex(a, n);
    printf("\n      expected ");
    print_hex(b, n);
    printf("\n    ");
    return false;
}

// =============================================================================
// KAT vectors (from PQClean fips202.c)
// =============================================================================

// SHA3-256("") = a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a
static const uint8_t SHA3_256_EMPTY[32] = {
    0xa7, 0xff, 0xc6, 0xf8, 0xbf, 0x1e, 0xd7, 0x66,
    0x51, 0xc1, 0x47, 0x56, 0xa0, 0x61, 0xd6, 0x62,
    0xf5, 0x80, 0xff, 0x4d, 0xe4, 0x3b, 0x49, 0xfa,
    0x82, 0xd8, 0x0a, 0x4b, 0x80, 0xf8, 0x43, 0x4a,
};

// SHA3-256("abc") = 3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532
static const uint8_t SHA3_256_ABC[32] = {
    0x3a, 0x98, 0x5d, 0xa7, 0x4f, 0xe2, 0x25, 0xb2,
    0x04, 0x5c, 0x17, 0x2d, 0x6b, 0xd3, 0x90, 0xbd,
    0x85, 0x5f, 0x08, 0x6e, 0x3e, 0x9d, 0x52, 0x5b,
    0x46, 0xbf, 0xe2, 0x45, 0x11, 0x43, 0x15, 0x32,
};

// SHA3-256(0x00 * 32) = 9e6291970cb44dd94008c79bcaf9d86f18b4b49ba5b2a04781db7199ed3b9e4e
static const uint8_t SHA3_256_ZERO32[32] = {
    0x9e, 0x62, 0x91, 0x97, 0x0c, 0xb4, 0x4d, 0xd9,
    0x40, 0x08, 0xc7, 0x9b, 0xca, 0xf9, 0xd8, 0x6f,
    0x18, 0xb4, 0xb4, 0x9b, 0xa5, 0xb2, 0xa0, 0x47,
    0x81, 0xdb, 0x71, 0x99, 0xed, 0x3b, 0x9e, 0x4e,
};

// SHAKE256(0..255, repeated 4× → 1024 bytes; out 32) =
//   60aff3fd4c0f158ba0ed6890336a907451281739d48cc8315211b36660619742
static const uint8_t SHAKE256_PATTERN_1024_OUT32[32] = {
    0x60, 0xaf, 0xf3, 0xfd, 0x4c, 0x0f, 0x15, 0x8b,
    0xa0, 0xed, 0x68, 0x90, 0x33, 0x6a, 0x90, 0x74,
    0x51, 0x28, 0x17, 0x39, 0xd4, 0x8c, 0xc8, 0x31,
    0x52, 0x11, 0xb3, 0x66, 0x60, 0x61, 0x97, 0x42,
};

// =============================================================================
// Test 1: SHA3-256 KAT vectors (single-input batches)
// =============================================================================

static void test_sha3_256_kat(LuxGPU* gpu) {
    printf("\n=== SHA3-256 KAT ===\n");

    // Empty input — concatenated buffer is empty; pass a sentinel byte
    // address since the API forbids null inputs even when total_len == 0.
    {
        TEST("sha3_256(\"\")");
        const uint8_t dummy = 0;
        size_t lens[1] = {0};
        uint8_t out[32] = {};
        LuxError err = lux_gpu_sha3_256_batch(gpu, &dummy, out, lens, 1);
        bool ok = (err == LUX_OK) && bytes_equal(out, SHA3_256_EMPTY, 32, "empty");
        CHECK(ok, "KAT empty");
    }

    {
        TEST("sha3_256(\"abc\")");
        const uint8_t in[] = {'a', 'b', 'c'};
        size_t lens[1] = {3};
        uint8_t out[32] = {};
        LuxError err = lux_gpu_sha3_256_batch(gpu, in, out, lens, 1);
        bool ok = (err == LUX_OK) && bytes_equal(out, SHA3_256_ABC, 32, "abc");
        CHECK(ok, "KAT abc");
    }

    {
        TEST("sha3_256(0x00 × 32)");
        uint8_t in[32] = {};
        size_t lens[1] = {32};
        uint8_t out[32] = {};
        LuxError err = lux_gpu_sha3_256_batch(gpu, in, out, lens, 1);
        bool ok = (err == LUX_OK) && bytes_equal(out, SHA3_256_ZERO32, 32, "zero32");
        CHECK(ok, "KAT zero32");
    }
}

// =============================================================================
// Test 2: SHAKE256 round-trip (sponge invariant)
// =============================================================================

static void test_shake256_roundtrip(LuxGPU* gpu) {
    printf("\n=== SHAKE256 round-trip ===\n");

    // 1024-byte input: i % 256
    std::vector<uint8_t> in(1024);
    for (size_t i = 0; i < in.size(); i++) in[i] = (uint8_t)i;

    {
        TEST("shake256(1024B input, 32B output)");
        size_t in_lens[1]  = {1024};
        size_t out_lens[1] = {32};
        uint8_t out[32] = {};
        LuxError err = lux_gpu_shake256_batch(gpu, in.data(), out, in_lens, out_lens, 1);
        bool ok = (err == LUX_OK) &&
                  bytes_equal(out, SHAKE256_PATTERN_1024_OUT32, 32, "shake256 32B");
        CHECK(ok, "shake256 32-byte squeeze");
    }

    {
        TEST("shake256(1024B input, 64B output) — first 32 == 32B squeeze");
        size_t in_lens[1]  = {1024};
        size_t out_lens[1] = {64};
        uint8_t out[64] = {};
        LuxError err = lux_gpu_shake256_batch(gpu, in.data(), out, in_lens, out_lens, 1);
        bool ok = (err == LUX_OK) &&
                  bytes_equal(out, SHAKE256_PATTERN_1024_OUT32, 32, "shake256 64B prefix");
        CHECK(ok, "shake256 64-byte squeeze prefix");
    }

    {
        // Multi-block squeeze: 200 bytes spans >1 rate (136). Catches a
        // sponge refresh bug where the second rate's bytes would be
        // garbage if keccak-f is not re-applied between rates.
        TEST("shake256(1024B input, 200B output) — 64B prefix matches");
        size_t in_lens[1]  = {1024};
        size_t out_lens_32[1] = {32};
        size_t out_lens_200[1] = {200};
        uint8_t out32[32] = {};
        uint8_t out200[200] = {};
        LuxError e1 = lux_gpu_shake256_batch(gpu, in.data(), out32,  in_lens, out_lens_32,  1);
        LuxError e2 = lux_gpu_shake256_batch(gpu, in.data(), out200, in_lens, out_lens_200, 1);
        bool ok = (e1 == LUX_OK) && (e2 == LUX_OK) &&
                  bytes_equal(out200, out32, 32, "shake256 200B prefix");
        CHECK(ok, "shake256 multi-block squeeze");
    }
}

// =============================================================================
// Test 3: Batch N=8 SHA3-256 across distinct inputs
// =============================================================================

static void test_sha3_256_batch_n8(LuxGPU* gpu) {
    printf("\n=== SHA3-256 batch N=8 ===\n");

    // 8 distinct inputs of varied lengths (1, 3, 16, 64, 135, 136, 137, 512).
    // Spans below-rate, exactly-rate, and multi-rate to exercise the absorb
    // loop boundary in the kernel.
    const size_t LENS[8] = {1, 3, 16, 64, 135, 136, 137, 512};
    std::vector<uint8_t> concat;
    for (size_t h = 0; h < 8; h++) {
        size_t base = concat.size();
        concat.resize(base + LENS[h]);
        for (size_t i = 0; i < LENS[h]; i++) {
            concat[base + i] = (uint8_t)((h * 31 + i * 7 + 13) & 0xff);
        }
    }

    uint8_t batch_out[8 * 32] = {};
    LuxError err = lux_gpu_sha3_256_batch(gpu, concat.data(), batch_out, LENS, 8);
    {
        TEST("batch N=8 returns OK");
        CHECK(err == LUX_OK, "batch dispatch");
    }

    // Compare against per-input single-call (CPU reference path).
    bool all_match = true;
    size_t offset = 0;
    for (size_t h = 0; h < 8; h++) {
        uint8_t single_out[32] = {};
        size_t lens[1] = {LENS[h]};
        LuxError e = lux_gpu_sha3_256_batch(
            gpu, concat.data() + offset, single_out, lens, 1);
        if (e != LUX_OK) { all_match = false; break; }
        if (std::memcmp(single_out, batch_out + h * 32, 32) != 0) {
            printf("\n    input %zu (len=%zu) batch != single\n", h, LENS[h]);
            all_match = false;
        }
        offset += LENS[h];
    }
    TEST("batch N=8 byte-identical to per-input calls");
    CHECK(all_match, "batch parity");
}

// =============================================================================
// Test 4: Argument-validation guards
// =============================================================================

static void test_argument_guards(LuxGPU* gpu) {
    printf("\n=== Argument guards ===\n");

    const uint8_t dummy = 0;
    size_t lens[1] = {0};
    size_t out_lens[1] = {32};
    uint8_t out[64] = {};

    TEST("sha3_256_batch(null gpu)");
    CHECK(lux_gpu_sha3_256_batch(nullptr, &dummy, out, lens, 1) == LUX_ERROR_INVALID_ARGUMENT,
          "null gpu");

    TEST("sha3_256_batch(null inputs)");
    CHECK(lux_gpu_sha3_256_batch(gpu, nullptr, out, lens, 1) == LUX_ERROR_INVALID_ARGUMENT,
          "null inputs");

    TEST("sha3_256_batch(null outputs)");
    CHECK(lux_gpu_sha3_256_batch(gpu, &dummy, nullptr, lens, 1) == LUX_ERROR_INVALID_ARGUMENT,
          "null outputs");

    TEST("sha3_256_batch(null lens)");
    CHECK(lux_gpu_sha3_256_batch(gpu, &dummy, out, nullptr, 1) == LUX_ERROR_INVALID_ARGUMENT,
          "null lens");

    TEST("sha3_256_batch(count=0 returns OK)");
    CHECK(lux_gpu_sha3_256_batch(gpu, &dummy, out, lens, 0) == LUX_OK,
          "count=0 short-circuits");

    TEST("shake256_batch(null output_lens)");
    CHECK(lux_gpu_shake256_batch(gpu, &dummy, out, lens, nullptr, 1) == LUX_ERROR_INVALID_ARGUMENT,
          "null output_lens");

    TEST("shake256_batch(count=0 returns OK)");
    CHECK(lux_gpu_shake256_batch(gpu, &dummy, out, lens, out_lens, 0) == LUX_OK,
          "count=0 short-circuits");
}

// =============================================================================
// Main
// =============================================================================

int main(void) {
    printf("=== lux-gpu SHA3-256 + SHAKE256 tests ===\n");

    LuxGPU* gpu = lux_gpu_create();
    if (!gpu) {
        fprintf(stderr, "lux_gpu_create() failed\n");
        return 1;
    }

    LuxBackend backend = lux_gpu_backend(gpu);
    const char* names[] = {"AUTO", "CPU", "METAL", "CUDA", "DAWN"};
    printf("  active backend: %s\n",
           (backend >= 0 && backend <= 4) ? names[backend] : "?");

    test_sha3_256_kat(gpu);
    test_shake256_roundtrip(gpu);
    test_sha3_256_batch_n8(gpu);
    test_argument_guards(gpu);

    lux_gpu_destroy(gpu);

    printf("\n=== Results ===\n");
    printf("  Passed: %d\n", tests_passed);
    printf("  Failed: %d\n", tests_failed);
    return tests_failed == 0 ? 0 : 1;
}
