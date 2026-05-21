// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// Google-Benchmark suite: luxgpu (CPU + Metal) vs reference libs.
//
// Build (from luxcpp/gpu):
//   cmake -B build -DLUX_GPU_BUILD_BENCHMARKS=ON -DLUX_GPU_BUILD_GB_BENCH=ON \
//                  -DCMAKE_BUILD_TYPE=Release
//   cmake --build build
//
// Run:
//   ./build/benchmarks/bench_gb_main --benchmark_repetitions=10 \
//                                    --benchmark_report_aggregates_only=true \
//                                    --benchmark_format=console \
//                                    --benchmark_out=/tmp/bench-gb.json \
//                                    --benchmark_out_format=json
//
// Then render Markdown:
//   python3 benchmarks/gb_render_md.py /tmp/bench-gb.json > /tmp/bench-report.md
//
// Constraints:
//   - One file for the whole suite. The build cost is in the link step, not
//     compile, so splitting up doesn't help and would fragment the
//     command-line surface. Inline includes pay nothing at -O3.
//   - Args used: state.range(0) = N (batch size or work dimension).
//                state.range(1) = encoded backend tag (0=CPU,1=Metal,2=ref).
//   - Each Args triple covers (size, backend) so a single bench name
//     produces one row per backend in the comparison table.

#include "bench_gb_common.hpp"

#include <algorithm>
#include <array>
#include <vector>

using luxbench::fill_bytes;
using luxbench::fill_u64;
using luxbench::GpuHandle;
using luxbench::skip_unavail;

// =============================================================================
// Backend dispatch shim — the test argument `state.range(1)` selects backend.
// 0 = luxgpu CPU, 1 = luxgpu Metal, 2 = reference library.
// =============================================================================

enum BenchBackend {
    BB_LUX_CPU = 0,
    BB_LUX_METAL = 1,
    BB_REF = 2,
};

static const char* bb_name(int v) {
    switch (v) {
        case BB_LUX_CPU:   return "luxgpu_cpu";
        case BB_LUX_METAL: return "luxgpu_metal";
        case BB_REF:       return "reference";
        default:           return "unknown";
    }
}

// =============================================================================
// BLS12-381 — G1 add, G1 scalar mul. luxgpu vs blst-backed bls_*.
// =============================================================================
//
// Reference: libbls.a wraps blst via the IRTF bls12_381_* surface internally.
// We don't have a direct G1 add C entry-point, so we use bls_verify (which
// internally pairs and adds) and bls_sign for the scalar-mul reference, which
// gives an end-to-end signing operation as a proxy.
//
// luxgpu surface:
//   lux_bls12_381_add(gpu, a, b, out, count, is_g2)
//   lux_bls12_381_mul(gpu, points, scalars, out, count, is_g2)
//
// Sizing: a BLS12-381 G1 affine point is 96 bytes (x[48] || y[48]).
// Scalar: 32 bytes.

static constexpr std::size_t BLS_G1_BYTES = 96;
static constexpr std::size_t BLS_SCALAR_BYTES = 32;

static void BM_BLS12_381_G1_Add(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    std::vector<std::uint8_t> a(N * BLS_G1_BYTES);
    std::vector<std::uint8_t> b(N * BLS_G1_BYTES);
    std::vector<std::uint8_t> out(N * BLS_G1_BYTES);
    fill_bytes(a.data(), a.size(), 0xA0A0);
    fill_bytes(b.data(), b.size(), 0xB0B0);

    if (bb == BB_REF) {
        // No direct blst-via-bls C-ABI for G1 add. Mark as skipped; in the
        // Markdown render we will print N/A in the reference column for this
        // op. (Adding a direct blst hook would require a new C-ABI symbol;
        // out of scope — we don't want to modify crypto/.)
        skip_unavail(state, "no public C-ABI for bls12_381 G1 add (blst direct)");
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    for (auto _ : state) {
        LuxError e = lux_bls12_381_add(gh.gpu, a.data(), b.data(), out.data(),
                                       N, /*is_g2=*/false);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(out.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

static void BM_BLS12_381_G1_Mul(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    std::vector<std::uint8_t> pts(N * BLS_G1_BYTES);
    std::vector<std::uint8_t> scalars(N * BLS_SCALAR_BYTES);
    std::vector<std::uint8_t> out(N * BLS_G1_BYTES);
    fill_bytes(pts.data(), pts.size(), 0xC0C0);
    fill_bytes(scalars.data(), scalars.size(), 0xD0D0);

    if (bb == BB_REF) {
        // Reference proxy: bls_sign is sk -> sig over msg = sk * G + H(msg).
        // For scalar-mul-only timing we'd need bls_sk_to_pk which is exactly
        // sk * G_1 — one scalar mul per call. Use that as the per-op reference.
        std::vector<std::uint8_t> sk(32);
        std::vector<std::uint8_t> pk(48);
        fill_bytes(sk.data(), sk.size(), 0xCAFE);
        // bls_keygen converts raw seed -> sk in range.
        bls_keygen(sk.data(), sk.data());

        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                int rc = bls_sk_to_pk(sk.data(), pk.data());
                (void)rc;
                benchmark::DoNotOptimize(pk.data());
                // mutate sk to defeat optimization across loop iterations.
                sk[0] ^= 1;
            }
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    for (auto _ : state) {
        LuxError e = lux_bls12_381_mul(gh.gpu, pts.data(), scalars.data(),
                                       out.data(), N, /*is_g2=*/false);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(out.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// BN254 — G1 add, G1 scalar mul. luxgpu vs in-tree bn254_add/bn254_mul.
// luxgpu's BN254 surface takes raw 64-byte affine points.
// =============================================================================
//
// luxcpp/crypto bn254_add takes a packed 128-byte buffer (two 64-byte
// affine points) and writes a 64-byte affine point. bn254_mul takes 96
// bytes (one point + one 32-byte scalar) and writes 64 bytes.
// Reference is single-threaded CPU (EIP-196 spec).

static constexpr std::size_t BN254_POINT_BYTES = 64;
static constexpr std::size_t BN254_SCALAR_BYTES = 32;

static void BM_BN254_G1_Add(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    if (bb == BB_REF) {
        std::vector<std::uint8_t> in(N * 128);
        std::vector<std::uint8_t> out(N * 64);
        fill_bytes(in.data(), in.size(), 0x1234);

        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                bn254_add(in.data() + i * 128, out.data() + i * 64);
            }
            benchmark::DoNotOptimize(out.data());
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    std::vector<std::uint8_t> a(N * BN254_POINT_BYTES);
    std::vector<std::uint8_t> b(N * BN254_POINT_BYTES);
    std::vector<std::uint8_t> out(N * BN254_POINT_BYTES);
    fill_bytes(a.data(), a.size(), 0xA1B1);
    fill_bytes(b.data(), b.size(), 0xA2B2);

    for (auto _ : state) {
        LuxError e = lux_bn254_add(gh.gpu, a.data(), b.data(), out.data(),
                                   N, /*is_g2=*/false);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(out.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

static void BM_BN254_G1_Mul(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    if (bb == BB_REF) {
        std::vector<std::uint8_t> in(N * 96);
        std::vector<std::uint8_t> out(N * 64);
        fill_bytes(in.data(), in.size(), 0x5678);

        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                bn254_mul(in.data() + i * 96, out.data() + i * 64);
            }
            benchmark::DoNotOptimize(out.data());
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    std::vector<std::uint8_t> pts(N * BN254_POINT_BYTES);
    std::vector<std::uint8_t> scs(N * BN254_SCALAR_BYTES);
    std::vector<std::uint8_t> out(N * BN254_POINT_BYTES);
    fill_bytes(pts.data(), pts.size(), 0xBEEF);
    fill_bytes(scs.data(), scs.size(), 0xFADE);

    for (auto _ : state) {
        LuxError e = lux_bn254_mul(gh.gpu, pts.data(), scs.data(), out.data(),
                                   N, /*is_g2=*/false);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(out.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// BN254 MSM — luxgpu lux_msm vs naive scalar-mul-and-add reference.
// MSM has no direct CPU reference in libbn254; we synthesize one by chaining
// bn254_mul + bn254_add. This is intentionally suboptimal (real MSM uses
// Pippenger's bucket method) and overestimates the cost of "the CPU".
// =============================================================================

static void BM_BN254_MSM(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    if (bb == BB_REF) {
        // Naive: for each (p_i, s_i) compute m_i = s_i * p_i, then sum.
        std::vector<std::uint8_t> mul_in(96);
        std::vector<std::uint8_t> mul_out(N * 64);
        std::vector<std::uint8_t> pts(N * 64);
        std::vector<std::uint8_t> scs(N * 32);
        fill_bytes(pts.data(), pts.size(), 0x1010);
        fill_bytes(scs.data(), scs.size(), 0x2020);
        std::vector<std::uint8_t> add_in(128);
        std::vector<std::uint8_t> acc(64);

        for (auto _ : state) {
            // Scalar mul each point.
            for (std::size_t i = 0; i < N; ++i) {
                std::memcpy(mul_in.data(), pts.data() + i * 64, 64);
                std::memcpy(mul_in.data() + 64, scs.data() + i * 32, 32);
                bn254_mul(mul_in.data(), mul_out.data() + i * 64);
            }
            // Sum.
            std::memcpy(acc.data(), mul_out.data(), 64);
            for (std::size_t i = 1; i < N; ++i) {
                std::memcpy(add_in.data(), acc.data(), 64);
                std::memcpy(add_in.data() + 64, mul_out.data() + i * 64, 64);
                bn254_add(add_in.data(), acc.data());
            }
            benchmark::DoNotOptimize(acc.data());
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    std::vector<std::uint8_t> scalars(N * BN254_SCALAR_BYTES);
    std::vector<std::uint8_t> points(N * BN254_POINT_BYTES);
    std::vector<std::uint8_t> result(BN254_POINT_BYTES);
    fill_bytes(scalars.data(), scalars.size(), 0xACE1);
    fill_bytes(points.data(), points.size(), 0xACE2);

    for (auto _ : state) {
        LuxError e = lux_msm(gh.gpu, scalars.data(), points.data(),
                             result.data(), N, LUX_CURVE_BN254);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(result.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// Poseidon2 BN254 — luxgpu lux_gpu_poseidon2 (compression) vs reference
// poseidon_bn254 (general-input hash). The reference hashes 64 bytes (two
// limbs) so the timing is directly comparable as a 2-input compression.
// =============================================================================

static void BM_Poseidon2_BN254(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    if (bb == BB_REF) {
        std::vector<std::uint8_t> input(N * 64);
        std::array<std::uint8_t, 32> out{};
        fill_bytes(input.data(), input.size(), 0xC1A0);

        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                poseidon_bn254(input.data() + i * 64, 64, out.data());
            }
            benchmark::DoNotOptimize(out.data());
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    std::vector<LuxFr256> left(N);
    std::vector<LuxFr256> right(N);
    std::vector<LuxFr256> out(N);
    for (std::size_t i = 0; i < N; ++i) {
        fill_bytes(reinterpret_cast<std::uint8_t*>(left[i].limbs), 32, 0xAB ^ i);
        fill_bytes(reinterpret_cast<std::uint8_t*>(right[i].limbs), 32, 0xCD ^ i);
    }

    for (auto _ : state) {
        LuxError e = lux_gpu_poseidon2(gh.gpu, out.data(),
                                       left.data(), right.data(), N);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(out.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// Blake3 — single-input hash, fixed payload size derived from state.range(0).
// Reference: in-tree blake3() (which wraps the official C impl).
// =============================================================================

static void BM_Blake3(benchmark::State& state) {
    const std::size_t MSG_BYTES = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));
    constexpr std::size_t BATCH = 64;  // hashes per call

    std::vector<std::uint8_t> msg(BATCH * MSG_BYTES);
    std::array<std::uint8_t, 32 * 64> out{};
    fill_bytes(msg.data(), msg.size(), 0xBA1E);

    std::vector<const std::uint8_t*> ptrs(BATCH);
    std::vector<std::size_t> lens(BATCH);
    for (std::size_t i = 0; i < BATCH; ++i) {
        ptrs[i] = msg.data() + i * MSG_BYTES;
        lens[i] = MSG_BYTES;
    }

    if (bb == BB_REF) {
        for (auto _ : state) {
            blake3_batch(ptrs.data(), lens.data(), BATCH, out.data());
            benchmark::DoNotOptimize(out.data());
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(BATCH) * state.iterations());
        state.SetBytesProcessed(static_cast<std::int64_t>(BATCH * MSG_BYTES) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    for (auto _ : state) {
        LuxError e = lux_blake3_hash(gh.gpu, msg.data(), out.data(),
                                     lens.data(), BATCH);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(out.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(BATCH) * state.iterations());
    state.SetBytesProcessed(static_cast<std::int64_t>(BATCH * MSG_BYTES) * state.iterations());
}

// =============================================================================
// Keccak256 — batch hashing. state.range(0) = N inputs, fixed length = 64B.
// state.range(2) = msg length (we use Args({N, bb, msg_len}) when set;
// when state.range(2) is missing default to 64 bytes).
// =============================================================================

static void BM_Keccak256_Batch(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));
    // google-benchmark::State doesn't expose the number of args directly.
    // We always pass three args at registration (size, backend, msg_bytes);
    // when the third is absent the registration path encodes msg_bytes=64.
    // Reading state.range(2) is safe iff the registration provided three —
    // we do that unconditionally below in RegisterAll().
    const std::size_t MSG_BYTES = static_cast<std::size_t>(state.range(2));

    std::vector<std::uint8_t> msgs(N * MSG_BYTES);
    std::vector<std::uint8_t> outs(N * 32);
    fill_bytes(msgs.data(), msgs.size(), 0xCECC);

    std::vector<const std::uint8_t*> ptrs(N);
    std::vector<std::size_t> lens(N, MSG_BYTES);
    for (std::size_t i = 0; i < N; ++i) ptrs[i] = msgs.data() + i * MSG_BYTES;

    if (bb == BB_REF) {
        for (auto _ : state) {
            keccak256_batch(ptrs.data(), lens.data(), N, outs.data());
            benchmark::DoNotOptimize(outs.data());
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        state.SetBytesProcessed(static_cast<std::int64_t>(N * MSG_BYTES) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    for (auto _ : state) {
        LuxError e = lux_gpu_keccak256_batch(gh.gpu, msgs.data(), outs.data(),
                                             lens.data(), N);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(outs.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
    state.SetBytesProcessed(static_cast<std::int64_t>(N * MSG_BYTES) * state.iterations());
}

// =============================================================================
// secp256k1 ECDSA — ecrecover_batch (Ethereum precompile) vs in-tree
// secp256k1_recover (CPU reference).
// =============================================================================

static void BM_Secp256k1_Recover(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    // Build N inputs. We can't easily synthesize valid signatures here, but
    // both the reference and luxgpu paths execute the full math regardless
    // of validity (verify-bit is set in the output struct). For timing this
    // is what we want — same workload to both.
    std::vector<LuxEcrecoverInput> sigs(N);
    std::vector<LuxEcrecoverOutput> outs(N);
    fill_bytes(reinterpret_cast<std::uint8_t*>(sigs.data()),
               sigs.size() * sizeof(LuxEcrecoverInput), 0xEC0E);
    for (auto& s : sigs) {
        s.v = 0;
        s.r[0] &= 0x7F;
        s.s[0] &= 0x7F;
    }

    if (bb == BB_REF) {
        // Reference: serial secp256k1_recover on each input.
        std::vector<std::uint8_t> sig65(65);
        std::vector<std::uint8_t> pk64(64);

        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                std::memcpy(sig65.data(), sigs[i].r, 32);
                std::memcpy(sig65.data() + 32, sigs[i].s, 32);
                sig65[64] = sigs[i].v;
                int rc = secp256k1_recover(sigs[i].msg_hash, sig65.data(), pk64.data());
                (void)rc;
                benchmark::DoNotOptimize(pk64.data());
            }
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    for (auto _ : state) {
        LuxError e = lux_gpu_ecrecover_batch(gh.gpu, sigs.data(), outs.data(), N);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(outs.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// Ed25519 — batch verify. luxgpu lux_gpu_ed25519_verify_batch vs in-tree
// ed25519_verify (single-call loop).
//
// Setup: keygen N signing keys, sign N random 32-byte messages, then time the
// verify step. ed25519_keygen / sign use the in-tree reference (donna-based).
// =============================================================================

static void BM_Ed25519_Verify(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    std::vector<std::uint8_t> seeds(N * 32);
    std::vector<std::uint8_t> sks(N * 32);
    std::vector<std::uint8_t> pks(N * 32);
    std::vector<std::uint8_t> msgs(N * 32);
    std::vector<std::uint8_t> sigs(N * 64);
    std::vector<bool> ok(N);
    fill_bytes(seeds.data(), seeds.size(), 0xED25);
    fill_bytes(msgs.data(), msgs.size(), 0x4519);

    for (std::size_t i = 0; i < N; ++i) {
        ed25519_keygen(seeds.data() + i * 32, sks.data() + i * 32, pks.data() + i * 32);
        ed25519_sign(sks.data() + i * 32, msgs.data() + i * 32, 32, sigs.data() + i * 64);
    }

    if (bb == BB_REF) {
        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                int rc = ed25519_verify(pks.data() + i * 32,
                                        msgs.data() + i * 32, 32,
                                        sigs.data() + i * 64);
                benchmark::DoNotOptimize(rc);
            }
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    // Pointer arrays for the batch ABI.
    std::vector<const std::uint8_t*> pk_ptrs(N);
    std::vector<const std::uint8_t*> msg_ptrs(N);
    std::vector<const std::uint8_t*> sig_ptrs(N);
    for (std::size_t i = 0; i < N; ++i) {
        pk_ptrs[i]  = pks.data()  + i * 32;
        msg_ptrs[i] = msgs.data() + i * 32;
        sig_ptrs[i] = sigs.data() + i * 64;
    }
    std::vector<bool> raw_results(N);  // std::vector<bool> is bitpacked; we
    // need a real bool array because the C ABI takes bool*. Use uint8_t.
    std::vector<std::uint8_t> bres(N);

    for (auto _ : state) {
        // The C signature is bool*; we cast our uint8_t buffer. On
        // any sensible ABI sizeof(bool)==1 — and we assert it at compile time.
        static_assert(sizeof(bool) == 1, "bool size assumption");
        LuxError e = lux_gpu_ed25519_verify_batch(
            gh.gpu, pk_ptrs.data(), msg_ptrs.data(), sig_ptrs.data(),
            reinterpret_cast<bool*>(bres.data()), N);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(bres.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// MLDSA-65 (mode=3) — batch verify. Reference: mldsa_verify (in-tree CPU).
// =============================================================================
//
// Sizes (mode=3 / NIST level 3):
//   pk  = 1952 bytes
//   sk  = 4032 bytes
//   sig = 3309 bytes (variable up to ~3360 for ABI padding)

static constexpr int MLDSA_MODE = 3;
static constexpr std::size_t MLDSA_PK = 1952;
static constexpr std::size_t MLDSA_SK = 4032;
static constexpr std::size_t MLDSA_SIG_MAX = 3360;

static void BM_MLDSA65_Verify(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    std::vector<std::uint8_t> seeds(N * 32);
    std::vector<std::uint8_t> pks(N * MLDSA_PK);
    std::vector<std::uint8_t> sks(N * MLDSA_SK);
    std::vector<std::uint8_t> sigs(N * MLDSA_SIG_MAX);
    std::vector<std::size_t>  sig_lens(N);
    std::vector<std::uint8_t> msgs(N * 64);
    fill_bytes(seeds.data(), seeds.size(), 0xD5A0);
    fill_bytes(msgs.data(), msgs.size(), 0xD5A1);

    // Generate keys + signatures. mldsa_keygen / sign are slow (~ms each),
    // so we cap N at register-time via the Args() function below.
    for (std::size_t i = 0; i < N; ++i) {
        int rc = mldsa_keygen(MLDSA_MODE, seeds.data() + i * 32,
                              pks.data() + i * MLDSA_PK,
                              sks.data() + i * MLDSA_SK);
        if (rc != 0) {
            state.SkipWithError("mldsa_keygen failed");
            return;
        }
        sig_lens[i] = MLDSA_SIG_MAX;
        rc = mldsa_sign(MLDSA_MODE, sks.data() + i * MLDSA_SK,
                        msgs.data() + i * 64, 64,
                        sigs.data() + i * MLDSA_SIG_MAX, &sig_lens[i]);
        if (rc != 0) {
            state.SkipWithError("mldsa_sign failed");
            return;
        }
    }

    if (bb == BB_REF) {
        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                int rc = mldsa_verify(MLDSA_MODE, pks.data() + i * MLDSA_PK,
                                      msgs.data() + i * 64, 64,
                                      sigs.data() + i * MLDSA_SIG_MAX,
                                      sig_lens[i]);
                benchmark::DoNotOptimize(rc);
            }
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    std::vector<const std::uint8_t*> pk_ptrs(N), msg_ptrs(N), sig_ptrs(N);
    for (std::size_t i = 0; i < N; ++i) {
        pk_ptrs[i]  = pks.data()  + i * MLDSA_PK;
        msg_ptrs[i] = msgs.data() + i * 64;
        sig_ptrs[i] = sigs.data() + i * MLDSA_SIG_MAX;
    }
    std::vector<std::uint8_t> bres(N);

    for (auto _ : state) {
        LuxError e = lux_gpu_mldsa_verify_batch(
            gh.gpu, pk_ptrs.data(), msg_ptrs.data(), sig_ptrs.data(),
            reinterpret_cast<bool*>(bres.data()), N);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(bres.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// MLKEM-768 (mode=3) — batch decap. Reference: mlkem_decap.
// =============================================================================

static constexpr int MLKEM_MODE = 3;
static constexpr std::size_t MLKEM_PK = 1184;
static constexpr std::size_t MLKEM_SK = 2400;
static constexpr std::size_t MLKEM_CT = 1088;

static void BM_MLKEM768_Decap(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    std::vector<std::uint8_t> seeds(N * 32);
    std::vector<std::uint8_t> pks(N * MLKEM_PK);
    std::vector<std::uint8_t> sks(N * MLKEM_SK);
    std::vector<std::uint8_t> cts(N * MLKEM_CT);
    std::vector<std::uint8_t> sss(N * 32);
    fill_bytes(seeds.data(), seeds.size(), 0xCAFE);

    for (std::size_t i = 0; i < N; ++i) {
        int rc = mlkem_keygen(MLKEM_MODE, seeds.data() + i * 32,
                              pks.data() + i * MLKEM_PK,
                              sks.data() + i * MLKEM_SK);
        if (rc != 0) { state.SkipWithError("mlkem_keygen"); return; }
        rc = mlkem_encap(MLKEM_MODE, pks.data() + i * MLKEM_PK,
                         cts.data() + i * MLKEM_CT, sss.data() + i * 32);
        if (rc != 0) { state.SkipWithError("mlkem_encap"); return; }
    }

    if (bb == BB_REF) {
        std::vector<std::uint8_t> ss(32);
        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                int rc = mlkem_decap(MLKEM_MODE, sks.data() + i * MLKEM_SK,
                                     cts.data() + i * MLKEM_CT, ss.data());
                benchmark::DoNotOptimize(rc);
            }
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    std::vector<const std::uint8_t*> sk_ptrs(N), ct_ptrs(N);
    std::vector<std::uint8_t> out_storage(N * 32);
    std::vector<std::uint8_t*> ss_ptrs(N);
    for (std::size_t i = 0; i < N; ++i) {
        sk_ptrs[i] = sks.data() + i * MLKEM_SK;
        ct_ptrs[i] = cts.data() + i * MLKEM_CT;
        ss_ptrs[i] = out_storage.data() + i * 32;
    }

    for (auto _ : state) {
        LuxError e = lux_gpu_mlkem_decapsulate_batch(
            gh.gpu, sk_ptrs.data(), ct_ptrs.data(),
            ss_ptrs.data(), N);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(out_storage.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// SLH-DSA-128f (mode=1 for SHA2-128f or 2 for SHAKE-128s/f). We use mode=2.
// =============================================================================

static constexpr int SLHDSA_MODE = 2;
static constexpr std::size_t SLHDSA_PK = 32;
static constexpr std::size_t SLHDSA_SK = 64;
static constexpr std::size_t SLHDSA_SIG_MAX = 49856; // upper bound across modes

static void BM_SLHDSA128f_Verify(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    std::vector<std::uint8_t> seeds(N * 32);
    std::vector<std::uint8_t> pks(N * SLHDSA_PK);
    std::vector<std::uint8_t> sks(N * SLHDSA_SK);
    std::vector<std::uint8_t> sigs(N * SLHDSA_SIG_MAX);
    std::vector<std::size_t>  sig_lens(N);
    std::vector<std::uint8_t> msgs(N * 32);
    fill_bytes(seeds.data(), seeds.size(), 0x5040);
    fill_bytes(msgs.data(), msgs.size(), 0x5041);

    for (std::size_t i = 0; i < N; ++i) {
        int rc = slhdsa_keygen(SLHDSA_MODE, seeds.data() + i * 32,
                               pks.data() + i * SLHDSA_PK,
                               sks.data() + i * SLHDSA_SK);
        if (rc != 0) { state.SkipWithError("slhdsa_keygen"); return; }
        sig_lens[i] = SLHDSA_SIG_MAX;
        rc = slhdsa_sign(SLHDSA_MODE, sks.data() + i * SLHDSA_SK,
                         msgs.data() + i * 32, 32,
                         sigs.data() + i * SLHDSA_SIG_MAX, &sig_lens[i]);
        if (rc != 0) { state.SkipWithError("slhdsa_sign"); return; }
    }

    if (bb == BB_REF) {
        for (auto _ : state) {
            for (std::size_t i = 0; i < N; ++i) {
                int rc = slhdsa_verify(SLHDSA_MODE, pks.data() + i * SLHDSA_PK,
                                       msgs.data() + i * 32, 32,
                                       sigs.data() + i * SLHDSA_SIG_MAX,
                                       sig_lens[i]);
                benchmark::DoNotOptimize(rc);
            }
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    std::vector<const std::uint8_t*> pk_ptrs(N), msg_ptrs(N), sig_ptrs(N);
    for (std::size_t i = 0; i < N; ++i) {
        pk_ptrs[i]  = pks.data()  + i * SLHDSA_PK;
        msg_ptrs[i] = msgs.data() + i * 32;
        sig_ptrs[i] = sigs.data() + i * SLHDSA_SIG_MAX;
    }
    std::vector<std::uint8_t> bres(N);

    for (auto _ : state) {
        LuxError e = lux_gpu_slhdsa_verify_batch(
            gh.gpu, pk_ptrs.data(), msg_ptrs.data(), sig_ptrs.data(),
            reinterpret_cast<bool*>(bres.data()), N);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(bres.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// NTT Goldilocks — luxgpu lux_ntt_forward vs in-tree ntt_forward.
// Reference takes (coeffs, n, modulus, root). luxgpu's API doesn't expose
// a precomputed root — it derives one internally — so we have to provide
// it ourselves for the reference path.
//
// For the Goldilocks prime 2^64 - 2^32 + 1, the multiplicative order is
// 2^64 - 2^32, which is divisible by 2^32. A 2^32-th root of unity is
// 0xabd0a6e8aa3d8a0e (commonly used in plonky3 / starknet).
// =============================================================================

static constexpr std::uint64_t GOLDILOCKS = 0xFFFFFFFF00000001ULL;
static constexpr std::uint64_t GOLDILOCKS_ROOT = 0x185629DCDA58878CULL; // 2^32 root

static void BM_NTT_Goldilocks(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    std::vector<std::uint64_t> data(N);
    fill_u64(data.data(), N, GOLDILOCKS, 0xACE0);

    if (bb == BB_REF) {
        std::vector<std::uint64_t> work(N);
        for (auto _ : state) {
            std::memcpy(work.data(), data.data(), N * sizeof(std::uint64_t));
            int rc = ntt_forward(work.data(), N, GOLDILOCKS, GOLDILOCKS_ROOT);
            if (rc != 0) {
                state.SkipWithError("ntt_forward (ref) failed");
                return;
            }
            benchmark::DoNotOptimize(work.data());
        }
        state.SetLabel(bb_name(bb));
        state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
        return;
    }

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    std::vector<std::uint64_t> work(N);
    for (auto _ : state) {
        std::memcpy(work.data(), data.data(), N * sizeof(std::uint64_t));
        LuxError e = lux_ntt_forward(gh.gpu, work.data(), N, GOLDILOCKS);
        if (e == LUX_ERROR_NOT_SUPPORTED) {
            state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
            return;
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(work.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// TFHE Bootstrap — luxgpu lux_tfhe_bootstrap. No CPU reference in libcrypto/
// (OpenFHE binfhe ships separately in luxcpp/fhe). For the suite we record
// luxgpu-only timing; the reference column will show "ref-N/A" and we point
// readers to luxcpp/fhe/BENCHMARKS_CPU_binfhe.txt for the OpenFHE numbers.
//
// Parameters chosen to match the existing PBS bench (luxcpp/gpu/test/...):
//   n_lwe = 630, N = 1024, k = 1, l = 2, base_log = 8
// =============================================================================

static void BM_TFHE_Bootstrap(benchmark::State& state) {
    const std::size_t N = static_cast<std::size_t>(state.range(0));
    const int bb = static_cast<int>(state.range(1));

    if (bb == BB_REF) {
        skip_unavail(state, "TFHE PBS reference is in luxcpp/fhe (OpenFHE binfhe)");
        return;
    }

    constexpr std::uint32_t n_lwe = 630;
    constexpr std::uint32_t Npoly = 1024;
    constexpr std::uint32_t k = 1;
    constexpr std::uint32_t l = 2;
    constexpr std::uint32_t base_log = 8;
    constexpr std::uint64_t q = (1ULL << 32);

    LuxBackend lb = (bb == BB_LUX_METAL) ? LUX_BACKEND_METAL : LUX_BACKEND_CPU;
    GpuHandle gh(lb);
    if (!gh.ok) { skip_unavail(state, luxbench::backend_tag(lb)); return; }

    if (!lux_fhe_is_valid_pbs(n_lwe, Npoly, k, l, base_log, q)) {
        state.SkipWithError("invalid PBS params");
        return;
    }

    const std::size_t bsk_words = lux_fhe_bsk_words(n_lwe, Npoly, k, l);
    const std::size_t lwe_out_words = lux_fhe_lwe_out_words(Npoly, k);
    if (bsk_words == 0 || lwe_out_words == 0) {
        state.SkipWithError("zero buffer sizes");
        return;
    }

    std::vector<std::uint64_t> bsk(bsk_words);
    std::vector<std::uint64_t> test(Npoly);
    fill_u64(bsk.data(), bsk_words, q, 0xB00B);
    fill_u64(test.data(), Npoly, q, 0xB00C);

    std::vector<std::vector<std::uint64_t>> lwe_in(N, std::vector<std::uint64_t>(n_lwe + 1));
    std::vector<std::vector<std::uint64_t>> lwe_out(N, std::vector<std::uint64_t>(lwe_out_words));
    for (std::size_t i = 0; i < N; ++i) {
        fill_u64(lwe_in[i].data(), n_lwe + 1, q, 0xB0B0 ^ i);
    }

    for (auto _ : state) {
        for (std::size_t i = 0; i < N; ++i) {
            LuxError e = lux_tfhe_bootstrap(gh.gpu,
                lwe_in[i].data(), lwe_out[i].data(),
                bsk.data(), test.data(),
                n_lwe, Npoly, k, l, base_log, q);
            if (e == LUX_ERROR_NOT_SUPPORTED) {
                state.SkipWithError("LUX_ERROR_NOT_SUPPORTED");
                return;
            }
        }
        lux_gpu_sync(gh.gpu);
        benchmark::DoNotOptimize(lwe_out.data());
    }
    state.SetLabel(bb_name(bb));
    state.SetItemsProcessed(static_cast<std::int64_t>(N) * state.iterations());
}

// =============================================================================
// Registration. Args triples are (size, backend).
// =============================================================================

static void RegisterAll() {
    // Sizes per primitive — match the task spec.
    const int BACKENDS[] = {BB_LUX_CPU, BB_LUX_METAL, BB_REF};

    // EC: small batches because individual ops are dispatch-bound.
    for (int b : BACKENDS) {
        for (int sz : {64, 256, 1024}) {
            benchmark::RegisterBenchmark("BLS12_381_G1_Add", &BM_BLS12_381_G1_Add)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
            benchmark::RegisterBenchmark("BLS12_381_G1_Mul", &BM_BLS12_381_G1_Mul)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
            benchmark::RegisterBenchmark("BN254_G1_Add", &BM_BN254_G1_Add)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
            benchmark::RegisterBenchmark("BN254_G1_Mul", &BM_BN254_G1_Mul)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        }

        for (int sz : {64, 256, 4096}) {
            benchmark::RegisterBenchmark("BN254_MSM", &BM_BN254_MSM)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        }

        for (int sz : {64, 1024, 4096}) {
            benchmark::RegisterBenchmark("Poseidon2_BN254", &BM_Poseidon2_BN254)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        }

        // Blake3: arg(0) = message bytes per hash (BATCH fixed at 64).
        for (int sz : {64, 4096, 1 << 20}) {
            benchmark::RegisterBenchmark("Blake3", &BM_Blake3)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        }

        // Keccak256: arg(0)=N, arg(2)=msg_len. Three sweeps.
        benchmark::RegisterBenchmark("Keccak256", &BM_Keccak256_Batch)
            ->Args({64, b, 64})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        benchmark::RegisterBenchmark("Keccak256", &BM_Keccak256_Batch)
            ->Args({4096, b, 64})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        benchmark::RegisterBenchmark("Keccak256_1MB", &BM_Keccak256_Batch)
            ->Args({16, b, 1 << 20})->Unit(benchmark::kMillisecond)->Repetitions(5);

        // secp256k1
        for (int sz : {64, 256, 1024}) {
            benchmark::RegisterBenchmark("Secp256k1_Recover", &BM_Secp256k1_Recover)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        }

        // Ed25519
        for (int sz : {64, 256, 1024}) {
            benchmark::RegisterBenchmark("Ed25519_Verify", &BM_Ed25519_Verify)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        }

        // PQ — smaller batches because each verify is expensive.
        for (int sz : {16, 64, 256}) {
            benchmark::RegisterBenchmark("MLDSA65_Verify", &BM_MLDSA65_Verify)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(3);
            benchmark::RegisterBenchmark("MLKEM768_Decap", &BM_MLKEM768_Decap)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(3);
        }
        // SLH-DSA is much slower; smaller N.
        for (int sz : {4, 16}) {
            benchmark::RegisterBenchmark("SLHDSA128f_Verify", &BM_SLHDSA128f_Verify)
                ->Args({sz, b})->Unit(benchmark::kMillisecond)->Repetitions(3);
        }

        // NTT
        for (int sz : {64, 1024, 4096}) {
            benchmark::RegisterBenchmark("NTT_Goldilocks", &BM_NTT_Goldilocks)
                ->Args({sz, b})->Unit(benchmark::kMicrosecond)->Repetitions(5);
        }

        // TFHE PBS
        for (int sz : {64, 256, 1024}) {
            benchmark::RegisterBenchmark("TFHE_Bootstrap", &BM_TFHE_Bootstrap)
                ->Args({sz, b})->Unit(benchmark::kMillisecond)->Repetitions(3);
        }
    }
}

int main(int argc, char** argv) {
    RegisterAll();
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
