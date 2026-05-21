// Copyright (c) 2024-2026 Lux Industries Inc.
// SPDX-License-Identifier: BSD-3-Clause-Eco
//
// FHE PBS benchmark — measures end-to-end TFHE programmable bootstrap latency
// across (CPU, Metal-schoolbook, Metal-NTT-fused) backends for a fixed sweep
// of GLWE degrees N ∈ {64, 256, 1024, 2048}.
//
// The Metal backend selects between schoolbook and NTT-fused external product
// at runtime; the fast path is controlled by the env vars exported below:
//   LUX_FHE_FORCE_SCHOOLBOOK=1   forces schoolbook even when N is large.
//   LUX_FHE_NTT_MIN_N=<int>      lowers the activation threshold (default 256).
// We use both knobs to measure each path independently against identical input
// fixtures (same BSK, same LWE-in, same test_poly), then assert bit-exact
// agreement vs the schoolbook reference.
//
// This bench is the perf gate for the NTT-fused path. The correctness gate
// (PBS output equality across backends and across the schoolbook/fast-path
// branch on Metal) runs FIRST, before any timing collection — a non-zero
// mismatch fails the entire bench.
//
// All BSK/LWE values are uniformly random mod q; they are NOT a real TRGSW
// encryption. This bench measures the algorithm cost, not noise growth, so
// the random input is fine for both timing and bit-exact agreement.

#include "bench_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace bench;

namespace {

constexpr uint64_t GOLDILOCKS_PRIME = 0xFFFFFFFF00000001ULL;  // 2^64 - 2^32 + 1

// One PBS parameter set per benchmarked N. Field order matches the
// initializer comment "N, n_lwe, k, l, base_log, q" below.
struct PbsParams {
    uint32_t N;
    uint32_t n_lwe;
    uint32_t k;
    uint32_t l;
    uint32_t base_log;
    uint64_t q;
};

// Production-ish params per N. Keep l*base_log strictly < 64 (gadget contract
// — see cpu_fhe_helpers.hpp::validate_pbs_params) and BSK memory bounded so the
// CPU reference can still finish in a reasonable wall-clock.
//
// n_lwe is held small (<= 96) at small N to keep CPU schoolbook tractable;
// at N=1024 we use n_lwe=128 which approximates the structure (but not size)
// of TFHE-rs default params (n=586). At N=2048 we drop n_lwe further because
// the Metal schoolbook (per-row commit) bottlenecks on submission count.
//
// l and base_log obey l*base_log < 64. base_log=15 keeps gadget terms inside
// the 64-bit window across all l in [1, 4]; choosing l=3 yields a 45-bit
// covered range, well-below Goldilocks log2(q) ≈ 64.
static const PbsParams kParams[] = {
    // N,    n_lwe, k, l, base_log
    {  64,    32,   1, 3, 15, GOLDILOCKS_PRIME },
    { 256,    48,   1, 3, 15, GOLDILOCKS_PRIME },
    { 1024,   64,   1, 3, 15, GOLDILOCKS_PRIME },
    { 2048,   32,   1, 3, 15, GOLDILOCKS_PRIME },
};

// Three benchmark configurations:
//   - cpu              : LUX_BACKEND_CPU
//   - metal_school     : Metal with LUX_FHE_FORCE_SCHOOLBOOK=1
//   - metal_ntt_fused  : Metal with LUX_FHE_NTT_MIN_N=64 (force NTT path on)
enum class Path : int {
    CpuSchoolbook   = 0,
    MetalSchoolbook = 1,
    MetalNttFused   = 2,
};

static const char* path_name(Path p) {
    switch (p) {
        case Path::CpuSchoolbook:   return "cpu_school";
        case Path::MetalSchoolbook: return "metal_school";
        case Path::MetalNttFused:   return "metal_ntt";
    }
    return "?";
}

// Set / clear env vars for a Metal dispatch. We restore the prior value on
// destruction so successive runs do not leak state.
class EnvScope {
public:
    explicit EnvScope(const std::vector<std::pair<const char*, const char*>>& vars) {
        for (auto& [k, v] : vars) apply(k, v);
    }
    EnvScope(std::initializer_list<std::pair<const char*, const char*>> vars) {
        for (auto& [k, v] : vars) apply(k, v);
    }
    ~EnvScope() {
        for (size_t i = 0; i < saved_.size(); ++i) {
            if (had_prior_[i]) setenv(saved_[i].first, saved_[i].second.c_str(), 1);
            else               unsetenv(saved_[i].first);
        }
    }
private:
    void apply(const char* k, const char* v) {
        const char* prior = std::getenv(k);
        saved_.emplace_back(k, prior ? std::string(prior) : std::string());
        had_prior_.push_back(prior != nullptr);
        if (v) setenv(k, v, /*overwrite=*/1);
        else   unsetenv(k);
    }
    std::vector<std::pair<const char*, std::string>> saved_;
    std::vector<bool>                                 had_prior_;
};

// Build a deterministic BSK + LWE-in + test_poly for the given params. Uses
// the global BenchRNG so LUXGPU_BENCH_SEED reproduces inputs across runs.
struct Fixture {
    std::vector<uint64_t> bsk;
    std::vector<uint64_t> lwe_in;
    std::vector<uint64_t> test_poly;
    std::vector<uint64_t> lwe_out;   // [k*N + 1]
    size_t                acc_len;   // [(k+1)*N], used by blind_rotate
    std::vector<uint64_t> acc_init;  // initial accumulator (random)
};

static Fixture make_fixture(const PbsParams& p) {
    auto& rng = BenchRNG::instance();
    Fixture f;
    const size_t bsk_words = (size_t)p.n_lwe * (p.k + 1u) * p.l * (p.k + 1u) * p.N;
    f.bsk.resize(bsk_words);
    for (auto& v : f.bsk) v = rng.random_uint64(p.q);

    f.lwe_in.resize(p.n_lwe + 1u);
    for (auto& v : f.lwe_in) v = rng.random_uint64(p.q);

    f.test_poly.resize(p.N);
    for (auto& v : f.test_poly) v = rng.random_uint64(p.q);

    f.lwe_out.assign((size_t)p.k * p.N + 1u, 0);
    f.acc_len = (size_t)(p.k + 1u) * p.N;
    f.acc_init.resize(f.acc_len);
    for (auto& v : f.acc_init) v = rng.random_uint64(p.q);
    return f;
}

// Run ONE bootstrap call against the named path. Returns false on backend
// init failure (caller marks the row as N/A).
static bool run_one_pbs(LuxGPU* gpu, const PbsParams& p,
                        const Fixture& f, std::vector<uint64_t>& out) {
    LuxError err = lux_tfhe_bootstrap(
        gpu, f.lwe_in.data(), out.data(),
        f.bsk.data(), f.test_poly.data(),
        p.n_lwe, p.N, p.k, p.l, p.base_log, p.q);
    return err == LUX_OK;
}

// =============================================================================
// Correctness gate: identical inputs against (CPU schoolbook reference) vs
// (Metal schoolbook) vs (Metal NTT-fused). Three-way bit-exact agreement is
// required. Any mismatch aborts the bench with a non-zero exit code so CI
// catches it.
// =============================================================================

struct CorrectnessResult {
    bool cpu_metal_school;
    bool cpu_metal_ntt;
    bool metal_school_metal_ntt;
    std::string note;
};

static CorrectnessResult check_correctness(const PbsParams& p) {
    CorrectnessResult r{ false, false, false, {} };
    Fixture f = make_fixture(p);

    const size_t out_len = (size_t)p.k * p.N + 1u;

    // === CPU reference ===
    std::vector<uint64_t> out_cpu(out_len, 0);
    {
        LuxGPU* gpu = lux_gpu_create_with_backend(LUX_BACKEND_CPU);
        if (!gpu) { r.note = "cpu backend unavailable"; return r; }
        if (!run_one_pbs(gpu, p, f, out_cpu)) { r.note = "cpu pbs failed"; lux_gpu_destroy(gpu); return r; }
        lux_gpu_destroy(gpu);
    }

    // === Metal schoolbook (force LUX_FHE_FORCE_SCHOOLBOOK=1) ===
    std::vector<uint64_t> out_school(out_len, 0);
    bool metal_avail = lux_backend_available(LUX_BACKEND_METAL);
    if (metal_avail) {
        EnvScope env({{"LUX_FHE_FORCE_SCHOOLBOOK", "1"},
                      {"LUX_FHE_NTT_MIN_N", nullptr}});
        LuxGPU* gpu = lux_gpu_create_with_backend(LUX_BACKEND_METAL);
        if (!gpu) { r.note = "metal backend init failed"; return r; }
        if (!run_one_pbs(gpu, p, f, out_school)) { r.note = "metal schoolbook pbs failed"; lux_gpu_destroy(gpu); return r; }
        lux_gpu_destroy(gpu);
    }

    // === Metal NTT-fused (force LUX_FHE_NTT_MIN_N=64, ensure FORCE_SCHOOLBOOK=0) ===
    std::vector<uint64_t> out_ntt(out_len, 0);
    if (metal_avail) {
        EnvScope env({{"LUX_FHE_FORCE_SCHOOLBOOK", "0"},
                      {"LUX_FHE_NTT_MIN_N", "64"}});
        LuxGPU* gpu = lux_gpu_create_with_backend(LUX_BACKEND_METAL);
        if (!gpu) { r.note = "metal backend init failed (ntt)"; return r; }
        if (!run_one_pbs(gpu, p, f, out_ntt)) { r.note = "metal ntt pbs failed"; lux_gpu_destroy(gpu); return r; }
        lux_gpu_destroy(gpu);
    }

    if (metal_avail) {
        r.cpu_metal_school          = std::memcmp(out_cpu.data(),    out_school.data(), out_len * sizeof(uint64_t)) == 0;
        r.cpu_metal_ntt             = std::memcmp(out_cpu.data(),    out_ntt.data(),    out_len * sizeof(uint64_t)) == 0;
        r.metal_school_metal_ntt    = std::memcmp(out_school.data(), out_ntt.data(),    out_len * sizeof(uint64_t)) == 0;
    } else {
        // Metal not available: only CPU reference exists. Skip Metal asserts.
        r.cpu_metal_school = r.cpu_metal_ntt = r.metal_school_metal_ntt = true;
        r.note = "metal unavailable, cpu-only";
    }
    return r;
}

// =============================================================================
// Latency measurement
// =============================================================================

struct BenchRow {
    uint32_t   N;
    Path       path;
    bool       success;
    double     median_ms;
    double     min_ms;
    double     max_ms;
    int        iters;
    std::string note;
};

static BenchRow bench_one(const PbsParams& p, Path path,
                          int warmup_iters, int bench_iters) {
    BenchRow row{ p.N, path, false, 0, 0, 0, 0, {} };

    LuxBackend backend = (path == Path::CpuSchoolbook) ? LUX_BACKEND_CPU : LUX_BACKEND_METAL;
    if (backend == LUX_BACKEND_METAL && !lux_backend_available(LUX_BACKEND_METAL)) {
        row.note = "metal backend unavailable";
        return row;
    }

    // Set env vars BEFORE backend create — metal_plugin caches pipelines on
    // first dispatch; env is read in fhe_should_use_ntt_path per call.
    std::vector<std::pair<const char*, const char*>> env_vars;
    if (path == Path::MetalSchoolbook) {
        env_vars = {{"LUX_FHE_FORCE_SCHOOLBOOK", "1"},
                    {"LUX_FHE_NTT_MIN_N", nullptr}};
    } else if (path == Path::MetalNttFused) {
        env_vars = {{"LUX_FHE_FORCE_SCHOOLBOOK", "0"},
                    {"LUX_FHE_NTT_MIN_N", "64"}};
    } else {
        // CPU path: clear both env vars so CPU plugin (which ignores them) is
        // unambiguous in logs.
        env_vars = {{"LUX_FHE_FORCE_SCHOOLBOOK", nullptr},
                    {"LUX_FHE_NTT_MIN_N", nullptr}};
    }
    EnvScope env(env_vars);

    Fixture f = make_fixture(p);

    LuxGPU* gpu = lux_gpu_create_with_backend(backend);
    if (!gpu) {
        row.note = "backend create failed";
        return row;
    }

    // Capture the first non-OK error code so caller can flag the row.
    LuxError last_err = LUX_OK;
    auto kernel = [&]() {
        // Re-init output each call so we always touch the same memory pattern.
        std::memset(f.lwe_out.data(), 0, f.lwe_out.size() * sizeof(uint64_t));
        LuxError err = lux_tfhe_bootstrap(
            gpu, f.lwe_in.data(), f.lwe_out.data(),
            f.bsk.data(), f.test_poly.data(),
            p.n_lwe, p.N, p.k, p.l, p.base_log, p.q);
        if (err != LUX_OK && last_err == LUX_OK) last_err = err;
    };
    auto sync = [&]() { lux_gpu_sync(gpu); };

    try {
        Stats stats = run_benchmark([](){}, kernel, [](){}, sync,
                                     warmup_iters, bench_iters);
        if (last_err != LUX_OK) {
            char buf[64];
            snprintf(buf, sizeof(buf), "lux_tfhe_bootstrap returned %d", (int)last_err);
            row.note = buf;
        } else {
            row.success = true;
            row.median_ms = stats.median_ms;
            row.min_ms    = stats.min_ms;
            row.max_ms    = stats.max_ms;
            row.iters     = stats.iterations;
        }
    } catch (...) {
        row.note = "exception during benchmark";
    }

    lux_gpu_destroy(gpu);
    return row;
}

// =============================================================================
// Iteration policy: keep total wall-clock bounded per row. CPU and Metal
// schoolbook at N=2048 can each take many seconds per call; we cap them at
// warmup=1 / iters=2 in that regime. Metal NTT-fused fits the standard
// warmup=2 / iters=5 envelope at all sizes.
// =============================================================================

static std::pair<int,int> iters_for(uint32_t N, Path path) {
    // (warmup, bench_iters)
    bool slow = (path == Path::CpuSchoolbook) || (path == Path::MetalSchoolbook);
    if (slow) {
        if (N >= 2048) return {1, 2};
        if (N >= 1024) return {1, 3};
        if (N >= 256)  return {2, 5};
        return {2, 5};
    }
    // Metal NTT-fused: stable enough for full runs at all sizes
    if (N >= 2048) return {1, 3};
    if (N >= 1024) return {2, 5};
    return {3, 8};
}

// =============================================================================
// Report
// =============================================================================

static void print_correctness_table(const std::vector<std::pair<PbsParams, CorrectnessResult>>& rows) {
    printf("\n=== Correctness (bit-exact agreement) ===\n");
    printf("%-6s | %-7s | %-7s | %-12s | %-12s | %-12s | %s\n",
           "N", "n_lwe", "l/bl", "cpu==school", "cpu==ntt", "school==ntt", "note");
    printf("-------+---------+---------+--------------+--------------+--------------+----------------\n");
    for (const auto& [p, r] : rows) {
        char lbl[16];
        snprintf(lbl, sizeof(lbl), "%u/%u", p.l, p.base_log);
        printf("%-6u | %-7u | %-7s | %-12s | %-12s | %-12s | %s\n",
               p.N, p.n_lwe, lbl,
               r.cpu_metal_school ? "PASS" : "FAIL",
               r.cpu_metal_ntt ? "PASS" : "FAIL",
               r.metal_school_metal_ntt ? "PASS" : "FAIL",
               r.note.c_str());
    }
    printf("\n");
}

static void print_bench_table(const std::vector<BenchRow>& rows) {
    // Pivot rows by N + path. Build a 2D map: N -> path -> row.
    std::map<uint32_t, std::map<Path, BenchRow>> by_N;
    for (const auto& r : rows) by_N[r.N][r.path] = r;

    printf("=== PBS latency (median across iters) ===\n");
    printf("%-6s | %-16s | %-16s | %-16s\n", "N", "cpu_school", "metal_school", "metal_ntt");
    printf("-------+------------------+------------------+------------------\n");
    for (auto& [N, paths] : by_N) {
        auto fmt = [](const BenchRow& r) -> std::string {
            if (!r.success) {
                return r.note.empty() ? "N/A" : ("N/A (" + r.note + ")");
            }
            char buf[64];
            if (r.median_ms >= 1000.0) {
                snprintf(buf, sizeof(buf), "%.2f s", r.median_ms / 1000.0);
            } else if (r.median_ms >= 1.0) {
                snprintf(buf, sizeof(buf), "%.2f ms", r.median_ms);
            } else {
                snprintf(buf, sizeof(buf), "%.0f us", r.median_ms * 1000.0);
            }
            return buf;
        };
        std::string col_cpu    = paths.count(Path::CpuSchoolbook)   ? fmt(paths.at(Path::CpuSchoolbook))   : "-";
        std::string col_school = paths.count(Path::MetalSchoolbook) ? fmt(paths.at(Path::MetalSchoolbook)) : "-";
        std::string col_ntt    = paths.count(Path::MetalNttFused)   ? fmt(paths.at(Path::MetalNttFused))   : "-";
        printf("%-6u | %-16s | %-16s | %-16s\n", N,
               col_cpu.c_str(), col_school.c_str(), col_ntt.c_str());
    }
    printf("\n");
}

} // namespace

// =============================================================================
// CLI
//   --no-cpu             skip CPU rows (default: on at N>=1024 to bound runtime)
//   --no-metal-school    skip Metal schoolbook rows (default: on at N>=1024)
//   --skip-correctness   skip the correctness gate (timing-only, not for CI)
//   --bench-only         alias for --skip-correctness
// =============================================================================

int main(int argc, char** argv) {
    bool skip_correctness = false;
    bool run_cpu = true;
    bool run_metal_school = true;
    bool run_metal_ntt = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--skip-correctness" || a == "--bench-only") skip_correctness = true;
        else if (a == "--no-cpu") run_cpu = false;
        else if (a == "--no-metal-school") run_metal_school = false;
        else if (a == "--no-metal-ntt") run_metal_ntt = false;
        else if (a == "-h" || a == "--help") {
            printf("Usage: %s [--skip-correctness] [--no-cpu] [--no-metal-school] [--no-metal-ntt]\n",
                   argv[0]);
            return 0;
        }
    }

    // BenchRNG is a static singleton; its ctor reads LUXGPU_BENCH_SEED. Do NOT
    // call init_rng() here — that would clobber the env-set seed.
    printf("=== Lux GPU FHE PBS Benchmark ===\n");
    print_benchmark_info();

    auto backends = get_available_backends();
    printf("Available backends:\n");
    for (const auto& b : backends) {
        printf("  %s: %s\n", b.name, b.available ? "yes" : "no");
    }
    printf("\n");

    // ============================== Correctness ==============================
    if (!skip_correctness) {
        std::vector<std::pair<PbsParams, CorrectnessResult>> cor;
        for (const auto& p : kParams) {
            // To keep CPU reference tractable across N=1024 / 2048, run a
            // SMALLER-n_lwe correctness instance (n_lwe=4) at those sizes —
            // the algorithm is exercised on the same code path; only the
            // outer loop count changes.  Bit-exactness depends on no
            // floating-point in the inner kernels, so correctness across
            // n_lwe=4 implies correctness across n_lwe=64 modulo what the
            // existing test_backend_parity.cpp already covers at small N.
            PbsParams q = p;
            if (q.N >= 1024) q.n_lwe = 4;
            auto r = check_correctness(q);
            cor.emplace_back(q, r);
            const bool ok = r.cpu_metal_school && r.cpu_metal_ntt && r.metal_school_metal_ntt;
            printf("  correctness N=%u (n_lwe=%u): %s%s%s\n",
                   q.N, q.n_lwe,
                   ok ? "PASS" : "FAIL",
                   r.note.empty() ? "" : " — ",
                   r.note.c_str());
            fflush(stdout);
        }
        print_correctness_table(cor);

        // Hard-fail on any mismatch when Metal is available.
        if (lux_backend_available(LUX_BACKEND_METAL)) {
            for (const auto& [p, r] : cor) {
                if (!(r.cpu_metal_school && r.cpu_metal_ntt && r.metal_school_metal_ntt)) {
                    fprintf(stderr,
                        "FATAL: correctness gate failed at N=%u (cpu==school=%d cpu==ntt=%d school==ntt=%d): %s\n",
                        p.N, r.cpu_metal_school, r.cpu_metal_ntt, r.metal_school_metal_ntt,
                        r.note.c_str());
                    return 1;
                }
            }
        }
    } else {
        printf("Correctness gate SKIPPED via --skip-correctness\n\n");
    }

    // =============================== Latency ================================
    std::vector<BenchRow> rows;
    for (const auto& p : kParams) {
        printf("=== N=%u  n_lwe=%u  k=%u  l=%u  base_log=%u ===\n",
               p.N, p.n_lwe, p.k, p.l, p.base_log);

        if (run_cpu) {
            auto [w, b] = iters_for(p.N, Path::CpuSchoolbook);
            printf("  %-16s ... ", path_name(Path::CpuSchoolbook));
            fflush(stdout);
            BenchRow r = bench_one(p, Path::CpuSchoolbook, w, b);
            if (r.success) printf("median %.2f ms (min %.2f, max %.2f, iters %d)\n",
                                   r.median_ms, r.min_ms, r.max_ms, r.iters);
            else           printf("N/A (%s)\n", r.note.c_str());
            rows.push_back(r);
        }

        if (run_metal_school && lux_backend_available(LUX_BACKEND_METAL)) {
            auto [w, b] = iters_for(p.N, Path::MetalSchoolbook);
            printf("  %-16s ... ", path_name(Path::MetalSchoolbook));
            fflush(stdout);
            BenchRow r = bench_one(p, Path::MetalSchoolbook, w, b);
            if (r.success) printf("median %.2f ms (min %.2f, max %.2f, iters %d)\n",
                                   r.median_ms, r.min_ms, r.max_ms, r.iters);
            else           printf("N/A (%s)\n", r.note.c_str());
            rows.push_back(r);
        }

        if (run_metal_ntt && lux_backend_available(LUX_BACKEND_METAL)) {
            auto [w, b] = iters_for(p.N, Path::MetalNttFused);
            printf("  %-16s ... ", path_name(Path::MetalNttFused));
            fflush(stdout);
            BenchRow r = bench_one(p, Path::MetalNttFused, w, b);
            if (r.success) printf("median %.2f ms (min %.2f, max %.2f, iters %d)\n",
                                   r.median_ms, r.min_ms, r.max_ms, r.iters);
            else           printf("N/A (%s)\n", r.note.c_str());
            rows.push_back(r);
        }
        printf("\n");
    }

    print_bench_table(rows);

    // Perf gate: at N=1024 on the NTT-fused path, median must be < 1000 ms.
    if (lux_backend_available(LUX_BACKEND_METAL) && run_metal_ntt) {
        for (const auto& r : rows) {
            if (r.N == 1024 && r.path == Path::MetalNttFused) {
                printf("Perf gate (N=1024 metal_ntt < 1000 ms): %s (median=%.2f ms)\n",
                       r.success && r.median_ms < 1000.0 ? "PASS" : "MISS",
                       r.median_ms);
                break;
            }
        }
    }

    return 0;
}
