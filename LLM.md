# Lux GPU - C++ Backend Library

Plugin-based GPU acceleration for blockchain + ML workloads. CPU is the
canonical reference; Metal / CUDA / WebGPU plugins must be byte-equal.

## Structure

```
luxcpp/gpu/
├── include/lux/gpu.h           # C API (stable, 132 public symbols)
├── include/lux/gpu/
│   ├── backend_plugin.h         # ABI v5 vtbl contract
│   ├── crypto.h                 # Point / scalar struct sizes
│   └── kernel_loader.h          # Stub: kernel binary cache
├── src/
│   ├── gpu_core.cpp             # Dispatcher: vtbl → backend op
│   ├── cpu_backend.cpp          # CPU reference (always available)
│   ├── cpu_fhe_helpers.hpp      # Canonical FHE — CPU/CUDA/WGSL share
│   ├── bn254_field.hpp          # BN254 G1/Fr Montgomery arithmetic
│   ├── bls12_381_field.hpp      # BLS12-381 G1/Fr Montgomery arithmetic
│   ├── bls12_381_host.{hpp,cpp} # BLS12-381 host pack/unpack
│   ├── plugin_loader.hpp        # dlopen + validate + version-gate
│   ├── threshold_ops.hpp        # Ringtail/FROST/CGGMP21 stateless wrap
│   ├── zk_ops.cpp               # Poseidon2 / merkle / nullifier
│   └── kernel_loader.cpp        # Stub
├── test/                        # 18 ctest targets, 600+ assertions
└── CMakeLists.txt
```

## Architecture (2026 Q2 consolidation)

- **5-agent consolidation deleted ~71k LOC of duplicate kernels.** Each
  primitive now has exactly one canonical implementation in
  `cpu_fhe_helpers.hpp` / `bn254_field.hpp` / `bls12_381_field.hpp`; the
  Metal/CUDA/WGSL backends wrap those rather than duplicating.
- **Plugin ABI v8** (header `LUX_GPU_BACKEND_ABI_VERSION`). v3 added a
  `vtbl_size` cookie so an older core refuses a plugin with a longer
  vtbl; v4 made `close_handle` idempotent; v5 gated `set_backend` to
  refuse swapping while tensors against the old backend are still live
  (no UAF); v6 added op_bn254_pairing + op_modexp with CPU fallback;
  v7 added the EIP-2537 BLS12-381 surface, EIP-4844 KZG, and CLOB
  DEX matcher; v8 added the FIPS 202 SHA3-256 + SHAKE256 XOF
  primitives (op_sha3_256_hash, op_shake256_hash) at public surface
  v0.4 — distinct from the Ethereum keccak256 already at v0.3
  (different padding domain separator: 0x06/0x1F vs 0x01). Used by
  multichain-cpp MERKLE_SHA3 walks and p3q transcript hashing. The
  loader validates `abi_version`, `vtbl_size`, and every critical-
  slot pointer before dispatching.
- **Canonical FHE**: `cpu_fhe_helpers.hpp` exposes
  `lux::fhe::run_tfhe_bootstrap` / `run_tfhe_keyswitch` /
  `run_blind_rotate`. CPU/CUDA/WebGPU all call the same reference for
  parity; Metal NTT-fused PBS (40–80× speedup) is a wrapper around the
  same gadget math.
- **Threshold ceremony**: `lux_gpu_ringtail_partial_sign_batch`,
  `lux_gpu_frost_partial_verify_batch`,
  `lux_gpu_cggmp21_partial_sign_batch` are stateless batch wrappers —
  zero per-call ceremony state lives in the backend.
- **BN254 / BLS12-381 buffer ABI**: G1Projective254 = 96 B (3×Fr256);
  G1Projective381 = 144 B (3×Fp384); G2Projective381 = 288 B. MSM /
  add / mul / kzg_commit write exactly `sizeof(G1Projective<curve>)` to
  the result pointer. See `<lux/gpu/crypto.h>`.

## Test suite (18 ctest targets, 100% green)

| Target | Coverage |
|--------|----------|
| `test_gpu_core` | 47 core dispatch + tensor lifetime |
| `test_backend_parity` | 74 cpu↔plugin byte-equal checks |
| `test_msm_parity` | 212 random MSM cpu↔plugin |
| `test_round_trips` | 77 commit/open/verify round-trips |
| `test_coverage_complete` / `test_coverage_gaps` | API surface coverage |
| `test_threshold_roundtrip` | ringtail/frost/cggmp21 ceremonies |
| `test_plugin_loader` | adversarial plugin loads (bad ABI, null slot…) |
| `test_fhe` / `test_fhe_ntt_parity` / `test_ntt` | FHE PBS + NTT |
| `test_tensor` / `test_buffer` / `test_all` | end-to-end |

## Backend plugins (private moat)

Metal, CUDA, and WebGPU plugin source + .metal/.cu/.wgsl shaders live in
**`lux-private/gpu-kernels`** — not in this repo. When this CMake sees a
sibling checkout of that repo at the default location
(`../../lux-private/gpu-kernels`), it builds the plugins as subprojects
of this tree. Override with `-DKERNELS_DIR=...`.

```
lux-private/gpu-kernels/
├── backends/
│   ├── metal/    → libluxgpu_backend_metal.dylib
│   ├── webgpu/   → libluxgpu_backend_webgpu.{dylib,so}
│   └── cuda/     → libluxgpu_backend_cuda.so
└── kernels/      # SOURCE OF TRUTH for shaders:
    ├── crypto/<prim>/{metal,cuda,wgsl,plugin}/   # bls, bn254, kzg, …
    ├── aivm/{metal,cuda,wgsl}/
    ├── fhe/{metal,cuda,wgsl}/
    ├── cevm/{metal,wgsl}/ + cevm/quasar/{metal,wgsl}/
    ├── dex/{metal,wgsl}/
    ├── mpcvm/{metal,wgsl}/ + bridgevm/, platformvm/, xvm/, lattice/, gpu/, steel/
    └── common/
```

The `backends/{metal,webgpu}` plugin CMakeLists stage shaders into a
flat-by-domain layout under `${BINARY_DIR}/<backend>_backend/shaders/`
at configure time, preserving the legacy `crypto/foo.metal`,
`fhe/foo.metal`, `aivm/foo.metal` relpath convention that
`backends/metal/src/plugin.mm` and `backends/webgpu/src/plugin.cpp`
load by. (Phase 3 normalizes to `crypto/<prim>/foo.metal`.)

Public history: `luxcpp/metal` and `luxcpp/webgpu` are **archived**
since 2026-05-28; their commit history was merged into
`lux-private/gpu-kernels` via `git filter-repo --to-subdirectory-filter`
+ `--allow-unrelated-histories` so every SHA is preserved.

## Building

```bash
# Public-only (CPU backend + ABI tests):
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build

# Full: also build Metal + WebGPU plugins from sibling lux-private:
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DLUX_GPU_METAL_BACKEND=ON -DLUX_GPU_DAWN_BACKEND=ON
cmake --build build -j$(nproc)
# → build/metal_backend/libluxgpu_backend_metal.dylib
# → build/webgpu_backend/libluxgpu_backend_webgpu.{dylib,so}
```

## Environment

- `LUX_GPU_BACKEND` — force `metal` / `cuda` / `webgpu` / `cpu`
- `LUX_GPU_BACKEND_PATH` — extra plugin search dirs (`:` separated)
- `LUX_METAL_KERNEL_PATH` / `LUX_WGSL_KERNEL_PATH` — override shader
  source root (default = compile-time `${BINARY_DIR}/<backend>_backend/
  shaders` or installed `/usr/local/share/lux-gpu/{metal,wgsl}`)

The Go bindings (`lux/gpu`) wrap this C API via cgo unchanged.
