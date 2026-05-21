# Contributing to lux-gpu

## Local development

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

The Metal plugin is built automatically when `../metal/CMakeLists.txt`
exists; the WebGPU plugin likewise from `../webgpu/`. The recommended
layout is sibling checkouts:

```
work/
├── gpu/        # this repo (luxfi/gpu)
├── metal/      # luxfi/metal
└── webgpu/     # luxfi/webgpu
```

`ctest --test-dir build` should report `100% tests passed, 0 tests
failed out of 18` on a clean macOS arm64 build. Anything less is a
release blocker.

## Release process

Releases are cut by pushing a `v*` tag. The `.github/workflows/release.yml`
workflow then runs and produces tarballs for linux-x64, macos-arm64
(full stack: core + Metal + WebGPU + ctest), macos-x64, and
windows-x64. The macOS arm64 build is canonical — it runs the full
18-target ctest suite and fails the release if any test fails.

### Cutting a release

```bash
# 1. Bump version in gpu/CMakeLists.txt (LUX_GPU_VERSION_*).
# 2. Update gpu/LLM.md if the public API or ABI changed.
# 3. Commit, then tag.
git tag v0.2.1
git push origin v0.2.1
```

The workflow checks out `luxfi/gpu` at the tag and `luxfi/metal` +
`luxfi/webgpu` at the same tag if present, otherwise `main`. Plugin
.dylib artifacts are staged into the install prefix alongside
`libluxgpu.dylib`, so the resulting tarball is a self-contained
runtime drop.

### Tarball contents (macOS arm64)

```
lib/
  libluxgpu.dylib                # core (versioned, soname luxgpu.0)
  libluxgpu_backend_metal.dylib  # Metal plugin
  libluxgpu_backend_webgpu.dylib # WebGPU plugin
  pkgconfig/luxgpu.pc            # pkg-config
  cmake/luxgpu/                  # CMake find_package config
include/
  lux/gpu.h                      # public C API (132 symbols)
  lux/gpu/backend_plugin.h       # plugin ABI v5
  lux/gpu/crypto.h               # point / scalar struct sizes
  lux/gpu/kernel_loader.h        # kernel cache stub
```

### Installing a release

```bash
curl -LO https://github.com/luxfi/gpu/releases/download/v0.2.1/lux-gpu-0.2.1-macos-arm64.tar.gz
sudo tar -xzf lux-gpu-0.2.1-macos-arm64.tar.gz -C /usr/local
pkg-config --libs luxgpu
```

Backend plugins are loaded from `/usr/local/lib/lux-gpu/` (or any path
listed in `LUX_GPU_BACKEND_PATH`). The loader rejects any plugin whose
`abi_version` doesn't match `LUX_GPU_BACKEND_ABI_VERSION` (currently 5)
or whose `vtbl_size` doesn't match — make sure to install matching core
and plugin versions.

## Code style

- C API: snake_case, `lux_` prefix, one return type per declaration.
- C++ internals: lowercase namespaces (`lux::fhe`, `lux::gpu`),
  `snake_case` for functions, `PascalCase` for types.
- One canonical implementation per primitive — never duplicate field
  arithmetic between backends. Use `src/cpu_fhe_helpers.hpp`,
  `src/bn254_field.hpp`, `src/bls12_381_field.hpp` as the source of
  truth; wrap them in the Metal / CUDA / WebGPU plugins.
- No `TODO` comments. If it's not done, don't merge it.
- Tests show output, not promises. `[PASS]/[FAIL]` per assertion.

## ABI changes

Bumping `LUX_GPU_BACKEND_ABI_VERSION` is a breaking change. Update:

1. `include/lux/gpu/backend_plugin.h` — bump the macro
2. `src/plugin_loader.hpp` — bump any compatibility-mode shims
3. Every plugin repo (`luxfi/metal`, `luxfi/cuda`, `luxfi/webgpu`)
4. `gpu/LLM.md` — record the change with the version it landed in

Plugins compiled against an older ABI version are rejected at load
time with a `fprintf(stderr, ...)` diagnostic, never with an
undefined-symbol crash.
