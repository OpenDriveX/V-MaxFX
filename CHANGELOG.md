# Changelog

## [0.3.0](https://github.com/OpenDriveX/V-MaxFX/compare/v0.2.1...v0.3.0) (2026-12-29)


### Features

* **eval,checkpoints,tracking:** add zero-copy BatchedEvalSession across PyTorch/JAX/NumPy, Flax Safetensors checkpoints, fused CUDA/C++17 all-14-metric evaluation engines, and opt-in local Trackio summaries ([cadfedb](https://github.com/OpenDriveX/V-MaxFX/commit/cadfedb3a72ded0b239d706a8f56ac5b8b6e20c7))


### Bug Fixes

* **cuda,eval,invariants:** resolve 49 implicit-invariant counterexamples across CUDA/C++/JAX/wrappers, fix direct-host buffer race & NoisyInitWrapper fallback horizon, and guard isolated CPU FFI builds ([cadfedb](https://github.com/OpenDriveX/V-MaxFX/commit/cadfedb3a72ded0b239d706a8f56ac5b8b6e20c7))


### Performance Improvements

* **cuda,eval,encoders:** fuse 2D-grid CUDA episodes, AVX2/C++17 CPU engine, FlatAdam, and Wayformer fast paths reaching 109x wall (1,210x sim/metrics) on full 44,097 WOMD validation scenarios ([cadfedb](https://github.com/OpenDriveX/V-MaxFX/commit/cadfedb3a72ded0b239d706a8f56ac5b8b6e20c7))


### Documentation

* **benchmarks:** refresh transparent stacked speed card and full-44k community benchmark report ([cadfedb](https://github.com/OpenDriveX/V-MaxFX/commit/cadfedb3a72ded0b239d706a8f56ac5b8b6e20c7))


### Build System & Dependencies

* **wheels,deps:** publish 4-platform precompiled C++17 cibuildwheel packages and bump waymaxFX&gt;=0.3.0 ([cadfedb](https://github.com/OpenDriveX/V-MaxFX/commit/cadfedb3a72ded0b239d706a8f56ac5b8b6e20c7))

## [0.2.1](https://github.com/OpenDriveX/V-MaxFX/compare/v0.2.0...v0.2.1) (2026-12-20)


### Features

* **typing:** add PEP 561 py.typed marker, cross-platform PR CI, and SHA-pinned Actions ([#2](https://github.com/OpenDriveX/V-MaxFX/issues/2)) ([712bf7e](https://github.com/OpenDriveX/V-MaxFX/commit/712bf7e3717b641930d136766a98717a4e5934a1))
