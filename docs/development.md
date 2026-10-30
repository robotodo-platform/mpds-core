# Development

Pixi supplies build tools and prebuilt GStreamer libraries. CMake builds GPAC
from the pinned `thirdparty/gpac` Git submodule as an external project,
without requiring a separate build script or system-wide installation.

## Setup

```sh
git submodule update --init --recursive
pixi install
pixi run test
```

`pixi run test` configures CMake, builds GPAC and mpds-core, and runs CTest.
Build products, including the GPAC installation prefix, stay under `build/pixi`.

```sh
pixi run build
pixi run format
pixi run format-check
```

The root `CMakeLists.txt` defines targets, dependencies and GPAC's source build.
Native GPAC uses a static isomedia-only configuration with unrelated network,
audio and device integrations disabled. Its link dependencies are explicit
CMake targets rather than a host-dependent search for optional libraries.
`pixi.toml` defines the environment and build commands. The root `.clang-format`
is intentionally discoverable by editors. `pixi.lock` pins development packages.
CMake exports `compile_commands.json` under `build/pixi`.

GPAC reads seekable file-like objects through `gfio://`; its output-block
callbacks write into the same `FileIO` abstraction.

## GStreamer provider selection (deferred)

**Requirement:** One native MPDS build should eventually load a compatible
**system or bundled** GStreamer installation at *library-loading time*,
including after Python starts but before MPDS/GStreamer initializes.
Provider selection is **not implemented or validated**; the current
tested build links GStreamer normally. The experimental custom backend
module/loader was removed because it introduced substantial glue without
establishing correct switching.

The preferred design follows PyTorch's native-dependency pattern:
package-relative `$ORIGIN` paths, selective explicit preloading by
absolute path when necessary, then **normal dynamic linking**. Do not
depend on changing `LD_LIBRARY_PATH` after Python startup or manually
wrapping GStreamer symbols.

**GStreamer has two loading layers:** ELF resolves its core libraries,
GLib/GObject and dependencies; GStreamer independently loads codec
plugins from its registry. Provider selection must also coordinate
`GST_PLUGIN_SYSTEM_PATH_1_0`, `GST_PLUGIN_PATH_1_0`,
`GST_REGISTRY_1_0` and, when applicable, `GST_PLUGIN_SCANNER`
before `gst_init()`. Bundled and system plugin stacks should not be
mixed without validation, especially with Jetson/NVIDIA plugins. A
compatible GLib already loaded by another extension may be reused,
but incompatible symbols cannot be fixed by loading conflicting
copies. Relative RUNPATH on one library is not inherited by all
dependencies.

**Verification gate:** In independent fresh C++ processes, inspect the
actual loaded GStreamer/GLib library paths, plugin origins
(`gst_plugin_get_filename()`), codec factories and real decode/encode
results for both installations. The current host has a Pixi
GStreamer 1.28.8 bundle but no separately verified system development
installation; post-startup absolute-path loading of the Pixi core
library worked, **provider parity has not been proven**. No Python
bindings are needed for this verification.

## Concurrent reader validation

`ctest --test-dir build/pixi -R mpds_concurrent_reader_tests --output-on-failure`
checks the shareable read index and independent GPAC contexts. To repeat the
concurrency tests (including a simulated slow offset-addressed source):

```sh
ctest --test-dir build/pixi -j4 --repeat until-fail:25 --output-on-failure
```

The shared indexes are snapshots for **immutable** input files. Do not mutate
one `FileIO` while another reader is using it. `fork_reader()` is intended to
be used once per dataset worker; each Dataset retains its own codec session
and serial executor.

## Dataset benchmarks

`pixi run test` runs a correctness-only benchmark smoke test.
For performance, measure the actual **Dataset API** in a separate
optimized build: video encoding/decoding (B=0/B=2), sequential and
random seeks, sparse JSON/Tensor features and mixed tracks. Compare
matched streams, decoded formats, startup costs, worker counts and
transfer boundaries.

```sh
pixi run benchmark > build/dataset-benchmark-baseline.json
# After a performance change:
pixi run benchmark > build/dataset-benchmark-candidate.json
python benchmarks/compare.py build/dataset-benchmark-baseline.json \
  build/dataset-benchmark-candidate.json --threshold 0.20
```

For CPU decoder comparisons, the optional
`benchmarks/torchcodec_compare.py` uses matched MP4 requests and a
separate TorchCodec environment; note the RGB vs I420 output difference.
Set `MPDS_BENCH_DECODER_THREADS` or
`MPDS_BENCH_DECODER_FEED=direct|queued` when studying worker/feed
behavior. Native correctness also compares full-resolution video
against independent FFmpeg decodes (`MPDS_TEST_4K=1` for optional 4K).
See [random-seek profiling](_internal/reports/video-random-seek-profile.md) and
[NVIDIA Dataset benchmarks](_internal/reports/nvidia-hardware-benchmarks.md) for
measurements, methods and platform limitations.

## Metadata (distinct from data-codec serialization)

`Metadata` validates MPDS feature declarations and owns their parsed document.
Creation accepts a native ordered JSON document, not a serialized JSON string;
`Metadata::parse()` is for reading persisted metadata. The writer normalizes
missing version, track index, and time-base fields before persistence while
retaining unknown fields and feature order.

Per-feature `time_base` is represented internally as `utils::Fraction`,
following mpds-python: strings may represent integers, decimal values, or
rationals, and JSON integers and floating-point numbers are accepted. A
missing value is the exact fraction 1/1000000. Floating-point values are
converted from their binary representation, so not every value is representable
in an MP4 timescale.

Metadata parsing uses simdjson and native structured metadata construction
uses jsoncons; both are statically integrated. There is no project-specific
JSON helper or hand-written JSON builder. JSON/ArrayCodec feature values
currently remain encoded bytes. Their typed serialization is deferred until
codec registration is designed; see [R3](_internal/dev-plan-r3.md).

## Optional NVIDIA hardware tests

On a supported CUDA machine with the CUDA development toolkit and
`gstreamer-cuda-1.0` development package, enable the opt-in native Dataset tests:

```sh
cmake -S . -B build/pixi -DMPDS_TEST_NVIDIA=ON -DMPDS_WITH_GSTREAMER_CUDA=ON
cmake --build build/pixi --target mpds_gstreamer_tests
ctest --test-dir build/pixi -R 'mpds_nvidia_.*tests' --output-on-failure
```

They verify native NVENC/NVDEC B=0/B=2 Dataset encode/decode,
reset/seek correctness and explicit CUDA-context sharing under
fatal-critical testing. The validated hardware/backend combinations
and unresolved upstream issues belong in the
[hardware compatibility matrix](_internal/platforms.md#nvidia--jetson),
[Thor validation](_internal/reports/jetson-thor-hardware-validation.md) and
[Orin investigation](_internal/reports/jetson-orin-nx-r35-bframes.md), not this guide.
Native Orin Dataset integration and GPU-resident output remain unverified.

For planned changes, see the internal
[development plan](_internal/dev-plan-r3.md) and
[architecture](_internal/architecture.md).
