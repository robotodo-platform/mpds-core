# Development

Pixi supplies build tools and prebuilt GStreamer libraries. CMake builds GPAC
from the pinned `thirdparty/gpac` Git submodule as an external project,
without requiring a separate build script or system-wide installation.

## Setup

```sh
pixi install
pixi run build
```

`pixi install` creates the development environment with the native GStreamer
toolchain, Python, NumPy and nanobind. Jupyter kernel packages are not project
dependencies. `pixi run build` initializes the GPAC submodule, configures
CMake, builds and installs the shared `mpds_core` and Python
extension into the environment.
All build products stay under `build/pixi`.

The three local samples are `workspaces/python_dataset.ipynb`,
`workspaces/python_cuda_dataset.ipynb` (NVIDIA hardware), and
`workspaces/cpp_dataset.ipynb`. Each demonstrates two differently named image
columns. In VS Code, select a compatible **C++20**
kernel for C++ notebooks or the project's Python environment for Python
notebooks, then run the cells. Kernel installation/registration belongs to
the notebook environment, not Pixi's MPDS dependency manifest. All notebooks
can use the same installed native core without manual library-path setup.
The entire `workspaces/` directory is gitignored and user-owned: the build
never creates, copies, overwrites or limits samples. A fresh checkout does
not contain anyone else's workspace.

The optional shared-library build is for interactive C++ kernel loading; it
uses the existing core implementation, not another engine. The default CMake
library type remains static when `MPDS_CORE_SHARED` is disabled.

`pixi run test` builds and runs CTest after setup.

```sh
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

## Development guidelines

The [engineering protocol](_internal/engineering-audit.md#protocol-for-every-change)
and [architecture](_internal/architecture.md) are the working rules for changes.
In particular:

- Maintain one canonical implementation for each operation. Do not retain
  parallel legacy, compatibility, fallback or workaround paths merely because
  they already exist. An additional path needs a concrete, material reason and
  explicit approval.
- Do not introduce non-standard behavior or workarounds without explicit
  confirmation. If a lower-level API is insufficient, stop and review that
  API's contract instead of routing around it in Dataset or another layer.
- Keep codec, container, datatype and Dataset responsibilities separate.
- Prefer adversarial correctness tests over a large count of shallow tests.
  Use real backends for integration validation; test doubles are not evidence
  of backend correctness.
- Report progress after each change, including its reason, validation,
  relevant benchmark results, remaining work and next step. Benchmark
  performance-sensitive changes; do not benchmark unrelated structural or
  documentation-only changes.
- Keep documentation current and concise. README stays high-level; detailed
  implementation decisions and evidence belong under `docs/_internal/`.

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

`ctest --test-dir build/pixi -R mpds_test_container_test_concurrent_reader --output-on-failure`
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

`pixi run test` runs the source and binding test suites. Benchmarks are
built separately with `MPDS_BUILD_BENCHMARKS=ON`.
For performance, measure the actual **Dataset API** in a separate
optimized build: video encoding/decoding (B=0/B=2), sequential and
random seeks, sparse JSON/Tensor columns and mixed tracks. Compare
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

## Dataset schema

`DatasetSpec` is the sole Dataset schema model and the only persisted MPDS
schema format. It serializes the ordered V2 `2.0.0` column declaration.
`Dataset::create` and `Dataset::open` use this model directly; opening a V1
file is rejected. There is no V1 parser, compatibility dispatch, implicit
migration or parallel Dataset API.

MP4 track titles identify V2 columns. Track IDs and physical track indexes are
container details, not schema identities. Video codec/device options and
per-column MP4 timescale options are runtime configuration, not schema fields;
Dataset callers do not supply codec factories. Create/open return awaitable
Tasks, and synchronous `.get()` is for the outer CLI/test boundary only.
Schema JSON uses statically integrated jsoncons directly; there is no
project-specific JSON helper or hand-written JSON builder. Typed scalar/array
serialization beyond opaque Bytes remains deferred until data-codec
registration is designed; see [R3](_internal/dev-plan-r3.md).

## Optional NVIDIA hardware tests

On a supported CUDA machine with the CUDA development toolkit and
`gstreamer-cuda-1.0` development package, enable the opt-in native Dataset tests:

```sh
cmake -S . -B build/pixi -DMPDS_TEST_NVIDIA=ON -DMPDS_WITH_GSTREAMER_CUDA=ON
cmake --build build/pixi --target mpds_test_codecs_test_av_gstreamer_test_codec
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
