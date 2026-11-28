# Development

Pixi supplies build tools, GStreamer, DLPack and nlohmann/json, and builds GPAC
from a pinned upstream revision defined as a sibling output in `recipe.yaml`;
no Git submodules are needed.

## Setup

```sh
pixi install
```

`pixi install` creates the development environment and installs the
`mpds-core` package with its native GStreamer dependencies.
The staging recipe currently hits a Pixi backend limitation resolving the GPAC
sibling output. The standalone packaging task builds and tests the packages
without that limitation.
Jupyter kernel packages are not project dependencies.
See the [release instructions](../README.md#release) to build distributable Conda packages.
Python bindings are owned by `mpds-python`.
Test and benchmark executables build under `build/tests/` and
`build/benchmarks/`, linking against the installed package.
Ordinary CMake installations retain the platform-default prefix
(`/usr/local` on Linux) and require native dependencies to be installed separately.

The three local samples are `workspaces/python_dataset.ipynb`,
`workspaces/python_cuda_dataset.ipynb` (NVIDIA hardware), and
`workspaces/cpp_dataset.ipynb`. Each demonstrates two differently named image
columns. In VS Code, select a compatible **C++20**
kernel for C++ notebooks or the project's Python environment for Python
notebooks, then run the cells. Kernel installation/registration belongs to
the notebook environment, not Pixi's MPDS dependency manifest. All notebooks
can use the same installed native core; Python notebooks also require the
separately installed Python bindings.
The entire `workspaces/` directory is gitignored and user-owned: the build
never creates, copies, overwrites or limits samples. A fresh checkout does
not contain anyone else's workspace.

The core uses CMake's standard `BUILD_SHARED_LIBS` switch (static by default).
Pixi packages the shared variant for interactive C++ kernel loading.

`pixi run test` builds and runs CTest after setup.

```sh
pixi run format
pixi run format --dry-run --Werror
```

The root `CMakeLists.txt` builds MPDS against installed native dependencies.
The GPAC output builds the static isomedia-only library.
`pixi.toml` defines the environment and build commands. The root `.clang-format`
is intentionally discoverable by editors. `pixi.lock` pins development packages.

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
- Do not introduce speculative validation of options or devices. When their
  semantics are unclear, ask for clarification and leave a TODO at the
  implementation site. Device selection specifies data placement, not just
  codec execution.
- Keep codec, container, datatype and Dataset responsibilities separate.
- Install only supported contracts from `include/mpds/`. Keep implementation
  headers next to their owners under `src/` (including backend-specific
  directories); private `.hpp` files need no matching public header.
  Expose `include/` as the search root so consumers include `<mpds/...>`.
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

`ctest --test-dir build/tests -R mpds_test_container_test_concurrent_reader --output-on-failure`
checks the shareable read index and independent GPAC contexts. To repeat the
concurrency tests (including a simulated slow offset-addressed source):

```sh
ctest --test-dir build/tests -j4 --repeat until-fail:25 --output-on-failure
```

The shared indexes are snapshots for **immutable** input files. Do not mutate
one `FileIO` while another reader is using it. `fork_reader()` creates an
independent GPAC handle and codec session for parallel reads. Dataset owns no
worker thread or scheduler; backend completions use GStreamer or WebCodecs
execution facilities.

## Dataset benchmarks

`pixi run test` builds and runs the standalone C++ test project.
`pixi run benchmark` builds the independent `benchmarks/` project.
The benchmark measures **public Dataset API** multitrack writes for one, two
and four image columns with B=0/B=2. Correctness belongs to the C++ tests;
benchmarks contain no readback assertions or codec/container inspection.

```sh
pixi run benchmark
```

PyAV/TorchCodec comparisons must be rewritten in `mpds-python`. Core benchmarks
must only exercise public Dataset operations, not codec/container internals.
See [random-seek profiling](_internal/reports/video-random-seek-profile.md) and
[NVIDIA Dataset benchmarks](_internal/reports/nvidia-hardware-benchmarks.md) for
measurements, methods and platform limitations.

## Dataset schema

`DatasetSpec` owns versioned metadata. Creation serializes V2 declarations;
opening also supports explicit read-only V1 import in core. Python does not
carry a second metadata parser or storage implementation.

MP4 track titles identify V2 columns. Track IDs and physical track indexes are
container details, not schema identities. Video codec/device options and
per-column MP4 timescale options are runtime configuration, not schema fields;
Codec modules register factories in a caller-owned DatasetCodecRegistry. Create/open return awaitable
Tasks, and synchronous `.get()` is for the outer CLI/test boundary only.
Schema JSON uses nlohmann/json directly; there is no
project-specific JSON helper or hand-written JSON builder. Native JSON and ArrayCodec codecs own structured/tensor serialization.
Python codec plugins may provide their own formats and defaults.

## Optional NVIDIA hardware tests

On a supported CUDA machine with the CUDA development toolkit and
`gstreamer-cuda-1.0` development package, enable the opt-in native Dataset tests:

```sh
cmake -S tests -B build/tests -DMPDS_TEST_NVIDIA=ON -DMPDS_WITH_GSTREAMER_CUDA=ON
cmake --build build/tests --target mpds_test_codecs_test_av_gstreamer_test_codec
ctest --test-dir build/tests -R 'mpds_nvidia_.*tests' --output-on-failure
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
