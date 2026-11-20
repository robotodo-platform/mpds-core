# mpds-core

A C++20 performance engine for [MPDS](../mpds-python), providing MP4-backed
multimodal datasets with asynchronous access to timestamped features.

The project is designed to support the existing Python MPDS package, with
particular attention to correctness and performance on embedded platforms.
It uses GPAC for MP4 storage, GStreamer for native media codecs, and
WebCodecs for browser WebAssembly builds.

## Capabilities

- Read and write MP4-backed MPDS image, JSON Object and tensor datasets with V2 schema declarations; import V1 files read-only.
- Exact rational timestamps, sparse video samples, independent track seeking,
  batch access, and asynchronous iteration.
- Native GStreamer and browser WebCodecs video encode/decode, native JSON and
  ArrayCodec data codecs, and caller-owned plugin registries.
- Independent readers sharing immutable MP4 indexes.

The C++ Dataset API and its thin `mpds-python` binding are under development.
Python plugin codecs may register their own serializers and defaults.

Empty GStreamer encoder/decoder selectors use GStreamer's registry ranks and
compatible caps, including frame dimensions and requested device constraints.
MPDS does not assign default codec factories or an implicit H.264 encoding
format. If the encoding format is unspecified, the selected factory determines
it within the formats supported by the MP4 container. Explicit factory selectors
remain authoritative. GStreamer's rank settings control automatic preference;
rank-zero factories are available only through explicit selectors.

For video columns, `encoder = "h264"`, `"h265"` (HEVC), and `"av1"`
request an encoded format without choosing a particular encoder implementation.
Native GStreamer also supports `encoder = "jpeg"` for JPEG frames; the
WebCodecs video bridge does not provide JPEG encoding.
`encoder = "gstreamer:x264enc"` still selects a specific implementation.
On read, the stored codec determines the decoder format automatically;
`decoder = "h264"` can constrain it explicitly.

`CreateOptions::default_device` and `OpenOptions::default_device` specify dataset-wide codec
execution defaults; per-column `device` takes precedence. Omitted device or
`DeviceType::Auto` lets the backend select. An explicit CPU/CUDA requirement
must be supported by the chosen codec implementation. The execution device
does not prescribe the memory device of returned images or tensors.

## Develop and run the notebooks

```sh
pixi install
pixi run build
```

Create or open any number of notebooks under the ignored `workspaces/`
directory in VS Code. Select a compatible **C++20** or **Python 3** kernel,
then run the cells. Pixi installs MPDS and its native build dependencies,
without requiring manual CMake or library-path setup. Notebook kernels are
managed by the user's VS Code/Jupyter setup, not this Pixi environment. See
[development](docs/development.md) for details. Notebook names, organization
and contents are entirely up to the user; Git does not track them.

## C++ Hello World

The first example calls `Dataset::create(path, CreateOptions{.spec = schema})`
and `Dataset::open(path)` to write and read an MPDS video dataset backed by MP4.
Dataset coordinates its codec sessions and owns its container. Each backend
owns execution; Dataset has no executor. Custom storage can be supplied through
the MPDS `FileIO` interface instead of a filesystem path.

Local C++ and Python samples live under the gitignored `workspaces/` directory;
they are not build dependencies.

## Build and test

Run `pixi run test` for native correctness checks after building.

For build and test instructions, see [development](docs/development.md).
Architecture, the active [R3 development plan](docs/_internal/dev-plan-r3.md),
and [platform validation](docs/_internal/platforms.md) are maintained
under `docs/_internal/`.
