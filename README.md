# mpds-core

A C++20 performance engine for [MPDS](../mpds-python), providing MP4-backed
multimodal datasets with asynchronous access to timestamped features.

The project is designed to support the existing Python MPDS package, with
particular attention to correctness and performance on embedded platforms.
It uses GPAC for MP4 storage, GStreamer for native media codecs, and
WebCodecs for browser WebAssembly builds.

## Capabilities

- Read and write MP4-backed MPDS **video** datasets with V2 schema declarations.
- Exact rational timestamps, sparse video samples, independent track seeking,
  batch access, and asynchronous iteration.
- Native GStreamer and browser WebCodecs video encode/decode. Dataset rejects
  nonvideo columns; JSON, NPY and ArrayCodec encoding remain deferred.
- Independent readers sharing immutable MP4 indexes.

The C++ Dataset API is still under development. Typed nonvideo codecs remain
deferred; the native Python Dataset/Image proof of concept is available.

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
Dataset owns its video codec backend and container and, for
native builds, a serial executor. Custom storage can be supplied through
the MPDS `FileIO` interface instead of a filesystem path.

Local C++ and Python samples live under the gitignored `workspaces/` directory;
they are not build dependencies.

## Build and test

Run `pixi run test` for native correctness checks after building.

For build and test instructions, see [development](docs/development.md).
Architecture, the active [R3 development plan](docs/_internal/dev-plan-r3.md),
and [platform validation](docs/_internal/platforms.md) are maintained
under `docs/_internal/`.
