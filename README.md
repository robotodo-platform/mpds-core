# mpds-core

A C++20 performance engine for [MPDS](../mpds-python), providing MP4-backed
multimodal datasets with asynchronous access to timestamped features.

The project is designed to support the existing Python MPDS package, with
particular attention to correctness and performance on embedded platforms.
It uses GPAC for MP4 storage, GStreamer for native media codecs, and
WebCodecs for browser WebAssembly builds.

## Capabilities

- Read and write MP4-backed MPDS datasets with typed feature declarations.
- Exact rational timestamps, sparse features, independent track seeking,
  batch access, and asynchronous iteration.
- Video encode/decode and opaque data-track access. JSON, NPY, and
  ArrayCodec feature serialization are deferred until codec registration is designed.
- Independent readers sharing immutable MP4 indexes.

The C++ Dataset API is still under development. Feature metadata is supported,
but typed data codecs and language bindings are not yet implemented.

## C++ Hello World

The first example calls `Dataset::create(path, schema)` and
`Dataset::open(path)` to write an MPDS message to an MP4 file and read it
back. It uses an opaque text payload, so no GStreamer encoder or
JSON/ArrayCodec support is needed. Dataset owns its container and, for
native builds, a serial executor. Custom storage can be supplied through
the MPDS `FileIO` interface instead of a filesystem path.

```sh
pixi run configure
cmake --build build/pixi --target mpds_hello_world
./build/pixi/mpds_hello_world build/hello_world.mp4
```

See [examples/hello_world.cpp](examples/hello_world.cpp) for the C++ source.

## Build and test

```sh
git submodule update --init --recursive
pixi install
pixi run test
```

For build and test instructions, see [development](docs/development.md).
Architecture, the active [R3 development plan](docs/_internal/dev-plan-r3.md),
and [platform validation](docs/_internal/platforms.md) are maintained
under `docs/_internal/`.
