# Public header cleanup

**Status:** Structural consolidation implemented on 12 November 2026. **Priority:** P1 maintenance.

## Contract boundary

Only supported public declarations live under `include/mpds/`; shared private
implementation headers remain colocated with their `.cpp` owners under `src/`.
No `include/mpds/detail/`, forwarding headers, or one-header-per-source scaffolding.

- `datatypes/` owns `buffer.hpp`, `image.hpp`, `tensor.hpp`, `object.hpp`.
- `ImageSpec` lives in `image.hpp`; `TensorSpec` and its element
  `DataType` live in `tensor.hpp`. `DType` and `DatasetSpec` live in
  `dataset.hpp`, with `DatasetSpec` implemented in `src/dataset.cpp`.
  There is no standalone `spec.hpp`, `src/spec.cpp`, or `ArraySpec` alias.
  Its dedicated test is `tests/test_dataset/test_datasetspec.cpp`.
- `DatasetSpec::columns` uses `std::map<std::string, DType>` for named columns.
  No column-order API contract or explicit uniqueness validation is imposed.
  Track identity is based on column titles; the V2 metadata shape is unchanged.
- `CreateOptions` and `OpenOptions` use `column_options` for per-column
  encoder/decoder settings, distinct from the schema's `columns`.
- `TensorSpec` keeps the existing V2 serialized `"type": "array"` representation;
  this C++ rename does not change persisted MPDS metadata.
- `datatypes/buffer.hpp` is the shared storage primitive used by tensor/image
  and packet code, not a fourth logical column datatype.
- `include/mpds/codecs/` exposes exactly `common.hpp`, `av_gstreamer.hpp`,
  `av_webcodecs.hpp` and `data_json.hpp`. Common video/data codec contracts
  live in `common.hpp`; backend factories/options and JSON concrete codecs
  live in their named headers. There is no `include/mpds/codecs.hpp`.
- Prefer structured bindings over positional pair member access wherever
  the pair components are used.
- `container/common.hpp` owns `Packet`, `PacketType`, and `EncodedSample`.
  Removed the redundant `mpds::av` packet/bytes aliases.
- Codec APIs are consistently in `mpds::codecs`; MP4 container and track
  contracts are in `mpds::container`. No `mpds::av` compatibility namespace.
- JSON implementation and test live in matching `data_json/` directories.

These are **breaking C++ source include-path changes**; no compatibility headers
were retained. Existing runtime types and ownership semantics are unchanged.

## Validation

- Native library and all 19 CTest tests pass with GStreamer.
- Each of 16 installed public headers compiles as a standalone C++20 translation unit.
- Emscripten builds and links both WebCodecs fixtures.
- Native benchmark executables and the Python binding module build.
- Native Python Dataset and JSON integration scripts pass.
- Formatting checks pass on the rewritten public headers.

No performance benchmark is required for a header-only structural refactor.

## Separate follow-ups

The fraction namespace/path and native timestamp/index naming remain in
[timestamp-index-types.md](timestamp-index-types.md). Moving Dataset/MP4 state
behind opaque implementations and simplifying Task coroutine internals require
separate risk/benefit review; do not introduce PImpl or an async framework as
part of this structural cleanup.
