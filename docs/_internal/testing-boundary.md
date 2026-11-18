# MPDS test ownership boundary

**Decision: 16 November 2026.** This is the cross-repository test boundary
for `mpds-core` and `mpds-python`. Tests follow implementation ownership,
not the language used to invoke the implementation.

## Global rule: test behavior, not machinery

Every test must assert behavior observable through the API or protocol it
owns. Do not assert factory invocation counts, selected implementation
classes, private state, private timestamp/index algorithms, pipeline layout,
cached object identity, or codec IDs as proof of an encode/decode roundtrip.
Do not introduce test-only imitations of production functionality.
Do not assert fixture setup facts or cache/I/O implementation counters.
Compare API results with inputs or the owning compatibility oracle. JSON
serialization tests compare fields and values rather than formatting.

Codec protocol tests are standalone **encode -> decode -> compare** checks:
values, dtype/shape, timestamps and other user-visible data. Neither inline
golden wire bytes nor separate binary fixtures belong in codec protocol tests.
Dataset and MP4 correctness belong to their respective API tests; codec tests
must not open a Dataset to prove the codec works.

Test inputs and assertions may mention a codec identifier where the identifier
is **itself the public behavior being tested** (for example, explicit registry
selection or container format interoperability). Such tests must still verify
the externally observable outcome rather than how the implementation dispatches.

Versioned MPDS files are an exception to the prohibition on protocol golden
bytes: they test **file compatibility with historic writers** through the
public Dataset API, not exact encoded byte equality.

## Core owns native correctness

`mpds-core` is the implementation of Dataset, storage, codecs, media backends
and native datatypes. Its C++ tests are authoritative for:

- MP4/container and track behavior, sample indexing, timestamps and seeking.
- DatasetSpec parsing/validation and Dataset create/open/read/write/close.
- Exact/previous reads, batch/range traversal, concurrency and cancellation.
- V1/V2 storage compatibility and golden-data correctness.
- Native codec behavior (encode/decode roundtrips), plus separately owned
  public codec registration/selection behavior, including JSON and ArrayCodec.
- Native Image/Tensor storage, ownership, layouts, device behavior and codec
  integration.
- GStreamer and WebCodecs public codec behavior, including hardware-specific
  input/output and lifetime contracts.

These tests must not be recreated in Python just to exercise the same native
behavior through another entry point.

**ArrayCodec protocol boundary:** one self-contained encoder-to-decoder tensor
roundtrip under `tests/test_codecs/test_data_arraycodec/test_protocol.cpp`.
Assert observable behavior (values, shape, dtype and timestamp), not wire-byte
goldens, codec URI/registration internals, MP4 tracks or Dataset roundtrips.
The native JSON codec follows the same rule.

## Python owns the binding and Python API

`mpds-python` is a thin layer over `mpds-core`. Its tests cover behavior that
exists at the Python boundary or is implemented in Python:

- Cython conversion of arguments/results, including exact Fraction and
  DatasetSpec conversion, UTF-8 names, Python Row values and native Image/
  Tensor wrappers.
- C++/Python exception translation, GIL handling, reference ownership,
  lifetime and resource cleanup.
- Python `__array__` and CPU DLPack protocol behavior, including shape,
  strides, zero-copy guarantees and Python allocation lifetime. Advanced
  CUDA/DLPack interoperability is an enhancement, not a parity requirement.
- `PythonDataEncoder` / `PythonDataDecoder`, Python codec registration,
  lifecycle and Python-owned JSON/NumPy serialization.
- The Python `MPDataset` / `ProtoMPDataset` adapter contract: views,
  selections, coordinate semantics, mixins, Python iteration and conversion.

A Python test may use a native Dataset round-trip when that is necessary to
exercise a distinct binding contract (for example, converting an Image in a
Python Row). Keep such tests minimal. Do not use them to repeat native codec,
container, timestamp, seeking, VFR, concurrency or pixel-correctness coverage.

## Shared fixtures and cross-layer tests

- `mpds-core/tests/test_dataset/fixtures/` is the sole owner of V1/V2 golden
  datasets and their expected-data manifest. `mpds-python` consumes those
  exact files in source-tree tests; it must not mirror, regenerate or maintain
  a second oracle.
- Core performs exhaustive golden verification. Python performs only a
  small compatibility smoke test that proves the Cython binding can open the
  same fixtures and return the expected Python types and representative
  values.
- Python may smoke-test that a native codec selector or option is forwarded
  correctly. The codec's actual behavior and format correctness remain tested
  in core.

## Review rule

For every new test, identify the behavior it uniquely owns. If the same
assertion is already covered by the owning layer and the Python test adds no
binding- or Python-specific guarantee, put the test in the owning layer or
remove the duplicate. Keep one authoritative oracle for each storage or
serialization contract.

Enhancements do not become parity requirements merely because tests or
partial implementations exist. In particular, JPEG passthrough and advanced
DLPack/CUDA interoperability are outside the current M1 acceptance boundary.
