# MPDS v1.0.0a0 readiness review — 17 November 2026

> Historical audit snapshot. Earlier lifecycle and datatype proposals in this report
> are superseded by the current stateful data-codec contracts and
> `docs/_internal/header-consistency-protocol.md`. Do not use the earlier
> stateless-data-codec analysis as the current API definition.

Scope: current `mpds-core` and `mpds-python` working trees. This is a design,
ownership, test-boundary and milestone review, not a platform certification.
No lifecycle API redesign has been implemented in this pass; the proposal below
needs approval before changing the public codec contract.

## Current ownership boundary

| Area | Owner |
| --- | --- |
| Buffer, Tensor, Image, DLPack storage and native casts | mpds-core |
| DatasetSpec parsing, validation and logical value conversion | mpds-core |
| Dataset read/write/seek/batch/range, track coordination and close | mpds-core |
| MP4 tracks, sample descriptions, timestamps and persistence | mpds-core |
| Codec selection, registrations, backend negotiation and native codecs | mpds-core |
| Python object/DLPack ingestion, Python wrappers, GIL and Python refs | mpds-python |
| Python JSON/NumPy serializers and their registration defaults | mpds-python |
| Python convenience facade (views, selections, mixins, display, etc.) | mpds-python |

Core must remain independent of Python. Python must not recreate Dataset,
container, seeking, or codec scheduling behavior.

One justified boundary exception: a Python array may be intended as an opaque
Object-column value for a Python codec, or as a native Tensor for a typed
Tensor/Image column. The binding therefore uses the native column type to decide
whether to preserve the Python object or ingest its DLPack representation.
After ingestion, Image/Tensor logical conversion and validation remain in core.
This is not a second schema engine; it is the Python representation decision
needed because core cannot inspect a Python object held inside std::any.

## Codec lifecycle audit — design issue before alpha

### Current asymmetry

- `VideoEncoder` and `VideoDecoder` require `CodecState` and expose many
  mandatory lifecycle/queue operations. A stateless implementation must still
  provide state, configure/reset/close, queue size and wait/flush boilerplate.
- `DataEncoder` has no state/configure, with optional flush/close. This is
  convenient for stateless codecs and permits stateful encoders to retain state
  across writes because one encoder instance is owned by each track.
- `DataDecoder` has optional reset/close but no common async wait/flush
  operations. More importantly, `MP4TrackDecoder::read()` resets it and decodes
  only the requested sample on every read. A decoder whose output depends on
  preceding samples therefore cannot work, even if it overrides reset.
- GStreamer and WebCodecs need internal state machines. That does not mean
  every codec implementation should expose or implement the same state enum.

### API decision: preserve the existing stateful contracts

Do not introduce a shared lifecycle hierarchy or change any existing stateful
codec interface.

- Keep `VideoEncoder` and `VideoDecoder` exactly as they are, including
  `CodecState`, configuration, queue, wait, flush, reset and close operations.
  Existing stateful GStreamer/WebCodecs implementations and third-party codecs
  must not need migration.
- Keep `DataEncoder` and `DataDecoder` exactly as they are. Their existing
  optional `flush()`, `reset()` and `close()` defaults already make stateless
  implementations straightforward. Do not add video-style async lifecycle
  operations to the data contract.
- If stateless video implementations would otherwise repeat boilerplate, add
  optional `StatelessVideoEncoder` and `StatelessVideoDecoder` helper bases
  derived from the existing video interfaces. They supply the required no-op
  lifecycle/queue behavior and the minimal `CodecState` bookkeeping expected
  by the track host. Codec data-path operations remain implemented by the
  concrete codec. These helpers are conveniences, not new contracts; do not
  add them unless a real stateless implementation needs them.
- No stateless data helper is needed unless a concrete use case demonstrates
  one: the current data interfaces already provide default lifecycle methods.

This preserves the stateful API while making stateless implementations easy.
The fix for stateful data decoding belongs in track orchestration, not in a
new lifecycle abstraction.

### Track-side consequences

- Leave `MP4TrackEncoder`'s existing `CodecState` and `configure()` behavior
  unchanged. Stateless video helpers can satisfy that existing host contract.
- Leave video decoder context lifecycle and backend state machines unchanged.
- Data encoders already retain state across ordered writes and are flushed at
  track close. Preserve that behavior.
- Data decoding needs a sequential cursor, not a new codec API. Keep one data
  decoder instance and its next sample index under the existing data-read
  serialization. A forward read feeds every intervening sample in order and
  returns the decoded value for the requested sample. Do not reset the decoder
  before each sample.
- A backward read must start from a clean decoder. Close and recreate the
  decoder, then replay samples from the beginning through the target. This is
  safer than relying on `reset()`, which is optional and codec-defined. Recreate
  when the decoder configuration/identity changes as well.
- Keep the current synchronous `DataDecoder::decode()` / `try_receive()`
  contract. Do not add asynchronous queue/wait/flush methods to data codecs as
  part of this fix.

### Required lifecycle behavior tests

Add behavior tests through the public Dataset API, not tests of private state:

1. Stateless video encoder/decoder using the optional helpers, if introduced.
2. Existing stateful video codec behavior remains unchanged.
3. Stateless data codec with no lifecycle overrides.
4. Stateful data codec (e.g. delta values) read forward, backward, and forward
   again; assert decoded values and timestamps.
5. Stateful Python data codec through the Python registry and Dataset binding.

The native GStreamer/WebCodecs state machines remain backend implementation
details. The generic Dataset tests should not assert their private states.

## Python/Cython source policy

- Keep `.py` for ordinary Python behavior: codec implementations, registry
  registration helpers, Python convenience APIs and user-facing logic.
- Keep `.pyx` for the three modules that directly own C++ interop:
  `dataset.pyx`, `datatypes.pyx`, and `codecs/_native.pyx`.
- Keep `.pxd` only for declarations actually consumed across Cython modules:
  `_core.pxd`, `datatypes.pxd`, and `codecs/_native.pxd`.
- `import cython` / pure-Python mode changes the source syntax, not the need
  for C++ declarations or cross-module `cimport` declarations. It does not
  eliminate `.pxd` when exposing C++ classes, C++ templates, extension-type
  fields or native methods to another Cython module. It may be useful for
  Python-only modules that should run uncompiled, but does not make the native
  bridge simpler here.
- Consolidating the three extension modules could remove some cross-module
  declarations, but would create a monolithic binding and is not justified.
  Keep the present split; do not add more extension modules or declaration
  files without a real cross-module consumer.

## Cython-compiled Python codecs

Cython-compiled Python codec modules are supported in principle: they can
implement the Python codec classes and register through the existing adapter.
They still execute Python methods under the GIL and still pay the C++/Python
callback and sample-wrapper costs. Cython can optimize Python loops and typed
buffer processing, but will not materially accelerate `json.dumps`,
`numpy.save/load`, or other C-level library calls.

Recommendation: do not compile the built-in JSON/NumPy codecs for alpha.
Keep them as readable `.py` modules. Permit users to ship their own Cython
compiled Python codec classes. Benchmark callback/wrapper overhead before
adding a compiled-codec build path. Hot codecs that need native throughput
should be implemented as mpds-core codecs.

## GIL and reference ownership

The GIL machinery is necessary at the native/Python boundary:

- Dataset operations intentionally release the GIL while waiting/running
  native Tasks. A Python codec callback can therefore arrive without the GIL.
  Each adapter entry point (`encode`, `decode`, `try_receive`, `flush`,
  `reset`, `close`) must acquire it before touching Python objects.
- `PythonHandle` and DLPack owner deleters may run on native destruction
  paths, so their decrefs/deleters must reacquire the GIL.
- `PyRef` is a local new-reference owner and must be destroyed inside a
  GIL-owning scope.
- `instantiate()` is called from native codec factories while Dataset create/
  open runs without the GIL, so it must acquire it.

Redundant acquisitions have been removed from `retain()`, `python_error()`
and `to_python_value()`: all their current call sites already hold the GIL.
The shared-pointer deleter and adapter callbacks retain explicit RAII guards.
`PyGILState_Ensure` is not a subinterpreter-safe general solution; the current
binding should explicitly treat subinterpreters as unsupported unless a
per-interpreter state design is added.

The adapter's `asyncio.run()` for coroutine `flush()` is not a general async
bridge: it fails when Dataset close is called on a thread with an already
running event loop. For alpha, choose one clear contract: Python codec methods
are synchronous, while native backends may use native async Tasks. Remove
coroutine flush support or reject it clearly. Proper async Python codec support
requires an async Python Dataset/close API and event-loop integration, not a
nested `asyncio.run()` inside a synchronous C++ callback.

## Test ownership and organization

### mpds-core

Core owns all native correctness: datatypes, schema validation, codec protocol,
registration/selection, MP4/container, Dataset reads/writes/seeks, concurrency,
V1/V2 compatibility and media backend behavior.

Current organization is sound:
- `test_<component>/test_<name>.cpp` mirrors source components.
- One standalone executable per C++ test file, with common test entry point.
- `UnsupportedError` maps to CTest skip code 77; unrelated exceptions fail.
- Dataset golden files/manifests remain solely in core.
- JSON and ArrayCodec each have one direct protocol roundtrip, without wire
  goldens or Dataset setup.
- Backend-specific GStreamer/WebCodecs tests stay with their backend.

The main missing coverage is the lifecycle matrix above. The large GStreamer
test executable could be split by externally observable backend behavior for
better discoverability, but this is not an alpha blocker. Keep tests focused
on behavior, not pipeline topology or private codec state.

### mpds-python

Python owns only binding and Python behavior:
- Cython argument/result conversion, Python values, UTF-8 and options.
- Tensor/Image wrappers, CPU array/DLPack protocols and storage lifetime.
- GIL/reference ownership and exception translation.
- Python JSON/NumPy codec protocol roundtrips and registry integration.
- Python convenience facade behavior when implemented.

Current `packages/mpds/_tests` organization is reasonable:
- `test_codecs.py`: one roundtrip per Python-owned codec.
- `test_dataset.py` / `test_native_api.py`: binding conversions and forwarding.
- `test_image_tensor.py`: Python array/DLPack behavior.
- `test_boundary_lifetime.py`: native/Python ownership and close behavior.
- `test_legacy.py`: small Python smoke against core-owned V1/V2 fixtures.

Do not repeat native MP4, codec, seeking, VFR, concurrency or pixel correctness
tests in Python. Add the Python stateful-codec test only to prove the adapter
preserves state and forwards lifecycle correctly. Keep the single fixture
oracle in core.

The current async-flush test proves the synchronous adapter can run a coroutine
in a fresh asyncio loop. It does not prove integration with an already-running
application loop; nested `asyncio.run()` remains unsupported.

## v1.0.0a0 progress

### Alpha0 scope correction — 17 November 2026

- **Stateful data decoder replay is deferred.** Current JSON/NumPy/ArrayCodec
  data codecs are independently decodable; correct stateful forward/backward
  replay is an enhancement, not an alpha0 gate. Do not claim stateful codec
  support until the track reader implements it.
- **Only the Python `Dataset(BaseDataset)` facade and BaseDataset's mixin
  behavior define the intended user-facing Dataset API.** The current
  `mpds-python` Cython/codec modules are implementation surfaces, not
  independently frozen public contracts. Keep them thin and core-backed.
- **No standalone `ProtoDataset` class is an alpha0 deliverable.** The
  protocol is the set of methods required by `BaseDataset` and delegated
  through `Dataset` to core. `packages/mpds_generic/dataset/protocol.py`
  holds `DatasetLike` and the V2 `DatasetSpecV2` TypedDict; archived
  `todos/` sources are not the implementation target.
- The Python codec adapter now invokes synchronous Python `flush()` methods
  without `asyncio.run()`. Current installed Python tests: **32/32 passing**.

### Datatype casting checkpoint — 17 November 2026

The C++ and Cython Tensor/Image API now distinguishes identity and representation conversions without implicit data copies:

- Tensor-to-Tensor and Image-to-Image casting returns the original reference or shared owner, not a new DLPack import.
- Owned Tensor-to-Image casting retains the source Tensor without a DLPack export. Tensor-to-Image-to-Tensor round-trips preserve the original Tensor identity and keep its allocation alive independently of the caller.
- Raw `const Tensor&` to Image conversion remains supported; obtaining an independent owner requires exporting a DLPack descriptor, **not** copying pixel bytes.
- Image-to-Tensor conversion remains backend-defined: compatible layouts reuse backing storage; transformations such as planar-color conversion require an actual representation conversion. No Image tensor cache is introduced.
- Python `Image.cast` and `TensorImage` now pass the native shared Tensor handle instead of forcing the borrowed-reference export path.

This closes the unnecessary DLPack-wrapper part of the datatype API cleanup; it does not close CUDA/Jetson certification, Python facade parity, or stateful data seek/replay correctness. See the milestone status and exit gates below.

| Area | Status | Evidence / remaining gate |
| --- | --- | --- |
| Core API, Dataset and MP4 ownership | Mostly complete | Native architecture and public Dataset paths consolidated |
| Native JSON and ArrayCodec | Implemented | Direct protocol tests and Dataset/V1 fixture coverage |
| Tensor/Image interop | Native CPU and supported CUDA core paths implemented | Cython binding is currently CPU-only; Python CUDA stream interop remains enhancement; Jetson validation open |
| Supported Dataset values | Image/video, Object/JSON, Tensor/ArrayCodec; Python NumPy plugin | Scalar/bytes codecs have no default registration; alpha scope must explicitly include or exclude them |
| Python thin binding / facade | Internal native Dataset bridge functional; public facade pending | 32 Python tests pass; implement the protocol methods of `Dataset(BaseDataset)`, then validate BaseDataset-provided mixins |
| Stateful data codec seek/replay | Deferred enhancement | Current alpha data codecs are independently decodable; do not claim stateful support |
| CUDA/Jetson current-tree validation | Open P0 | Must run target-device end-to-end matrix |
| Installed distribution | Partial | Local Linux x86-64 installed build works; platform wheels/runtime bundling remain open |
| JS/WASM facade | Later | Real browser delivery is not an alpha0 gate unless scope changes |
| Release metadata | Not cut | No v1.0.0a0 tag; core CMake version is 0.1.0 and Python currently builds as 0.3.1a1.dev8 |

Current validation performed in this review:
- mpds-core: fresh incremental native build succeeded; **19/19 CTest tests passed**.
- mpds-python: rebuilt and reinstalled the extension in the Pixi environment;
  **32/32 Python tests passed** on CPython 3.14 after synchronous codec flush migration.
- WASM/WebCodecs targets compiled in the existing Emscripten build; actual browser
  runtime validation remains a separate gate.
- Python compileall and git diff --check passed.
- These results are local Linux x86-64 evidence only. CUDA/Jetson, macOS,
  Windows and browser validation were not performed in this pass.

### Recommended alpha0 exit gates

1. Preserve the existing stateful codec interfaces. Add stateless video helpers
   only if a real implementation needs them.
2. Keep stateful data decoder replay out of alpha0; document that only
   independently decodable data formats are supported.
3. Preserve the synchronous Python codec flush contract; no runtime
   `asyncio` dependency.
4. Implement and test the `Dataset(BaseDataset)` Python facade: implement
   the BaseDataset protocol methods using core, and validate only the
   corresponding user-facing mixin behaviors. Do not add a separate
   `ProtoDataset` implementation or promise compatibility for internal
   Cython modules.
5. Freeze the Python/core boundary and document the supported datatype/codec
   matrix, including unsupported scalar types.
6. Complete the current-tree CUDA/Jetson validation matrix or explicitly scope
   those platforms out of alpha0.
7. Run clean installed-package tests on each supported alpha0 platform.

**Assessment:** substantial core and Python foundation is in place, and local
test suites are green. v1.0.0a0 is not ready to tag until the core-backed
`Dataset(BaseDataset)` facade, applicable target hardware validation and
installed-package/release checks are complete. Stateful data decoding is
explicitly deferred.
