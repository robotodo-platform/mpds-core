# Python Dataset bindings: feasibility and API evaluation

**Status (3 November 2026):** M3a video-only Python Dataset/Image proof of
concept implemented and validated on native x86 Linux. Full `mpds-python`
integration and performance claims remain gated on core validation.

## Recommendation

Keep the Python Dataset API in Python and bind the C++ Dataset as a thin native
engine. The extension should expose the V2 schema/value types and the
low-level operations needed by the Python facade; it should not reimplement
Python slicing, lazy views, interpolation, pandas conversion or display.

Use **pybind11** for the first binding. Its NumPy/buffer integration and
exception/type-caster ecosystem are a better fit than hand-written CPython
wrappers. Nanobind is a reasonable alternative if extension size or binding
overhead becomes measurable, but neither is currently installed in the
mpds-python development environment. Binding-call overhead is unlikely to
matter beside MP4 I/O and codec work.

Use CMake as the native build authority and evaluate scikit-build-core as
the Python wheel backend. The current setuptools-only package would otherwise
need a custom CMake build_ext implementation. The separate
mpds-core/mpds-python repositories also need an explicit source dependency
for wheel builds (prefer a pinned submodule or equivalent reproducible source
checkout; do not copy the C++ implementation into the Python package).

## Existing Python API

The supported mpds package exports MPDataset from mpds.dataset.stdv1.
Its generic layer provides:

- create/open, close and context-manager lifetime;
- metadata, shape and per-column count;
- lazy coordinate/column selection through dataset indexing;
- exact point access, column sequences and timelines;
- append, traversal, timestamp/data enumeration and iteration;
- interpolation and conversions to dictionaries, lists, NumPy and pandas.

The experimental mpds_next.dataset.MPDataset is not a V2 binding target:
it still writes schema version 1.1.0 and uses the Python handler factory.
Neither Python implementation can be connected to the V2 core by simply
replacing its PyAV reader/writer. Preserve the useful high-level Python
semantics, but migrate its schema and storage implementation to V2. Do not
add a V1 metadata translator or revive handler dispatch.

## Fit with the current C++ Dataset

| Python capability | Current C++ support | Binding implication |
|---|---|---|
| Open/create MP4 Dataset | Yes, V2 DatasetSpec | Direct native call |
| Exact point read / write | Yes | Map to read / write |
| Previous-sample lookup | Yes | Useful low-level primitive; Python interpolation remains a facade concern |
| Batch reads | Yes | Direct native call |
| Enumerate stored samples | Yes, read_range | Directly maps to timestamp, column and value datums |
| Per-column counts | No Dataset method | Add a cheap Dataset query backed by MP4 sample indexes |
| Per-column coordinate ranges | No Dataset method | Add a cheap Dataset query; do not scan/decode all values |
| Lazy selection/views | No | Implement in the existing Python generic layer |
| Interpolation / resampling | No | Keep in Python |
| Implicit append timestamps | No | Define V2 time-base defaults and per-column clock progression |
| NumPy/Image/Tensor video values | Partial | Requires ownership-safe conversions; no generic data-codec contract is needed |
| Python file-like objects | No adapter | Add a FileIO bridge after path-based binding works |

Dataset.read_range is the closest native primitive to Python traverse: it
returns one stored sample as (timestamp, column, value), without grouping
samples from different columns into rows or generating synthetic timestamps.
The iterator lazily merges per-track presentation-order cursors rather than
allocating and sorting a second full copy of every timestamp. Python can
build row-oriented enumerate behavior in its existing facade when needed.

read returns a sparse row when some columns have no sample at the requested
time. The Python facade must retain the existing missing-key contract:
point access to a missing coordinate or requested column raises KeyError;
it must not expose a synthetic None value. Translate C++ errors deliberately
rather than relying on pybind11's default std::out_of_range mapping.

The current write(timestamp, row) accepts one timestamp for the supplied
columns. Python append(..., time=None) advances each feature according to
its own clock. This can be implemented in the facade by tracking per-column
write positions and issuing one-column writes, but the V2 default time-base
policy must be explicit first. CreateOptions already provides runtime
per-column timescale overrides; they do not belong in DatasetSpec.
The existing mp_use_device context manager configures PyAV through global
class state. The C++ binding should resolve device/backend preferences into
per-Dataset runtime codec options at create/open time, outside persisted
metadata, rather than reproducing mutable global codec state.

## Native/Python boundary

Expose a small synchronous Python wrapper over the C++ coroutine API:

- Dataset.create/open, spec, write, read, read_batch, read_range and close;
- V2 DatasetSpec (video ImageSpec only), CreateOptions/OpenOptions, Fraction,
  Image and Tensor;
- context-manager support and a Python iterator that owns its Dataset for the
  iterator's full lifetime.

The current Python API is synchronous, so Task.get() is an appropriate
initial bridge. Release the GIL while waiting for native work. Do not expose
the custom C++ Task type as an apparent asyncio coroutine. The C++ Dataset
admits overlapping reads and ordered concurrent write submissions. The
synchronous wrapper can continue to use Task.get() at the Python boundary;
do not add Python-side serialization or a second scheduling layer.

Start with filesystem paths. A Python file-object adapter is feasible because
FileIO is offset-based, but it must implement seek/read/write/truncate/flush
with correct GIL acquisition from native executor threads. It should not be
mixed into the first binding milestone.

For NumPy, Tensor already represents dtype, shape and signed byte strides,
and Buffer.wrap can retain an external allocation owner. A zero-copy
NumPy bridge therefore fits the existing ownership model, but its owner
release must safely acquire the GIL even when the final reference is dropped
on a native worker thread. Image conversion must preserve plane layout and
strides. CUDA/other device arrays should use DLPack or a device-aware owner;
do not silently copy device values through CPU memory.

## Dependencies for full mpds-python integration

1. **Finalize the video-only codec/Dataset contract.** Dataset currently
   accepts only ImageSpec columns and rejects scalar/array/Bytes columns.
   It directly uses the single VideoEncoder/VideoDecoder lifecycle and
   MP4's encoded-sample boundary. A generic data-codec registration contract
   is **not** a prerequisite for the video performance engine.
2. **V2 Python schema.** Replace the V1 features metadata model with the
   ordered V2 DatasetSpec (columns and DType). Keep runtime codec/device
   choices and per-column MP4 timescales outside the persisted schema.
3. **Video values.** Expose Image/Tensor with ownership-safe NumPy transfer
   and explicit image pixel layout. Do not expose scalar/array/Bytes Dataset
   values as round-trippable while their codecs remain deferred.
4. **Dataset query surface.** Add per-column count and coordinate-range
   queries so Python count, shape and timelines do not materialize or
   decode the whole Dataset.
5. **Packaging/runtime.** The CMake project currently builds a static
   mpds_core library, has no Python module/install target, and does not set
   up a Python extension build. The Python project uses setuptools and has no
   pybind11/nanobind/scikit-build dependency. A native extension target must
   be position-independent when linked into a Python module.

GStreamer is a further deployment constraint: native Jetson hardware
acceleration depends on the host's NVIDIA GStreamer plugins. A single
platform-independent wheel cannot bundle those plugins. Keep system
GStreamer/provider selection separate from Python API design and validate
the target installation model before promising universal wheels.

## M3a: immediate native Dataset proof of concept

**Goal (achieved):** One real, runnable Python program creates a V2 MP4 video Dataset,
writes timestamped Images, closes, reopens and reads exact timestamps. Focus
only on `Dataset.create/open/read/write/close` and the `Image` class. Do not
wait for M1/M2 to finish this limited proof.

**Build boundary:** Add one optional CMake pybind11 extension under
`bindings/python/`, linked to the **existing** `mpds_core` target. Keep this
in the `mpds-core` repo initially, importable from the build environment;
do not change `../mpds-python`, migrate its handlers or introduce wheel
packaging yet. Check PIC compatibility of both `mpds_core` and the linked
static GPAC archive before adding any build workarounds. Keep pybind11 as an
opt-in Python build dependency, not a base C++ dependency; no NumPy yet.

**Bound surface (implemented):** `Dataset.create(path, spec)`, `Dataset.open(path)`,
`write(timestamp, row)`, `read(timestamp)` and `close()`. Bind the `Image`
class for packed `bytes` input/output (`Image(width, height, format, data)`
and `to_bytes()`). Expose the minimum V2
`DatasetSpec`, `ImageSpec`, `PixelFormat`, and `Fraction` types required by
those methods; preserve ordered video columns, sparse rows and exact rational
timestamps. Defer `read_batch`, `read_range`, iterators, other read modes,
general Tensor bindings, advanced runtime codec options and the nonvideo
datatype variants. Do **not** bind codecs, GPAC, container tracks or schedulers.
Keep `bitrate` and `framerate` names unchanged wherever they occur.

**Pixel boundary:** Use the existing C++ `Image`, not a parallel Python
video-frame type. The first supported case accepts packed RGB Python `bytes`
and copies them into owned native image storage. `to_bytes()` produces a
packed copy; it is not zero-copy. No NumPy dependency, plane bindings, hidden
conversion or device transfer is involved. Strided arrays and zero-copy
access remain deferred.

**Scheduling and lifetime:** The Python API is synchronous because that is
the current Python-facing use case. The wrapper invokes C++ `Task::get()`
only on the calling Python thread, releases the GIL while waiting and uses
Dataset's existing native serial executor. Do not add another queue,
thread pool, coroutine adapter or duplicate Dataset path. Native Dataset
supports overlapping reads and ordered concurrent write submissions;
the Python wrapper remains a synchronous boundary and adds no separate
Python-side locking or scheduling policy. Returned Image planes must outlive
Dataset close.
Close deterministically; never finalize an unfinished writer silently in
destructors.

**PoC usage (implemented):**

```python
from mpds_core import Dataset, DatasetSpec, ImageSpec, PixelFormat, Image, Fraction

h, w = 64, 64
spec = DatasetSpec(columns=[("video", ImageSpec())])
ds = Dataset.create("video.mp4", spec)
for i in range(8):
    pixels = bytes([32 + 20 * i]) * (h * w * 3)
    ds.write(Fraction(i, 25), {"video": Image(w, h, PixelFormat.RGB, pixels)})
ds.close()

ds = Dataset.open("video.mp4")
first = ds.read(Fraction(0, 25))["video"]
assert first.width == w and first.height == h
assert len(first.to_bytes()) == h * w * 3
ds.close()
```

**Validation:** Optional pybind11 module linked successfully against the
existing PIC-enabled `mpds_core` and GPAC static archive. The real Python
H.264 video demo writes and reads eight timestamped frames; assertions cover
pixel contents (lossy tolerance), column identity, unknown columns,
use-after-close and returned Images surviving Dataset close. The native
hello-world and full native CTest suite also passed (20/20).
This is a native x86 test only, not a Python performance comparison or a
Jetson/browser validation.

**Implementation order:** (1) optional extension build/PIC check; (2)
minimal Fraction/V2 schema and Image plane conversion; (3) direct Dataset
methods with GIL/lifetime safety; (4) executable Python MP4 round-trip and
focused failure/lifetime tests; (5) evaluate measured boundary overhead.
Stop for discussion if the existing C++ API proves insufficient; do not add
parallel native/Python storage paths to satisfy the demo.

## Suggested implementation order

1. Complete the limited M3a Python Dataset proof above **now**, without
   broadening scope to Python facade compatibility or distribution.
2. Continue M0/M1 video/MP4 correctness and M2 Dataset-level performance
   gates in parallel; do not infer their completion from a working binding.
3. After those gates, extend ownership-safe Fraction, NumPy Tensor and Image
   conversions where the real Python facade requires them.
4. Add minimal per-column count/range queries only when the Python facade
   needs them; settle the video implicit-append timestamp policy explicitly.
5. Implement a thin V2-backed Python MPDataset video adapter and run
   relevant video Python API tests against it.
6. Add file-like IO, device selection, DLPack and packaging after
   the basic path is correct.

The binding lives in `bindings/python/module.cpp`; the two-column notebooks
are `workspaces/python_dataset.ipynb` and
`workspaces/python_cuda_dataset.ipynb`; the executable integration test is
`bindings/python/tests/dataset_test.py`. No changes to `../mpds-python` and no wheel
packaging were made. Extending the Python facade is a separate decision.
