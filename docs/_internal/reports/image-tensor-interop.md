# P0 — Image / tensor interoperability

**Status (4 November 2026):** CPU phase implemented and verified; CUDA
framework interop remains P0 and unfinished. `Tensor` is now a thin value
over DLPack 1.0 managed metadata/ownership, without tensor operations.
`Image` is the virtual interface, with `TensorImage` as its tensor-backed
implementation and GStreamer/WebCodecs native implementations. There is no
`Image::from_tensor()` factory. `Image::tensor()` returns one tensor and converts planar CPU images to RGB24;
zero-copy applies only when the pixel layout is compatible. The Python
binding exposes CPU DLPack and read-only buffer views. The existing NVIDIA
NVENC/NVDEC tests still pass; those tests do **not** prove CUDA DLPack
import/export or stream safety. See [R3](../dev-plan-r3.md).

## Existing solutions

| Technology | Suitability | Decision |
| --- | --- | --- |
| [DLPack](https://dmlc.github.io/dlpack/latest/c_api.html) | Minimal C ABI for dtype, shape, element strides, CPU/CUDA device, ownership and read-only flag; NumPy/PyTorch/CuPy use it. **Not** a compute/allocator API; CUDA streams require producer/consumer coordination. | **Preferred core interop format** (`DLManagedTensorVersioned`), not a homegrown tensor class. |
| [nanobind `ndarray`](https://nanobind.readthedocs.io/en/latest/ndarray.html) | Convenient CPU/CUDA Python-framework exchange, but binding-specific; it does not synchronize CUDA streams on export automatically. | Used by the optional Python bindings, not the core datatype. |
| [LibTorch / ATen](https://docs.pytorch.org/cppdocs/api/aten/creation.html) | Full CPU/CUDA tensors and `from_blob` external storage views. | Reject as a mandatory core dependency: unnecessary runtime/toolchain cost and unsuitable for the WASM backend. |
| [Kokkos View](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/View.html) | Reference-counted CPU/CUDA arrays and parallel execution. | More infrastructure than needed for interchange; no reason to impose a compute framework. |
| `std::mdspan` / xtensor | Lightweight CPU multidimensional views/operations. `mdspan` does not own storage or handle device streams; xtensor is not a universal CUDA exchange mechanism. | Not sufficient as the interop contract. |

**Important limitation:** DLPack describes memory, not synchronization or
format conversion. A `DLManagedTensorVersioned` must retain its original
allocation until its deleter is called. DLPack strides are **in elements**,
whereas current MPDS `Tensor` uses **byte strides**. Python's
`__dlpack__(stream=...)` must coordinate CUDA producers/consumers; a bare
capsule alone cannot establish stream ordering. CUDA tensors may be mutable
even when the source image was immutable, so exports must declare/read and
test consumer behavior instead of promising enforced immutability.

## Remaining implementation work

1. CUDA DLPack ownership and stream synchronization are not implemented or
   validated; `TensorImage(Tensor, PixelFormat)` currently accepts CPU tensors.
2. CPU planar formats produce one RGB tensor; native CUDA planar conversion
   still needs a GPU-resident conversion path.
3. `decoder_pipeline()` unconditionally appends `cudadownload` for NVDEC.
   The current native Dataset decoder therefore **cannot expose GPU frames**
   without a codec-side change, regardless of the tensor API.
4. `TensorImage` currently wraps CPU `Buffer`; GPU input from a Torch/CuPy tensor does
   not yet create a native `GstSample` / CUDA allocation with correct ownership.
5. `Buffer::wrap()` can mark device pointers but does not carry producer
   stream ordering, CUDA context lifetime or an allocator protocol. Treating
   a pointer and a `Device` as sufficient would be unsafe.

## Proposed minimal ownership boundary

- **Retain the `Tensor` name** as a lightweight runtime value for Images and
  future tensor-valued Dataset columns. Replace its hand-written dtype
  parsing, indexing, slicing, transposition, cloning and equality machinery
  with DLPack-compatible metadata, allocation ownership and interop. Avoid a
  second tensor representation, execution framework or compatibility path.
- **`Image::tensor()` returns exactly one tensor.** For compatible CPU/CUDA
  RGB24/GRAY8 images, return a borrowed, ownership-safe uint8 HWC/HW view
  without copying. For YUV420P/NV12, convert to a **single RGB24 HWC tensor**;
  a new allocation is expected and acceptable. WebCodecs' RGBA-backed frames
  likewise require conversion to the requested representation when needed.
  Do not expose multiple plane tensors as the public `.tensor()` result.
- The **image/codec backend** owns color conversion (including applicable
  colorimetry, range and strides). `Tensor` and Dataset do not interpret YUV
  formats or implement image conversion. Native GStreamer should use its
  converters rather than MPDS-side per-plane conversion code.
- Preserve the source device when converting where supported (e.g. CUDA YUV
  to CUDA RGB). Allocating a converted tensor is allowed, but a silent GPU
  to CPU download is not. When a valid output cannot be produced on the
  requested device, fail explicitly instead of claiming zero-copy.
- DLPack import/export is a separate operation on `Tensor`, owning the
  `DLManagedTensorVersioned` handle/deleter correctly. An exported view may
  be borrowed or newly allocated depending on `Image::tensor()` conversion;
  DLPack itself does not convert pixel formats.
- Import compatible external CPU/CUDA DLPack tensors as images while retaining
  the foreign allocation; reject unknown dtype, device index, layout or
  access synchronization rather than copying implicitly. Explicit device
  selection remains `Device{DeviceType::CUDA, index}`; no `input_memory` field.
- On native GStreamer, keep raw CUDA samples GPU-resident and map with
  `GST_MAP_CUDA` (not CPU mapping); retain `GstSample` and its allocation.
  GStreamer 1.24+ offers `gst_cuda_allocator_alloc_wrapped()` for external
  device memory. Backend GStreamer code owns caps/pitch, CUDA contexts and
  stream synchronization; the Dataset layer does not.
- Python: use the standard buffer protocol/NumPy for read-only CPU views,
  and `__dlpack__`/`__dlpack_device__` for CUDA framework exchange. A
  PyTorch/CuPy consumer may not enforce an immutable image contract;
  specify borrowed read-only usage and an explicit copy when mutation is
  needed. Do not silently upload/download in `__array__`.
- WebCodecs remains CPU-backed; its RGBA source cannot be exported as RGB24
  without conversion, and this allocation is allowed by the `.tensor()`
  contract. No misleading zero-copy claim.

## P0 validation gates (x86/RTX 4060; Jetson deferred)

1. CPU: NumPy and C++ RGB24/GRAY8 producer/consumer pointer identity on
   compatible layouts, strided rows, dtype/shape/stride preservation,
   read-only behavior and lifetimes after closing Dataset or freeing the
   original Python object.
2. CUDA import: explicit indexed GPU selection, Torch/CuPy tensor-to-NVENC
   with **no host staging**, verified pointer ownership and nondefault CUDA
   stream ordering. Test unsupported strides and cross-device failures.
3. CUDA export: NVDEC GPU output (remove mandatory `cudadownload` for a
   GPU-output configuration), pointer identity when no pixel conversion is
   needed, stream synchronization and tensor lifetime after pipeline teardown.
4. Planar YUV420P/NV12: verify a **single RGB24 tensor** with correct decoded
   pixels, shape, ownership and conversion behavior, including odd/unsupported
   geometry and explicit error paths. Verify that conversion does not
   silently change device and does not claim to be zero-copy.
5. Exercise CPU/CUDA frame alternation, B-frame reorder, exact PTS/DTS,
   independent seek, cancellation, leak/double-free resistance and CUDA
   concurrency with fatal-critical diagnostics. Benchmark Dataset-level
   end-to-end throughput and device transfers; zero-copy must be observed,
   not inferred from API names.
6. Keep the Emscripten build working without CUDA or Python dependencies.
   WebCodecs, Python and CUDA each have focused tests before old interfaces
   are deleted. Do not claim Jetson/NVMM support without testing it.

**Decision gate before breaking source edits:** keep one thin `Tensor` runtime
value and DLPack as its interchange contract; `Image::tensor()` returns one
tensor, converting planar formats to RGB24. Decide whether decoder
`device=CUDA` implies GPU-resident output or needs a separate explicit output
device (not `input_memory`). The current API cannot claim GPU-output parity.

**Feasibility:** RTX 4060 has GStreamer 1.28.8 and CUDA headers on this host;
the installed GStreamer CUDA header supplies `GST_MAP_CUDA`,
`gst_cuda_memory_get_stream`, `gst_cuda_memory_sync`, and
`gst_cuda_allocator_alloc_wrapped`. A standalone CUDA map prototype could
not be built in the currently installed development environment because the
CUDA headers require missing `GL/gl.h`; this is a development-header blocker,
not evidence that runtime interop fails. No GPU zero-copy interop test has
yet passed.
