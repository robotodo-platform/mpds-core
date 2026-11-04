# Enhancement Proposal: On-Demand GStreamer Image Reformat

**Priority:** P2 — deferred; not a P0 correctness or performance blocker.
**Status:** Proposal only — 4 November 2026. No implementation authorized.

**Separate from P0 `Image::tensor()`:** `.tensor()` returns one tensor,
converting I420/NV12 to RGB24 when necessary (copy/allocation permitted).
The reformat proposal would instead return another `Image` in a requested
pixel format. Do not implement two conversion engines; reuse backend-native
conversion facilities if this P2 feature is eventually justified.

## Goal

Eventually support `GStreamerImage::reformat(PixelFormat target)` for both CPU
and hardware-resident frames without making Image responsible for pixel
conversion or introducing a generic conversion framework.

## Proposed contract

- Return a new immutable `GStreamerImage`, leaving the source unchanged.
- If the requested format already matches, reuse the existing `GstSample`;
  do not copy pixels.
- Preserve dimensions, relevant colorimetry, and **source memory domain**
  by default. Never silently download CUDA/NVMM frames to CPU.
- Fail explicitly when the backend cannot convert to the requested format
  while honoring those constraints.
- Do not add `to_bytes()`, `tensor()`, DLPack, or a general image-converter
  interface as prerequisites.

## Implementation direction

- Keep `GStreamerImage` as a native `GstSample` owner; obtain format and
  memory features from negotiated `GstCaps` / `GstVideoInfo`.
- Implement a **single backend-local conversion path** using native
  GStreamer elements, e.g. `appsrc -> converter -> capsfilter -> appsink`.
  Select the converter by actual memory capabilities:
  `videoconvert` for system memory, `cudaconvert` for
  `memory:CUDAMemory`, `nvvidconv` for supported Jetson NVMM paths.
- Keep input/output caps memory features explicit, retain the source
  allocation until conversion consumes it, and reuse the GStreamer CUDA
  context when applicable. Probe the actual installed element's caps:
  supported formats differ across hardware, plugins, and driver versions.
- Reuse native `GstBuffer` memory for input where supported; format
  conversion may allocate new output storage **within the same memory
  domain**. Do not describe format conversion itself as zero-copy.
- For occasional image conversion, a temporary pipeline may suffice.
  For repeated streaming conversions, use a converter in the existing
  stream pipeline rather than creating a pipeline per frame. Do not
  introduce caching, parallel conversion modes, or converter classes
  without measured need.
- `gst_video_convert_sample()` is a possible CPU convenience but does
  not by itself supply the unified CUDA/NVMM path. Prefer one native
  conversion mechanism unless a second path has a demonstrated benefit.

## Acceptance criteria (when prioritized)

- CPU RGB24/Gray8/I420/NV12 conversions, including padded source strides.
- CUDA-to-CUDA and NVMM-to-NVMM conversions for the **supported** format
  combinations on available NVIDIA/Jetson hardware.
- Identity conversion shares the original sample; resulting images retain
  correct ownership after source/pipeline teardown.
- Assert actual output caps features and buffer memory domain, not just
  successful encode/decode. No implicit CPU fallback or upload/download.
- Verify colorimetry, unsupported-format errors, cancellation, and repeated
  conversions. Measure one-shot latency and Dataset-level cost only when
  implementing this feature.

**Out of scope:** Cross-memory-domain reformat requests, GPU-to-CPU export,
generic Image dispatch, DLPack, and a public memory-domain API. Revisit each
only if an actual consumer requires it.
