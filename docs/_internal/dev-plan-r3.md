# Development Plan R3

**Goal:** Close the functionality gap with the currently shipped
`mpds-python` `MPDataset` implementation (`packages/mpds/dataset/stdv1.py`)
using `mpds-core` as the native engine, and validate the resulting Dataset
workflows on CUDA and Jetson. Preserve the useful Python API and behavior,
not the V1 storage implementation or handler architecture. The V2
`DatasetSpec` remains the only native metadata contract. JS/WASM delivery,
general performance tuning and unrelated enhancements follow this work.

**Current API boundary — 17 November 2026:** Core now owns runtime Value
read selection/modes, batch and range primitives; codec plugins retain their own
serialization/default policy. Registrations live with codec modules. Detailed
working notes are maintained outside the repository in the shared workspace
devdocs. The archived `todos/packages/mpds` facade is reference material, not
current API parity.

**v1.0.0a0 scope correction — 17 November 2026:** The intended user-facing
Python interface is `class Dataset(BaseDataset)`. Its only required native
implementation is the small BaseDataset protocol, forwarded to mpds-core;
BaseDataset owns user-facing mixins (selection, views, iteration, conversion,
display). The current mpds-python modules are internal binding/codec
surfaces, not additional frozen public APIs. The contract is in
`packages/mpds_generic/dataset/protocol.py` (`DatasetLike` and the V2
`DatasetSpecV2` TypedDict); the archived `todos/` code is reference material.
The public `Dataset(BaseDataset)` facade is not yet implemented. No independent `ProtoDataset` layer is
required. Stateful data decoder seek/replay is deferred: the alpha supports
currently used independently decodable data codecs only.

**Status — 11 November 2026:** M0 API consolidation and the MP4 video/data
sample contracts are in place. The native x86 build passed **24/24 configured
CTest cases**, including Python Dataset and JSON Dataset tests; this build does
not enable NVIDIA hardware tests. M3a's Python binding has Image and JSON Object
round-trip coverage. The schema JSON was simplified to string types and
name-keyed columns; the latest targeted native CTest run passed 19/19 tests.
This is native test evidence, **not** mpds-python feature parity or current
Jetson/CUDA verification. Earlier hardware and browser results in
[platforms.md](platforms.md) are configuration-specific historical evidence.

**Interop implementation checkpoint:** The core DLPack-capable CPU/CUDA image
path exists. **Current-tree validation of supported native CUDA/Jetson media
paths remains P0.** Advanced Python CUDA/DLPack stream interoperability is an
enhancement outside M1. `Image::tensor()` returns one tensor and may convert
pixel formats, but must preserve zero-copy for compatible layouts. See
[interop evidence](reports/image-tensor-interop.md).

## Immediate priorities — Python parity and hardware validation

1. **P0 — Python public facade (M3b + M5).** Implement
   `Dataset(BaseDataset)` with BaseDataset protocol methods backed directly
   by the native Dataset binding. BaseDataset supplies the user-visible mixins;
   test their behavior through the facade, not internal modules. No
   independent `ProtoDataset` implementation or broad legacy `MPDataset`
   port. Native correctness and V1 compatibility belong in core; do not
   carry over the PyAV/handler pipeline.
2. **P0 — CUDA and Jetson validation (M0.5 + M1).** Exercise *current-tree*
   C++ and Python Dataset create/write/close/reopen/read, exact timestamps,
   random seeks and supported CPU/GPU Image ownership on available RTX CUDA
   and Jetson hardware. Advanced Python CUDA/DLPack stream interoperability is
   not an M1 gate. Report support by device, BSP, GStreamer version, codec and
   pixel format. Distinguish known upstream failures from MPDS regressions;
   do not add device-specific workarounds.
3. **P1 — Packaging required for parity testing (M6).** Validate the actual
   installed Python/native package and its GStreamer dependencies on target
   systems; stabilize broader distribution after parity and hardware gates.

**Parity inventory (current `mpds-python` public implementation):**

| Behavior | Current mpds-core / proof-of-concept | Next work |
| --- | --- | --- |
| Video/Image + JSON Object read/write | Native and Python PoC round-trips | Python API equivalence and hardware validation |
| Tensor/NumPy and ArrayCodec data tracks | Native ArrayCodec plus Python NPY plugin; CPU DLPack binding | Validate remaining facade and platform requirements |
| Schema/metadata and per-column configuration | V2 `DatasetSpec`, runtime backend options | Expose consistent Python schema and device/codec choices |
| Explicit timestamps and optional implicit `append` time | Explicit timestamp `write` only | Keep exact timestamp writes; decide implicit per-column timestamp progression separately. Deprecated interval-based `append` is not supported |
| `get`, selection, views, sparse column access | Native `read` exact/previous; thin Python PoC | Complete Python facade and matching missing-value errors |
| `traverse`, iteration, count, timeline, time bases | Native batch/range primitives exposed through Python | Count/coordinate queries and convenience views remain separate facade work |
| Interpolation, NumPy/pandas conversions, display | Python-side functionality in existing implementation | Reuse/adapt Python-level conveniences; no C++ equivalents |
| Path and file-like resource handling | Native path/FileIO; Python PoC path only | Validate required file-like I/O and lifetime behavior |

**Immediate exit gate:** The new Python facade passes representative
equivalence/round-trip tests for the supported feature set and the current
native Dataset passes explicit CUDA and Jetson test matrices. Unimplemented
features and unsupported hardware combinations are reported, not silently
reclassified as working. A successful x86 CTest run alone is insufficient.

**After these gates:** JS/WASM facade (M3c), comprehensive distribution (M6),
remaining performance parity/tuning (M2) and non-blocking enhancements.

## Milestones

| Priority / milestone | Scope | Exit criterion |
| --- | --- | --- |
| **M0 — mostly complete** | Core API/architecture | One Dataset engine and codec/container contract; native tests |
| **P0 — M3b, active** | Public `Dataset(BaseDataset)` facade | BaseDataset protocol delegated to core; user-facing mixin behaviors validated |
| **P0 — M5, partial** | Fill nonvideo functionality gap | Tensor/array data formats and corresponding Python round-trips |
| **P0 — M0.5 + M1, active** | Current-tree CUDA and Jetson validation | Device-specific end-to-end correctness and ownership matrix |
| **M3a — PoC passed** | Minimal Python Dataset binding | Image and JSON Object native round-trips |
| **M1 — ongoing** | Core correctness for supported operations | Native round-trips, seeking, EOS, error handling |
| **P1 — M6, partial** | Python/native packaging for validation | Installed-package round-trips on CUDA/Jetson and development hosts |
| **Later — M3c** | Deliver mpds-js binding | Usable JS/WASM Dataset API using the same C++ implementation, verified in a real browser |
| **Later — M6** | Broader packaging/distribution | Reproducible C++, Python, JS/WASM releases |
| **M4 — P1 — completed 6 November 2026** | Add Dataset concurrency where needed | Overlapping reads on one Dataset, ordered concurrent write submissions, parallel direct encoders; no live read/write of unfinished MP4 |
| **Later — M2** | Performance parity and tuning | Matched PyAV/TorchCodec baselines; address measured overhead without relaxing correctness |

### M0 — Current consolidation and API gate

- [x] Remove V1 metadata, `FeatureInfo`, legacy Dataset overloads, user-supplied
  codec factories and duplicate encoder/decoder paths. Keep one Dataset path
  supporting video `Image` and JSON `Object` columns; additional value types
  remain separate P0 work.
- [x] Consolidate `Dataset::create(path/FileIO, CreateOptions)` and
  `Dataset::open(path/FileIO, OpenOptions)`. Both option structs remain C++20
  aggregates, with runtime backend choices excluded from persisted metadata.
- [x] Keep one `VideoEncoder`/`VideoDecoder` backend lifecycle each and the
  direct typed `DataEncoder`/`DataDecoder` interfaces. Select codecs with
  Dataset-local `make_encoder()`/`make_decoder()`, removing the redundant
  `av_codec.cpp` selector implementation. Resolve schema defaults before
  factory invocation; support only `json`, `gstreamer:<plugin>`, and
  `webcodecs:<codec>`. Factories do not accept `DType`. Backend factories only
  construct; remove `codec_family()`, hardcoded codec hints, unqualified codec
  aliases and redundant resolver tables. Backends own defaults and negotiation;
  `EncodedSample::config` supplies MP4 codec identity.
- [x] Remove redundant `Dataset::open_impl`/shared-options allocation.
- [x] **Dataset ownership cleanup (5 November 2026):** Create MP4 tracks eagerly;
  use a container-managed 1,000,000-tick default with optional per-column
  override and exact timestamp validation. Remove inferred track clocks,
  `pending_zero`, `Dataset::Impl`, the duplicated ordered-column list, and
  `read_impl(..., nested)`. Put presentation-index searches and decode-start
  selection in MP4Container; keep decoder progression, reordered video output
  and cancellation in `MP4TrackDecoder` (`src/container/mp4_track_decoder.*`).
  The same per-track reader dispatches JSON data decoding without a parallel
  reader hierarchy. Extract per-track encoder configuration, timestamp
  ordering, sample draining and flush into `MP4TrackEncoder`
  (`src/container/mp4_track_encoder.*`); remove Dataset's duplicate encoder,
  encoder-options and last-written maps. Keep MP4Container responsible for
  sample persistence and indexing. No generic A/V reader framework or codec
  registry is warranted: the per-track classes directly handle the existing
  typed video/data codec variants. Image validation stays in `dataset.cpp`,
  without a separate forwarding header. Dataset owns only schema, columns,
  row assembly, writer validation and lifecycle. Retain the operation guard and
  writer-failure state: coroutines can suspend, and a partially failed writer
  cannot safely finalize. Native CTest: 24/24 after final refactor.
  Alternating x86 Release `co_await` open/one-random-read comparisons against
  the pre-cleanup binary found B=0 medians ~1.75 -> 1.58 ms (seven rounds),
  and B=2 ~1.761 -> 1.775 ms (15 rounds). Trial variation is substantial;
  no consistent regression was established. Actual Jetson and browser
  verification remain separate platform gates.
- [x] Make both `ImageSpec` fields optional. Preserve only declared constraints
  in metadata, configure encoders from the first frame, and let decoders select
  their output format when unspecified. Empty-track persistence remains a
  codec/container responsibility ([TODO](todos/empty-video-track-persistence.md)).
- [x] Preserve backend-native GstSamples. Derive negotiated GStreamer
  codec identity through pbutils rather than manual RFC 6381 formatting;
  preserve sample-entry distinctions and avoid synthetic codec defaults.
- [x] **11 November 2026: remove Dataset-owned SerialExecutor.** Dataset and
  track adapters no longer require a schedule; native GStreamer owns its
  deferred task dispatch and browser WebCodecs uses its event loop. Synchronous
  GPAC/FileIO operations remain synchronous. Native CTest 19/19 and 25 repeated
  concurrency/event-cancellation tests passed; Release CPU Dataset reads are
  modestly faster in the small tested workload. The fresh Python binding passes
  video/JSON round-trips and concurrent readers; real Chromium and Firefox each
  pass 20 browser cases with HEVC skipped. Targeted ASan/UBSan pass, and targeted
  TSan passes with explicit upstream dependency suppressions. CUDA/Jetson and
  the full mpds-python facade remain unverified. See
  [validation report](reports/dataset-executor-removal-2026-11-11.md).
- [x] Isolate the GCC 12 coroutine invalid-free outside MPDS: a temporary
  aggregate containing `std::unordered_map` passed to an awaited operation
  causes a bad free even with an ordinary standard coroutine; a named local
  and `std::map` both pass. Retain small, aggregate-initializable
  `std::map` configuration maps until cross-compiler verification warrants
  reconsideration. This is a compiler-portability containment, not evidence
  of a Dataset allocator defect. See [Dataset API review](reports/dataset-api-review.md).
- [ ] Review whether encoder bitrate/framerate preferences should be
  separated further from required stream configuration. Keep the existing
  concrete typed backend factories; no additional hierarchy or adapter.
- [ ] Revalidate the current tree on CUDA and Jetson as part of the P0
  hardware matrix; rerun actual WASM/browser tests before claiming browser
  support for the changed API. Do not claim cross-platform completion from
  native x86 tests.
- [ ] Remove stale contracts/docs as part of every affected change. Avoid
  additional legacy, compatibility, or workaround paths.

### M0.5 — P1.5 Image ↔ tensor interop (zero-copy when compatible)

- [x] Retain a thin runtime `Tensor` type for Image interop **and future
  tensor-valued Dataset columns**, backed by DLPack 1.0 metadata and managed
  ownership. Remove the bespoke dtype parser, indexing, clone and equality
  machinery; no convenience methods duplicate DLPack's descriptor.
- [x] Make `Image::tensor()` return **one** tensor. Compatible RGB24/GRAY8
  layouts yield zero-copy views; YUV420P/NV12 are converted to a single RGB
  tensor, allocating as required. Conversions belong to Image and its codec
  backend, not generic Tensor or Dataset; zero-copy is not universal.
- [x] Implement CPU DLPack import/export with retained allocation ownership,
  including read-only Python buffer views and NumPy zero-copy roundtrips.
- [x] Implement CUDA RGB24 DLPack import/export with retained ownership and
  native `GstCudaMemory` handoff. Verified C++ and CuPy input to NVENC without
  MPDS CPU staging. The Python input boundary calls the producer's standard
  `__dlpack__(stream=...)` and retains the consumer stream; the codec queues a
  cross-context CUDA event dependency on its own GStreamer stream. GStreamer
  CUDA input context, allocator and stream are reused per codec pipeline.
- [x] Preserve native NVDEC CUDA output on the explicitly selected GPU.
  Use GStreamer's `cudaconvert` for RGB24 output in CUDA memory,
  `GST_MAP_CUDA` for DLPack mapping, and retained GstSample ownership.
  **Decoder device/output contract (7 November 2026):**
  `GStreamerDecoderOptions.device` selects both decoding device and decoded
  output memory domain. Explicit CPU means CPU-resident frames; explicit CUDA
  means CUDA-resident frames on the selected GPU. Without an explicit device,
  retain the default CPU output behavior. No separate `output_device` option.
  Reject unsupported CUDA output negotiation rather than silently downloading
  to CPU. Verified on RTX 4060 with CPU default behavior unchanged.
- [x] Python CuPy CUDA RGB24 import/export through nanobind and DLPack.
  Real NVENC/NVDEC Dataset round-trips verify CUDA pointer identity,
  non-default CuPy producer streams, mixed CPU/GPU input, and after-close
  tensor ownership. The CUDA export implements `__dlpack__(stream=...)`
  explicitly because nanobind's default ndarray exporter ignores the
  consumer stream. CUDA events replace context-wide host synchronization.
  A consumer omitting `stream` retains a stream-local blocking fallback.
  CuPy is an optional test dependency.
- [ ] **P1.5 enhancement validation (not an M1 gate):** Retest the current
  Dataset and Python binding on CUDA and Jetson, including stream-aware DLPack
  ownership, mixed CPU/GPU input, device-resident output and frame/timestamp
  identity. Cover PyTorch CUDA when installed, and document untested
  multi-GPU or cross-device behavior rather than inferring support. Synthetic
  stream benchmarks on RTX 4060: event handoff 0.365 µs/call vs idle
  `cuCtxSynchronize()` 0.160 µs/call (3000 iterations); with an unrelated
  128 MiB GPU transfer, event submission 4.82 µs vs a context barrier
  blocking 12.35 ms (5 iterations). These are **not** Dataset FPS comparisons.
  Standalone native CUDA
  NV12/I420 `Image::tensor()` one-shot conversion is not supported;
  NVDEC's GPU-output pipeline performs RGB24 conversion via `cudaconvert`.
  Jetson/NVMM is now an explicit validation target; WASM must not acquire
  CUDA/Torch dependencies.

Source-level contract, evaluated alternatives, feasibility blockers and
acceptance tests: [P1.5 interop enhancement review](reports/image-tensor-interop.md).

### M1 — Video/MP4 correctness and persistence

- [x] **9 November 2026: native Dataset API round-trip gate.** Extend
  `tests/test_dataset/test_dataset_adversarial.cpp` to generate its sole
  in-memory MP4 through `Dataset::create/write/close`. The test verifies
  mismatched per-track GOPs, B=0/B=2, negative DTS, open-GOP recovery,
  VFR, different timescales, nonzero origin, exact/previous/random/batch/range
  reads, full sample counts, frame identity and reopening. It asserts the
  encoded stream actually contains the intended adversarial properties.
  No FFmpeg/FFprobe oracle or additional checked-in fixture is required for
  this Dataset round-trip gate. The focused test and six neighboring native
  tests pass in the current build; remaining M1 items below are still open.
  Non-blocking test-quality follow-ups are backlogged in
  [Dataset seek test hardening](todos/dataset-seek-test-hardening.md).
- [ ] Reverify independent seeking when track keyframe boundaries differ,
  B-frame reorder and exact PTS/DTS identity, open-GOP roll/preroll semantics,
  EOS/delayed output, cancellation, failure recovery and actual sample-entry
  codec descriptions. Support for runtime encoder reconfiguration remains
  deferred unless justified.
- [ ] Verify WebCodecs-originated asynchronous errors, long-stream resource
  limits and unusual frame geometry/color metadata in real browsers. HEVC
  remains unverified on an HEVC-capable browser.
- [ ] **P0:** Retest hardware device ownership, frame mapping and exact
  seek/encode on validated Jetson software/BSP configurations. Thor V4L2 B-frame PTS/DTS
  mapping and Orin R35 trailing-group/picture identity are upstream problems;
  use only independently validated combinations, with no MPDS-side
  timestamp substitution or hidden workaround.
- [ ] Validate external CUDA tensor ownership/synchronization and cross-GPU
  input handling. Mixed CPU/CUDA RGB24 and NV12 input to one NVENC stream,
  including caps renegotiation, is validated on RTX 4060. Run current-tree
  Jetson/NVMM and CUDA Dataset integration tests independently.

### Non-blocking Dataset enhancements (not P0)

- [ ] Async MP4 sample payload I/O, separating GPAC sample metadata from
  storage reads; native and browser providers may complete without threads.
  See [proposal](todos/async-mp4-io.md).

- [ ] Ordinary MP4 schema inference and optional complete schema override in
  `OpenOptions`. See [proposal](todos/dataset-schema-inference-override.md).
- [ ] Failure-safe file creation/atomic commit policy; current path-based
  creation can truncate a target before schema/codec preflight. Specify the
  desired persistence contract before implementation.
- [ ] Empty-track and zero-sample Dataset persistence, plus incomplete-writer
  lifecycle semantics. See [proposal](todos/empty-video-track-persistence.md).

### P1 API and maintainability proposals (not P0)

- [ ] Public header cleanup: independent include compilation, dependency
  reduction, ownership boundaries and a reviewed `Fraction` header relocation.
  See [proposal](todos/public-header-cleanup.md).
- [ ] **Enhancement (later, not P0):** four logical index types: `fraction`,
  `datetime`, `timedelta`, `int`. Datetime/timedelta declare `precision`
  (`s`/`ms`/`us`/`ns`), determining the default per-track timescale. Preserve
  absolute Unix-epoch datetime ticks; `int` uses the same whole-seconds clock
  as `fraction` (`Fraction(value, 1)`). Keep one rational codec/container path. Record
  the future schema contract now, but leave the public Dataset API and parser
  fraction-only until implementation and breaking-change review. See
  [proposal](todos/timestamp-index-types.md).

### M2 — Performance and independent comparison

- [x] **7 November 2026: attribute and reduce 720p CUDA lifecycle overhead.**
  A four-run, same-file TorchCodec 0.10 CUDA comparison found 82 ms
  fresh open+read and 54 ms close on the original MPDS path. Controlled
  context reuse and a small production default per-device
  `GStreamerCudaContext` cache reduce this to **17.4/17.0 ms** fresh
  open+read (B=0/B=2), and **~6.1 ms** close; warm random reads remain
  **6.95/7.15 ms**. Against TorchCodec's native beta decoder, fresh
  open+read remains ~1.36–1.39× slower; its beta backend fails the tested
  non-monotonic random read, so the working FFmpeg CUDA baseline is
  reported separately. Native GStreamer `gst_object_unref` and
  NVDEC/parser initialization explain the remaining GPU lifecycle cost;
  removing it by retaining full decoder pipelines across Dataset
  instances requires an explicit architecture decision, **not**
  an unapproved custom pool.
- [x] **Repeat 720p CPU comparison with verified Orc acceleration.**
  The managed Pixi GStreamer runtime still lacks Orc. With a temporary
  separately built Orc-enabled GStreamer 1.28.8 (properly preloaded
  to override the benchmark's old-style RPATH), MPDS B=0/B=2
  steady RGB decode is **2.04/2.74 ms** versus TorchCodec
  **1.51/2.26 ms**; the unaccelerated MPDS baseline was
  **5.23/5.94 ms**. `perf` identifies the missing Orc conversion
  implementation as the dominant avoidable CPU cost, and libavcodec
  as the main remaining hotspot. Runtime packaging and exact FFmpeg
  version matching remain separate verification gaps. See
  [7 November 720p CUDA/CPU benchmark](reports/torchcodec-parity-2026-11-07.md).
- [x] **Isolate the remaining 720p CPU sequential gap.** A standalone
  GStreamer decoder→RGB converter pipeline, with MPDS completely removed,
  reproduces MPDS's ~2.04/2.74 ms steady B=0/B=2 throughput. Inserting
  the native GStreamer `queue` with one-buffer capacity overlaps decode
  and conversion and improves MPDS sequential reads to ~1.31/2.0 ms,
  but **regresses warm random access 11–16%** and increases teardown;
  the change was reverted. Using the existing `videoconvert n-threads=4`
  property instead improves MPDS sequential reads to ~1.63/2.40 ms
  with little random change, at the cost of 12–17% more total CPU
  time per frame in standalone GStreamer. This was also
  reverted: a hardcoded four converter threads for every stream and
  platform is not a justified default. These are native GStreamer
  pipeline concurrency tradeoffs, not evidence that MPDS needs a
  second execution implementation or a custom decoder pool.

- [x] **8 November: isolate first-read packet overhead and correctness-gate
  native decoder settings.** Matched per-index native FFmpeg interception
  shows that MPDS feeds **four extra B=0 H.264 packets** or **two extra B=2
  packets** on 30/32 fresh random reads compared with TorchCodec.
  The GStreamer `avdec_h264` default uses strict H.264 standards
  compliance on non-live pipelines. On the B=0 fixture that sets
  FFmpeg `has_b_frames=5` despite the Constrained Baseline stream having
  no B-frames, withholding the first output until packet six.
  Direct FFmpeg uses normal compliance and reports zero reorder depth.
  Using GStreamer's native `std-compliance=normal` or
  `thread-type=slice` improves B=0 first-read latency from ~20–22 ms
  to ~14–15 ms, but **both lose the B=2 frame at 0.12 s**
  (127/128 outputs), and MPDS exact reads fail. These test-only
  changes were **rejected**; no per-profile special casing or
  custom/libav packet workaround is permitted without a justified
  correctness-preserving design. CUDA first-read work still sits
  primarily in native parser/NVDEC processing, not warm graph
  construction. See [function-level first-packet investigation](reports/torchcodec-parity-2026-11-07.md).

- [ ] **Upstream GStreamer H.264 initial reorder-depth correction (P0).**
  `std-compliance=normal` eliminates unnecessary B=0 initial buffering,
  but loses an early B=2 frame because the decoder lacks initial reorder
  depth. Preserve strict/default behavior until a correctness-preserving
  upstream fix passes regression and parity benchmarks.
  [Tracked TODO](todos/gstreamer-h264-reorder-depth.md).

- [x] Reproduce and profile the Python two-column first read
  (`python_dataset.ipynb`) on the exact 96x64, eight-frame, two-track H.264
  fixture. Current Debug/Release measurements are ~0.39/0.26 ms for open,
  ~7.44/7.35 ms for the first row, ~0.04/0.016 ms for the next frame, and
  ~0.91/0.89 ms for close. The fresh-process `open + read` timeit has a
  ~12.0 ms first batch and ~7.8–8.2 ms subsequent batches; 10.3 ms is
  consistent with cold/host variance, not a steady-read baseline.
  Controlled Release C++ tests found default `avdec_h264` automatic
  frame-threading decodes all eight frames on both tracks before delivering
  frame zero. `max-threads=1` returns the first frame after three packets per
  track, avoids the flush, and reduces the combined first read from ~7.24 to
  ~5.06 ms. The Python binding cannot currently set this GStreamer property,
  while the C++ benchmark explicitly uses one worker. Do not globally force
  one worker without HD throughput validation; retain lazy initialization
  and decide whether Python needs a typed thread-count option. See
  [Python cold-read profile](reports/python-dataset-cold-read.md).

- [x] Isolate decoder creation, GStreamer state transition and first-frame
  processing in a **Release** build. The older 29–30 October instrumented
  profile reported ~26 ms for the first graph and ~2.7 ms for later ones.
  An **8 November function-level remeasurement supersedes the ~2.7 ms
  per-decoder attribution for the current code**: warm graph construction
  through `PLAYING` takes **~145–149 µs CPU**, **~213–215 µs CUDA**.
  The first graph still costs ~25 ms CPU / ~15 ms CUDA, dominated by
  one-time `avdec_h264` / `nvh264dec` plugin loading; `gst_init` itself
  takes ~4.4 ms once per process. Standalone warm GStreamer CPU graph
  construction takes ~45–47 µs. On CPU, `avcodec_open2` occurs on the
  first CAPS event, not during graph construction, and costs ~27–31 µs
  for warmed decoder sessions. The precise cause of the older ~2.7 ms
  accounting is not established; do not infer an improvement across
  revisions from the discrepancy. See the
  [function-level profile](reports/torchcodec-parity-2026-11-07.md).
  **Do not introduce pipeline pooling based on the stale ~2.7 ms figure.**
- [x] Remove redundant direct-mode CPU RGB conversion of decoded pre-roll,
  using a GStreamer pad probe before `videoconvert`; continue decoding
  reference frames. Existing exact rational timestamp filtering is retained.
  **19 November:** Restore this optimization after its accidental removal in
  `8b24efa`, with segment-aware comparison. Dataset now expresses
  concurrent reads for all selected columns with `utils::when_all()`;
  actual CPU execution remains backend-controlled. See
  [CPU decoder follow-up](reports/cpu-decoder-preroll-concurrency-2026-11-19.md).
  One-thread random-seek latency improved ~18% at 64x64 and ~71% on a
  synthetic 1280x720 H.264 MPDS fixture (67.2 ms vs 63.8 ms TorchCodec).
  Output is byte-identical to the previous MPDS path (531/531 reads); native
  correctness 19/19. HD `perf` now spends ~88% of CPU cycles in FFmpeg and
  ~6% in GStreamer video code. See
  [CPU direct-mode optimization report](reports/video-random-seek-profile.md).
- [x] Remove the redundant terminal GStreamer `capsfilter` and enforce the
  same output caps directly on `appsink`. Nine alternating CPU-only,
  one-thread Release trials measured 1.6–3.0% faster 64x64 seeks, 7–11%
  faster batches and ~1 ms less subsequent decoder startup. A read-only
  `perf` profile assigns ~71% of remaining CPU cycles to FFmpeg, whereas
  output-verification overhead is only ~1–2%.
- [x] Attribute the residual small-frame gap using matched direct FFmpeg
  version controls, Dataset stage timing, backpressure and warm-batch
  comparisons. The identical temporary decoder probe was **no slower** with
  libavcodec 63 than with 59 (11 alternating trials, exact-frame CRC parity),
  excluding the FFmpeg version alone as an explanation. Approximately
  45–50 us/seek remains between standalone FFmpeg63 I420 decoding and the
  complete MPDS RGB24 Dataset path; GPAC sample extraction ~10 us/seek,
  resets ~11–13 us/seek, and most of the rest overlaps actual async decoder
  processing. Removing the producer yield regressed random seeks 5–7x;
  retain it pending an explicit scheduling/backpressure design decision.
  With matched warm batch lifecycles the gap is ~15% B=0 / ~3% B=2, not
  the originally reported ~40%+. See the
  [gap attribution report](reports/video-random-seek-profile.md).
- [x] Test per-packet copying, repeated GstPad lookup and bounded producer
  coroutine yields as possible low-complexity improvements. Across 11
  alternating CPU-only, one-thread runs, zero-copy encoded packet ownership
  and cached GstPad references produced **no meaningful improvement** and
  increased state/ownership complexity, so both were reverted. Yielding only
  every 2–4 submitted packets *regressed* 64x64 random seeking by 7–24%,
  so the original per-packet yield was restored. A standalone executor-hop
  microbenchmark measured ~3.5 us per hop, but is not directly additive to
  packet-level decode time. See the [native overhead target and experiment
  results](reports/video-random-seek-profile.md).
- [x] **Verify the proposed direct-mode inline codec-pump refactor.** A
  temporary implementation submitted and drained synchronously under the
  existing driver's mutex, with a Dataset packet-yield bypass; confirmed
  actual inline submissions. Seven alternating full-benchmark comparisons
  found no consistent gain. Nine warmed read-only trials yielded only ~2.5%
  faster B=0 seeks; paired `perf stat` showed 0.4–1.5% fewer CPU cycles,
  ~1% fewer instructions and **unchanged ~2 context switches/read**. All
  19/19 tests passed with the experiment, but the alternate path was fully
  **reverted**: complexity is not justified, and no unified-pump refactor is
  warranted on current evidence.
- [x] **Profile native steady CPU decode against TorchCodec** with repeated
  warmed C++ Dataset reads, one decoder worker, matching encoded MP4s and
  RGB24. B=0 small-frame reads are ~81–82 us versus TorchCodec ~65 us;
  B=2 ~75 us versus ~55.6 us; synthetic 720p ~6.4 ms versus ~1.87 ms.
  `perf` finds GStreamer's I420-to-RGB routine responsible for 21–23% of
  small-frame CPU cycles and ~69% at 720p. Converter-only CPU tests show
  Pixi GStreamer ~15–16x slower than FFmpeg `swscale`. The current Pixi
  GStreamer build lacks Orc acceleration: the system GStreamer, linked to
  `liborc`, runs ~3.1–3.3x faster than its **own** scalar fallback with
  identical RGB checksums. The temporary converter settings and profiling
  hooks were removed. See the
  [sequential CPU profile](reports/video-random-seek-profile.md).
- [x] **Verify an Orc-enabled GStreamer build before changing MPDS decoding:**
  independently rebuilt `gst-plugins-base` **1.28.8** with Orc **0.4.42**
  against Pixi's same-version GStreamer core, without touching managed
  libraries. Full RGB24 conversion checksums match for color-varying 64x64
  and 720p fixtures, and 19/19 configured native tests pass. Eleven
  alternating one-worker CPU Release comparisons show MPDS steady 64x64
  decoding improves 1.22–1.25x, random seeking 1.02–1.07x, and batch reads
  1.07–1.09x. Synthetic HD steady decode improves from **6.35 to 2.49 ms**
  (2.55x); TorchCodec is ~2.20 ms. See the
  [Orc verification report](reports/video-random-seek-profile.md).
- [ ] **Select an Orc-enabled packaged GStreamer distribution** for supported
  Pixi/target runtimes and platforms. The verified replacement exists only
  in `build/perf-local/orc-enable/runtime/lib`; existing Pixi libraries were
  deliberately not overwritten, and `pixi.toml`/`pixi.lock` remain unchanged.
  A binary already compiled without Orc cannot be accelerated by adding
  `liborc` alone. Packaging/portability needs a separate design review.
  No custom `swscale` path or additional decoder threads were introduced.
- [x] **Profile the residual random-seek gap against TorchCodec's actual
  native C++ API**, not just its Python wrapper. Two independent Release C++
  executables read identical H.264 MP4 bytes and 64 exact frame indices from
  memory, produce CPU RGB24, reuse warm decoders and request one FFmpeg
  thread. One immediately repeated index was adjusted identically in both
  lists to avoid MPDS's cache advantage. FFmpeg hooks confirmed *exactly
  equal* packet-send, frame-receive and decoded-frame counts per request.
  Eleven alternating trials with ten traversals each found MPDS async
  `co_await` at **359/410 us** for B=0/B=2 versus native TorchCodec
  **349/404 us** (~2.8%/1.5% remaining wall gap). Blocking `.get()` for
  every frame instead measured **381/438 us**, introducing ~22–27 us/request
  in caller/serial-executor wakeups. Matched
  FFmpeg and GStreamer stage traces isolate the additional GPAC sample
  extraction, buffer/segment/pad, reset and RGB conversion paths without
  identifying a single low-complexity removal. See the
  [strict native random-seek profile](reports/video-random-seek-profile.md).
- [ ] **Native CPU performance gate:** MPDS Core's steady C++ Dataset API
  should have **less overhead than TorchCodec** under matched CPU H.264,
  RGB24, one decoder worker and the same MP4/seek workload, with application
  startup excluded. Current five-run result: MPDS is ~17% slower on 64x64
  random seeking and ~44–45% slower on the original one-pass steady sequential
  benchmark **without Orc**. With the verified Orc 1.28.8 runtime, MPDS is
  ~10% slower on the original blocking-per-frame 64x64 random-seek benchmark,
  ~12–14% slower on steady sequential reads, and ~13% slower on synthetic
  720p steady output. Under the **stricter warm native C++ comparison using
  coroutine consumption**, the random-seek wall gap is now ~1.5–2.8%; the
  matched sequential gap is ~6.7–11%, while random batch reads are within
  ~2.7% for B=0 and ~6.2% faster for B=2. The comparison is now matched;
  the remaining difference is not explained by blocking or one isolated
  removable stage. The blocking `.get()` benchmark adds ~22–27 us of repeated
  caller/executor wakeup per read. A separate thread-policy experiment shows
  automatic GStreamer threading can cut sequential wall latency by ~2.2–2.5x
  while increasing CPU use, but makes these small random seeks ~12–23% slower and
  consumes ~3.1–3.6x CPU. Do not force one thread globally: the workload
  tradeoff remains and Python currently cannot set the decoder thread policy.
  The remaining producer/codec coroutine handoff is part of the async
  ownership, cancellation and backpressure contract; the inline-submission
  hypothesis was **verified not to close the gap**. Focus next on
  representative HD, real-footage and target-platform measurements, not a speculative
  scheduling refactor. Do not add duplicate synchronous/queued
  implementations or another decoder backend.
- [ ] Rebenchmark the **Dataset API**, not isolated codecs alone, against
  PyAV and TorchCodec under matched codecs, frame counts, resolutions,
  frame layouts and input seek patterns; capture x86 and Jetson results.
  Current-tree Release TorchCodec comparison (same H.264 bytes and seek
  indices) has been run on x86: with one decoder worker for **both** libraries
  and Orc-enabled GStreamer, MPDS coroutine random seeks are now ~1.02–1.03x
  TorchCodec at 64x64; blocking `.get()` per frame is ~1.08–1.09x. Startup
  remains much costlier. A synthetic 720p random-seek test is ~5% slower.
  A prior 4-vs-1-thread near-parity claim was not a fair comparison and is
  retained only as a tuning datapoint. Both request RGB24, but output values differ
  slightly due to conversion implementations; decoder lifecycle and conversion
  timing remain confounders (a direct FFmpeg59-vs-63 control found no
  standalone slowdown). Keep M2 comparisons **CPU-only** with
  matched thread counts; GPU results are separate platform validation.
  See the
  [updated random-seek profile](reports/video-random-seek-profile.md).
  Preliminary CPU-only PyAV 19/libavcodec 63 controls on the same MP4 bytes
  show similar performance to MPDS, but differ in demux/materialization
  boundaries. Broader and fully matched PyAV/lifecycle comparisons remain
  outstanding; Jetson benchmarking was not part of that comparison.
- [ ] Investigate native HD seek/reset, unnecessary decoding/flushes,
  repeated encoder/decoder initialization, CPU I420 packing, GPU-to-CPU
  transfers and device context ownership. Preserve the existing direct-input
  GStreamer decoder reuse. No new direct-libavcodec backend.
- [ ] Only optimize after profiling identifies a regression or overhead.
  Changes affecting concurrency/threads require measurements of throughput,
  latency, resource usage and context switches without sacrificing picture
  identity. Historical evidence: [random-seek profile](reports/video-random-seek-profile.md)
  and [NVIDIA benchmarks](reports/nvidia-hardware-benchmarks.md).

### M3a — Immediate Python Dataset proof of concept

- [x] Build one native Python extension target linked against the existing
  `mpds_core` library; resolve PIC/static GPAC linking in the same build rather
  than duplicating native sources or introducing a second engine.
- [x] Bind path-based `Dataset::create/open`, `write`, `read` and `close`.
  Keep the public binding synchronous:
  call `.get()` only at the Python boundary, releasing the GIL while the
  coroutine completes. Dataset no longer owns a serial executor; synchronous
  GPAC/FileIO and direct GStreamer work execute on the initiating thread.
  No Python asyncio or codec objects.
- [x] Prioritize `Image` and JSON `Object`: create Images from and convert them
  to packed Python `bytes`, and map JSON objects directly. Expose only the
  minimal V2 schema, `PixelFormat` and `Fraction` needed by Dataset.
- [x] Demonstrate real MP4 Image and JSON Object write → close → reopen → read
  round-trips in Python, with focused binding tests. The video test checks
  dimensions, pixel contents, missing-column and post-close errors, and Image
  lifetime after close. Defer `read_batch`, `read_range`, general iterators
  and advanced runtime options to M3b.
- [x] Use GStreamer's native 0/1 variable-frame-rate caps when `framerate`
  is absent; x264 otherwise rejects raw-video caps lacking a framerate.
  This does not add a nominal 30 fps default or change MPDS timestamps.
  One tested build environment first; no packaging or cross-platform promise.

Detailed PoC boundary and sequence: [Python binding evaluation](reports/python-dataset-bindings.md).

### Test ownership boundary

Tests follow implementation ownership. `mpds-core` owns exhaustive native
Dataset, container, codec, storage-compatibility, Image/Tensor and backend
correctness tests. `mpds-python` tests only Cython conversion/exception/
lifetime behavior, Python-owned codecs and protocols, Python Image/Tensor
interoperability, and the Python Dataset adapter contract. Python must not
retest native correctness through duplicate Dataset round-trips. The core V1/
V2 golden fixtures and manifest are canonical; Python consumes them directly
for a small binding smoke test rather than keeping copies. See the
[test ownership decision](testing-boundary.md).

### M3b — P0 Python functionality parity with existing mpds-python

- [ ] Reuse and extend the M3a binding; do not introduce a second native
  engine or duplicate the Dataset call paths.
- [ ] Use `packages/mpds/dataset/stdv1.py` and its public tests as the
  functional baseline, not a blueprint for internal architecture. Port the
  Python API contract for selection, views, count, timeline, sparse access,
  traversal, explicit timestamp writes, supported append behavior and
  resource lifetime. Do not duplicate native Dataset correctness tests or
  port deprecated interval-based append semantics. Follow the
  [test ownership boundary](testing-boundary.md).
- [ ] Expose the existing native range/batch/previous-sample primitives and
  any narrowly needed per-column timestamp/count queries. Implement Python
  views, interpolation, conversion to NumPy/pandas, display, and ergonomic
  indexing in Python; do not duplicate them in C++.
- [ ] Decide whether to retain implicit per-column timestamp progression for
  `append(data)`; if retained, specify its cadence independently of MP4
  timescale resolution, with exact Fraction clocks and no silent rounding.
  **Do not support deprecated `append(time=Interval(...))`**, and do not add
  per-sample duration to the C++ Dataset contract solely for Python parity.
- [ ] Support Python Image/NumPy/tensor input/output, JSON objects and the
  missing data formats tracked under M5. Preserve missing-coordinate and
  unsupported-type errors; never silently substitute values or copy GPU
  memory to CPU.
- [ ] Verify path and required Python file-like resource handling, data
  ownership after Dataset close, and native device/codec option forwarding.
  Run equivalent workload fixtures against current mpds-python and the new
  facade, plus clean-install tests on supported CUDA/Jetson configurations.
  No V1 translator, parallel PyAV engine or handler registry.
  See [Python binding evaluation](reports/python-dataset-bindings.md).

### M3c — Later JavaScript/WASM binding delivery

- [ ] Expose the same supported V2 Dataset operations and Image/JSON values
  through a thin JS facade over the Emscripten/WebCodecs implementation.
- [ ] Test real-browser create/write/close/open/read round-trips, seeking,
  asynchronous errors, and lifetime cleanup. Do not substitute host-only
  WASM syntax checks for browser execution.
- [ ] Supply minimal runnable JS examples and validate the installed JS/WASM
  package; avoid a separate implementation of Dataset or MP4 storage.

### M4 — Dataset concurrency (after the performance baseline)

**Completed 6 November 2026.** Dataset now admits overlapping operations and
tracks their lifetime independently of the serial coroutine dispatcher.

1. **Reads:** concurrent reads on one Dataset acquire independent contexts
   from each track's bounded decoder pool (up to four contexts per track).
   Contexts own seek, reorder, flush and cancellation state; immutable MP4
   indexes are shared, while the GPAC handle remains synchronized by
   MP4Container. Cancelling a read releases both its context and Dataset
   operation lease.
2. **Writes:** concurrent submissions receive FIFO row tickets. A single row
   owns the Dataset write gate until every selected column has been written,
   preserving each track's strict timestamp order. MP4Container serializes
   GPAC mutations. Cancelling a queued row removes its ticket. Close rejects
   new work, drains accepted operations, then flushes/finalizes and closes
   tracks; concurrent close callers share completion, and a cancelled close
   leader releases ownership so a waiting caller can take over.
3. **Parallel encoding:** retain one GStreamer input path
   (identity + gst_pad_push()). Encoder graphs use GStreamer's native bounded
   queue element to run independent tracks concurrently; no MPDS-managed
   per-track worker or second queued/direct transport is needed. A
   Dataset-level x86 Release benchmark below verifies the queue's effect.

Validation: native CTest **21/21**, selected ASan tests **3/3**, and the
Dataset concurrency/cancellation stress test **30/30**. A matching,
fully TSan-instrumented GLib/GStreamer/FFmpeg/x264 build exposed and
resolved an MPDS codec task/codec-mutex lock-order inversion. All three
focused TSan tests passed 10/10 runs when explicitly suppressing
dependency-only reports. The **unsuppressed dependency stack is not
TSan-clean** (x264, GStreamer and GObject reports); these have not been
modified, dismissed, or submitted upstream. See the
[M4 TSan investigation](reports/dataset-concurrency-tsan.md).

**7 November cleanup:** Replaced seven custom guard classes and two
read/flush progress wrappers with one internal, allocation-free
`utils::ScopeExit`. Dataset operation counts, ordered write tickets,
per-track lifecycle tracking, and cancellation cleanup retain their
original ownership boundaries; no logic was moved into MP4Container.
Verified by CTest 21/21, selected ASan/UBSan 3/3, Dataset concurrency
stress 30/30, and focused TSan tests 5/5 each with the existing
dependency-only suppressions.

Finalized MP4 readers are in scope. Live reading of an MP4 while it is still
being written is not.

### M5 — P0 Nonvideo format parity with current mpds-python

**Partially implemented:** JSON Object and native ArrayCodec tensor columns
are supported end-to-end. The native ArrayCodec MessagePack payload matches
the original Python handler; a six-track random-noise V1 fixture generated
through `mpds-python` main now passes C++ and Python readback tests. The
ArrayCodec URI is still provisional. Continue work on remaining scalar/array
representations and Python API parity without adding another storage engine.

**9 November 2026 MP4 foundation:** The container now has one `add_track`
contract (`TrackInfo{title, kind, timescale}`) and one codec-facing read/write
contract (`EncodedSample{CodecConfig?, Packet?}`). MP4 sample-description
indices, selection, and GPAC's `stsc` mapping remain internal. Video RFC 6381
configuration is persisted in the appropriate MP4 codec boxes; data codecs
use `urim` with optional binary `uriI`. JSON selects
`urn:ietf:rfc:8259`; the current native ArrayCodec URI is provisional
([identifier TODO](todos/arraycodec-uri.md)).
Multiple configurations per track, independent forked reads, timed samples,
and known video-format remuxing remain supported.

**Source/storage breaking changes:** Removed public raw sample I/O,
`SampleDescription`, `TrackInfo` media-type/FourCC/description fields, and
`Packet::description_index`. The old JSON `mett` representation is no longer
accepted through the codec-facing reader. Generic `mett`/`metx`/opaque
sample-entry authoring and lossless remuxing are intentionally unsupported.
The V2 `Dataset` API remains unchanged. GPAC interleaving correctness still
depends on the pinned dependency fix documented in the interleaving TODO.

- [ ] Compare current `mpds-python` JSON, NumPy and ArrayCodec handler
  fixtures with the native value/storage contracts. Specify scalar,
  array/tensor and additional structured-data representations (including NPY
  where appropriate) against existing MP4/ISO
  BMFF sample-entry and metadata standards. JSON already uses the RFC 8259
  media codec URI. Preserve standards-compliant track and sample-description
  flexibility; do not invent a hardcoded MPDS-only interpretation.
- [x] Implement JSON Object Dataset columns through the same per-track
  encoder/decoder and MP4 lifecycle as video. Cover JSON-only and mixed
  video/data round-trips, sparse/exact/previous reads, batch/range reads, and
  schema/value validation in the native Dataset tests.
- [x] Implement native `ArrayCodecEncoder`/`ArrayCodecDecoder` and register
  `arraycodec` as the tensor default. Verify Python MessagePack byte
  compatibility, native Dataset round-trips, and actual main-branch V1
  `.mpds.mp4` storage with sparse interleaved tensors, JSON, and B-frame
  H.264 video. Final codec URI is tracked separately in
  [the TODO](todos/arraycodec-uri.md).
- [x] Use `DataConfig{codec_uri, codec_privdata}` for binary data codec
  output. Persist its URI and arbitrary initialization data through `urim` /
  optional `uriI`. JSON uses `urn:ietf:rfc:8259` with no initialization data.
  Defer NumPy/ArrayCodec identity until its actual sample serialization is set.
- [x] Consolidate the `MP4Container` surface. Remove low-level MP4 sample
  description and packet bypass APIs; limit supported authoring to declared
  video and `urim` data codecs, with no obsolete remux path.
- [ ] Add remaining scalar and array/tensor formats to the same Dataset/MP4
  lifecycle and concurrency model; do not add a parallel storage path.
- [ ] Extend core tests for multiple data sample descriptions, native error
  propagation and native resource ownership. Python tests cover only
  exception translation and Python-side ownership at the Cython boundary.
  Expand the Python facade on top of the same core rather than maintaining a
  separate path. Empty-track persistence is a
  [non-blocking enhancement](todos/empty-video-track-persistence.md).

### M6 — P1 Installed-package validation; broader distribution later

**Planned, not yet completed.** Treat deployable artifacts as an active
milestone, distinct from codec/performance implementation.

- [ ] Prioritize reproducible native and Python package installation for
  current-tree parity/CUDA/Jetson tests; broaden to JS/WASM after those gates.
- [ ] Resolve GStreamer/Orc runtime distribution and native CUDA dependency
  boundaries without shipping benchmark-only replacements as production.
- [ ] Run Dataset round-trips using installed Python artifacts on the selected
  hardware, not just the source-tree build. Add JS installed-package checks
  when the later JS facade is ready; mark unverified platforms explicitly.

## Platform and implementation evidence

Use [platforms.md](platforms.md) for the latest known configuration-specific
compatibility matrix. Separate **historical passes** from the state of this
working-tree migration. The detailed [hardware validation](reports/jetson-thor-hardware-validation.md),
[typed video API](reports/typed-video-codecs.md),
[Dataset API review](reports/dataset-api-review.md), and
[codec simplification](todos/codec-configuration-simplification.md)
reports hold implementation findings; do not copy their benchmark data into R3.

## Engineering protocol

Every change must simplify or materially improve maintainability. Remove
obsolete paths promptly; do not preserve legacy behavior without an approved
requirement. Keep Dataset, container and codec responsibilities separate.
Stop and discuss architecture/persistence/source-breaking decisions rather
than implementing unapproved workarounds. Report meaningful progress and
verification, including untested hardware/browser targets. Do not commit
without explicit instruction. Full protocol:
[engineering-audit.md](engineering-audit.md).
