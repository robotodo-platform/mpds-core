# Development Plan R3

**Goal:** Deliver `mpds-core` as the C++ video/MP4 correctness and performance
engine for `mpds-python`, including native NVIDIA/Jetson and real
WebAssembly/WebCodecs backends. The current Dataset accepts **video columns
only**. The V2 `DatasetSpec` is the sole metadata model; V1 compatibility,
scalar/array codecs, generic handlers and custom codec registration are **not
part of the active implementation path**.

**Status — 4 November 2026:** M0 consolidation is active; M3a's minimal
Python Dataset/Image proof of concept passes a real MP4 round-trip using
Python `bytes` (no NumPy). On the RTX 4060/x86 host, the current native
build and **25/25 CTest cases pass** with NVIDIA tests enabled, including
NVENC mixed CPU/CUDA image input, NVDEC Dataset direct/queued roundtrips,
and NVIDIA Dataset benchmark smoke. The NVDEC caps failure was caused by
the backend omitting `h264parse` before `nvh264dec`; that path is fixed.
This is native test evidence, **not** M1/M2 completion or performance parity.
Earlier targeted async/Fraction/adversarial ASAN passes had leak detection
disabled. The current codec/Dataset migration still requires real
Chromium/Firefox verification; a host-only WASM syntax check is not a
browser test. **Jetson/NVMM validation is deferred by decision**, and prior
results in [platforms.md](platforms.md) are historical, configuration-specific
evidence. The large working-tree migration remains uncommitted.

**New P0 gate — Image/tensor interoperability:** Replace the bespoke C++
`Tensor` implementation with a thin DLPack-capable storage/view wrapper for
both Images and future tensor-valued Dataset columns. `Image::tensor()` returns
**one** tensor: it may convert pixel formats and allocate when needed, but
must preserve zero-copy for compatible layouts. CPU/CUDA lifetime and stream
ownership must be correct. [Architecture and test plan](reports/image-tensor-interop.md).

## Milestones

| Order | Milestone | Exit criterion |
| --- | --- | --- |
| **M0 — active** | Consolidate API, implementation and lifetime ownership | One video-only Dataset path; simple codec selection; compiler/coroutine safety explained; redundant glue removed; native correctness and targeted sanitizers pass |
| **M0.5 — P0** | Replace DIY Tensor; implement Image/tensor interop | Thin Tensor over standard DLPack CPU/CUDA exchange; `Image::tensor()` returns one tensor with conversion when needed, zero-copy for compatible layouts; correct GPU stream/lifetime ownership |
| **M3a — initial PoC passed** | Python Dataset proof of concept | Runnable Python video create/write/close/open/read round-trip using the C++ Dataset and Image; focused binding test |
| **M1 — P0** | Verify video/MP4 correctness and persistence | Independent frame/PTS/DTS, seeking, EOS, error and resource-lifetime tests on the supported native/browser/hardware paths; explicitly agreed file/empty-writer policies |
| **M2 — P0** | Establish Dataset performance parity | Matched PyAV/TorchCodec baselines on x86 and Jetson; identify and address measured overhead without relaxing correctness or adding libavcodec |
| **M3b — P1** | Integrate the video engine with mpds-python | Thin V2 native binding and Python facade preserve supported video Dataset behavior; demonstrate measured end-to-end benefit |
| **M4 — P1** | Add Dataset concurrency where needed | Overlapping reads on one Dataset, then concurrent write submissions, then parallel direct encoders; no live read/write of unfinished MP4 |
| **Deferred** | Wider features and deployment | Scalar/JSON/NPY/ArrayCodec, generic codec registration, nonvideo columns, provider switching and broader packaging, each behind a separate justification |

### M0 — Current consolidation and API gate

- [x] Remove V1 metadata, `FeatureInfo`, legacy Dataset overloads, user-supplied
  codec factories and duplicate encoder/decoder paths. Keep Dataset video-only.
- [x] Consolidate `Dataset::create(path/FileIO, CreateOptions)` and
  `Dataset::open(path/FileIO, OpenOptions)`. Both option structs remain C++20
  aggregates, with runtime backend choices excluded from persisted metadata.
- [x] Keep one `VideoEncoder`/`VideoDecoder` lifecycle each. Replace the
  generic forwarding façade with `make_video_encoder()`/`make_video_decoder()`
  returning those interfaces directly. Empty selector chooses the platform
  backend; `gstreamer:<plugin>` explicitly chooses a native element.
  Factories only select/construct: remove `codec_family()`, hardcoded codec
  hints, unqualified codec aliases and redundant resolver tables. Backends
  own defaults and negotiation; `VideoSample::config` supplies MP4 identity.
- [x] Remove redundant `Dataset::open_impl`/shared-options allocation.
- [x] Make both `ImageSpec` fields optional. Preserve only declared constraints
  in metadata, configure encoders from the first frame, and let decoders select
  their output format when unspecified. Empty-track persistence remains a
  codec/container responsibility ([TODO](todos/empty-video-track-persistence.md)).
- [x] Preserve backend-native GstSamples. Derive negotiated GStreamer
  codec identity through pbutils rather than manual RFC 6381 formatting;
  preserve sample-entry distinctions and avoid synthetic codec defaults.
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
- [ ] Rerun the current tree on actual WASM/browser targets; distinguish
  unsupported codec combinations from regressions. Jetson is explicitly
  deferred. Do not claim full cross-platform M0 completion from native-only
  tests.
- [ ] Remove stale contracts/docs as part of every affected change. Avoid
  additional legacy, compatibility, or workaround paths.

### M0.5 — P0 Image ↔ tensor interop (zero-copy when compatible)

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
- [ ] Implement **CUDA** import/export with correct producer/consumer stream
  synchronization and GStreamer native allocation handoff. C++ DLPack
  descriptors can represent CUDA pointers, but a safe Python CUDA interop
  path is **not yet implemented**; it currently rejects unsynchronized use.
  No implicit device changes, automatic GPU selection or `input_memory` field.
- [ ] Preserve native NVDEC CUDA output when explicitly requested, rather
  than always applying `cudadownload`. Wrap external CUDA inputs using the
  GStreamer backend's native allocation and context/stream mechanisms.
- [ ] Complete Python Torch/CuPy CUDA interop. NumPy CPU memoryview and
  DLPack roundtrips are verified. Validate CUDA pointer identity,
  conversion correctness for I420/NV12, after-close lifetimes, concurrent
  CUDA streams, wrong-device failures, and exact Dataset picture/timestamp
  identity. Jetson/NVMM is deferred; WASM must not acquire a CUDA/torch dependency.

Source-level contract, evaluated alternatives, feasibility blockers and
acceptance tests: [P0 interop review](reports/image-tensor-interop.md).

### M1 — Video/MP4 correctness and persistence

- [ ] Establish failure-safe filesystem creation. Currently opening a new
  `DiskFile` can truncate the target before all schema/codec validation.
  Preflight ordering and atomic commit/rollback are **architecture decisions**;
  do not silently introduce a new persistence policy.
- [ ] Define zero-sample track/dataset finalization at the codec/container
  boundary and writer destruction without `close()`; do not silently treat
  a failed/unfinished write as committed.
- [ ] Reverify independent seeking when track keyframe boundaries differ,
  B-frame reorder and exact PTS/DTS identity, open-GOP roll/preroll semantics,
  EOS/delayed output, cancellation, failure recovery and actual sample-entry
  codec descriptions. Support for runtime encoder reconfiguration remains
  deferred unless justified.
- [ ] Verify WebCodecs-originated asynchronous errors, long-stream resource
  limits and unusual frame geometry/color metadata in real browsers. HEVC
  remains unverified on an HEVC-capable browser.
- [ ] Retest hardware device ownership, frame mapping and exact seek/encode
  on validated Jetson software/BSP configurations. Thor V4L2 B-frame PTS/DTS
  mapping and Orin R35 trailing-group/picture identity are upstream problems;
  use only independently validated combinations, with no MPDS-side
  timestamp substitution or hidden workaround.
- [ ] Validate external CUDA tensor ownership/synchronization and cross-GPU
  input handling. Mixed CPU/CUDA RGB24 and NV12 input to one NVENC stream,
  including caps renegotiation, is validated on RTX 4060. Jetson/NVMM tests
  remain deferred.

### M2 — Performance and independent comparison

- [x] Reproduce the Python two-column cold read (`python_dataset.ipynb`):
  ~10 ms is dominated by first decode/pipeline startup, not file opening
  (~0.4 ms), while warm next reads are ~0.04 ms. Add a standalone
  open/first/next/cached/close benchmark and record single-column controls.
  See [Python cold-read profile](reports/python-dataset-cold-read.md).
- [x] Isolate decoder creation, GStreamer state transition and first-frame
  processing in a **Release** build. The first graph construction takes
  ~26 ms (one-time plugin/process startup) versus ~2.7 ms for later graphs;
  fresh-process measurements attribute ~21.4 ms to loading the first
  `avdec_h264` and ~4.6 ms to `gst_init`. The initial B-frame disparity
  disappears when reversing benchmark order. **Application-wide plugin
  initialization is not an M2 performance blocker** and must not be hidden
  with eager preloading; report per-decoder setup independently. See the
  [current direct-mode profile](reports/video-random-seek-profile.md).
- [x] Remove redundant direct-mode CPU RGB conversion of decoded pre-roll,
  using a GStreamer pad probe before `videoconvert`; continue decoding
  reference frames. Existing exact rational timestamp filtering is retained.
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
- [ ] **Native CPU performance gate:** MPDS Core's steady C++ Dataset API
  should have **less overhead than TorchCodec** under matched CPU H.264,
  RGB24, one decoder worker and the same MP4/seek workload, with application
  startup excluded. Current five-run result: MPDS is ~17% slower on 64x64
  random seeking and ~44–45% slower on steady sequential reads. The
  remaining producer/codec coroutine handoff is part of the async ownership,
  cancellation and backpressure contract; further redesign needs an explicit
  architectural decision before modifying the production path. Do not add
  duplicate synchronous/queued implementations or another decoder backend.
- [ ] Rebenchmark the **Dataset API**, not isolated codecs alone, against
  PyAV and TorchCodec under matched codecs, frame counts, resolutions,
  frame layouts and input seek patterns; capture x86 and Jetson results.
  Current-tree Release TorchCodec comparison (same H.264 bytes and seek
  indices) has been run on x86: with one decoder worker for **both** libraries,
  MPDS random seeks are now ~1.21–1.22x slower at 64x64; startup remains much
  costlier. A synthetic 720p random-seek test is ~5% slower. The prior
  4-vs-1-thread near-parity claim was not a fair comparison and is retained
  only as a tuning datapoint. Both request RGB24, but output values differ
  slightly due to conversion implementations; decoder lifecycle and conversion
  timing remain confounders (a direct FFmpeg59-vs-63 control found no
  standalone slowdown). Keep M2 comparisons **CPU-only** with
  matched thread counts; GPU results are separate platform validation.
  See the
  [updated random-seek profile](reports/video-random-seek-profile.md).
  Preliminary CPU-only PyAV 19/libavcodec 63 controls on the same MP4 bytes
  show similar performance to MPDS, but differ in demux/materialization
  boundaries. Broader and fully matched PyAV/lifecycle comparisons remain
  outstanding; Jetson is deferred.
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
  call `.get()` only at the Python boundary, releasing the GIL while awaiting
  work on Dataset's own serial executor. No Python asyncio or codec objects.
- [x] Prioritize `Image`: create from and convert to packed Python `bytes`,
  without NumPy or general Tensor bindings. Expose only the minimal V2
  schema, `PixelFormat` and `Fraction` needed by Dataset.
- [x] Demonstrate real MP4 write → close → reopen → exact read in Python.
  An eight-frame H.264 test checks dimensions, pixel contents (lossy tolerance),
  missing-column and post-close errors, and image lifetime after close.
  The full native CTest suite passed 20/20 (including GStreamer, the C++
  hello-world and Python demo). Defer `read_batch`,
  `read_range`, general iterators and advanced runtime options to M3b.
- [x] Use GStreamer's native 0/1 variable-frame-rate caps when `framerate`
  is absent; x264 otherwise rejects raw-video caps lacking a framerate.
  This does not add a nominal 30 fps default or change MPDS timestamps.
  One tested build environment first; no packaging or cross-platform promise.

Detailed PoC boundary and sequence: [Python binding evaluation](reports/python-dataset-bindings.md).

### M3b — Full video-only Python performance engine (after core gates)

- [ ] Reuse and extend the M3a binding; do not introduce a second native
  engine or duplicate the Dataset call paths.
- [ ] Preserve the existing Python-facing supported video behavior, including
  missing-coordinate errors, while migrating metadata to V2; no V1 translator,
  parallel PyAV engine, handler registry or speculative feature-codec support.
- [ ] Measure the integrated Python workload on x86 and embedded targets
  before claiming performance benefit. Python file-object I/O, device arrays
  and packaging expansion follow proved path-based integration.
  See [Python binding evaluation](reports/python-dataset-bindings.md).

### M4 — Dataset concurrency (after the performance baseline)

1. Overlapping reads on the **same** Dataset: independent seek/decoder state
   and cancellation, with concurrent access to shared immutable MP4 indexes.
2. Concurrent write submissions: serialized MP4 mutation, per-column
   ordering, writer failure and close semantics.
3. Parallel direct encoding across columns, only after (1) and (2), with
   measured improvements against queued processing.

Finalized MP4 readers are in scope. Live reading of an MP4 while it is still
being written is not.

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
