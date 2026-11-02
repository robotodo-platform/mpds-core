# Development Plan R3

**Goal:** Use `mpds-core` as the C++ performance engine behind the
existing `mpds-python` API, with correct MP4-backed datasets on
native/Jetson and WebAssembly/browser platforms. The Python package is
the compatibility reference; **language bindings are deferred**.

## Roadmap

| Priority | Work | Acceptance criterion |
| --- | --- | --- |
| P0 | Codec, MP4 and Dataset correctness | Independent reference tests for seeking, B-frames, timestamps, EOS, reset and error recovery |
| **P1 — active API gate** | Codec-domain and Dataset API | Extensible format resolution, custom codecs, owning typed values, runtime reader/writer options |
| P1 | Metadata and Python semantic parity | Fraction clocks, schema/track mapping, JSON/NPY/ArrayCodec interoperability |
| P1 | Native integration and performance | Preserve the Python-facing Dataset contract; profile real Dataset encode/decode and random seek on Jetson |
| Parallel | Jetson/NVIDIA hardware | Device-specific independent correctness and GPU ownership tests |
| Parallel | Browser/WASM/WebCodecs | C++-only real-browser codec and Dataset tests; no JS/Python binding APIs |
| Delivery | Packaging | Reproducible supported-platform builds and verified native integration |

Public AV APIs now have separate typed VideoDecoder/VideoEncoder contracts,
asynchronous pull-based output and flush. Dataset accepts owning Images for video
and Bytes for opaque data, with typed backend factories supplied at runtime.
Its public header has no GPAC/container imports or compatibility track hooks.
See the [typed API migration](reports/typed-video-codecs.md) and
[public-header audit](reports/public-header-audit.md).

After the backend-owned VideoFrame change, x86-64 native suites pass 15/15
(GCC 12), 21/21 (GStreamer/NVIDIA) and 18/18 (ASan/UBSan; leak checks disabled).
Updated WASM fixtures build; Chromium and Firefox each pass 19 supported
checks, skipping unsupported HEVC. Thor passes 25/25 software and hardware
tests after correcting queued keyframe-event ordering and identifying H.264
open-GOP recovery pictures that are not safe decoder restart points.
Earlier performance comparisons remain historical. Examples are
`examples/hello_world.cpp` and `examples/video_codec.cpp`. No bindings are added.

The 30 October callback-removal update preserves typed input and asynchronous
operations, exposing `try_receive()` and `wait_for_output()` instead of public
output/error callbacks. Dataset pulls codec outputs directly without its former
callback queues. Native 18/18 CTest passes; local H.264 Dataset/TorchCodec
comparisons show no meaningful regression against the previous callback build.
The earlier typed-codec migration regressed direct-input decoder reuse. The
subsequent fix preserves a GStreamer direct decoder across resets and EOS;
in-place flush retains workers when AVC configuration is unchanged. The local
full benchmark drops from 891 to 63 thread-creation calls. Four-worker B=2
exact random reads improve from 701 to 267 µs, ahead of TorchCodec's 321 µs
in the matched run. See the [seek investigation](reports/video-random-seek-profile.md).
Queued-input/GPU lifecycle and browser/WASM validation remain separate.
The subsequent post-reuse profile finds that 1280×720 B=2 exact random
reads are ~7.13 ms in MPDS versus ~7.01 ms in TorchCodec (different FFmpeg
versions and output formats), with 93% of sampled HD CPU cycles inside
libavcodec. The remaining local priorities are ~1.24 ms/seek native decoder
flush overhead, ~24 ms one-time cold initialization, workload-dependent
FFmpeg thread settings, and avoiding explicit I420 packing. Full measurements,
controls and caveats are in the same [seek profile](reports/video-random-seek-profile.md).
Follow-up native instrumentation confirms ~21.5 ms in the first FFmpeg-backed
GStreamer decoder factory load and ~1.28 ms in downstream FLUSH_STOP. Changing
the flush running-time flag has no measured benefit and was reverted. Dataset
now consumes MP4-native packets directly, removing no-op codec conversion
checks on each read (roughly 2% B=2 random and 9% B=0 steady improvement
on the small x86-64 fixture, with no meaningful 720p change). Startup and
flush remain unresolved without more invasive, correctness-gated changes.
The 31 October packet-path cleanup removes the shared NAL/Annex B converter
and browser AVC rewrite; backend configuration now directly validates the
persisted packet format. Native CTest and real Chromium/Firefox C++ WASM
integration pass. The [codec API audit](reports/typed-video-codecs.md)
tracks the remaining shared transport, backpressure and encoder metadata
overhead without proposing an additional adapter layer.

## Engineering protocol

Follow [engineering-audit.md](engineering-audit.md) for conventions,
source formatting, validation and reporting. The design constraints are
in [architecture.md](architecture.md).

## Active work

### P0 — correctness and interoperability

- [ ] Eliminate the native **software H.264 random-seek performance
  regression relative to PyAV** without compromising picture identity.
  Historical matched I420/CRC tests showed a ~9% gap at 1280×720 on x86-64
  and ~8% on Thor; these have **not** been rerun after the latest reuse fix.
  New x86-64 sampling finds an ~18% HD seek wall-time share in native reset,
  while most CPU cycles belong to libavcodec. **Do not add
  a direct libavcodec backend.** Optimize the existing GStreamer
  implementation, first preserving native frame planes, strides,
  ownership and device residency instead of forcing packed I420
  buffers. Benchmark decoding separately from optional packing,
  conversion and CPU transfers. Do not optimize by decoding a
  different number of reference packets or dropping frames.
  **Progress:** Native CPU I420/NV12 Image output and stride-aware
  encoder input now preserve backing buffers rather than requiring
  I420 packing. Typed decoders now return backend-owned VideoFrames, mapped or
  converted to Dataset Images only on demand. Hardware/device-native transport,
  and cross-platform/high-resolution performance parity remain open.
  GStreamer direct-input decoder reuse now restores local x86-64 64×64
  random-seek performance; preserve that gain while investigating HD reset.
  The Thor software correctness failures are resolved; AVC sync verification
  inspects only NAL headers rather than reading complete keyframe payloads.
- [ ] Make Dataset filesystem creation failure-safe: preflight before
  overwriting an existing path and define atomic commit/rollback.
  Successful low-level MP4 finalization now removes trailing bytes in
  reused `FileIO`, but failed writes are not transactional.
- [ ] Define writer destruction/close and pending-task lifetimes.
  Destroying a writer without `close().get()` currently loses readable
  samples; do not silently treat it as a successful commit.
- [ ] Make `create/open` asynchronous on browser event-loop schedulers;
  `create(FileIO, schema, schedule)` currently calls blocking
  `initialize(...).get()`, which can deadlock the same event loop.
- [ ] Validate **WebCodecs** backend-originated asynchronous errors after
  successful submission, unusual color metadata and incompatible
  configuration transitions in real browsers. Native GStreamer now
  notifies and latches asynchronous pipeline errors until reset.
- [ ] Complete metadata/standard MP4 interoperability: numeric and
  default `Fraction` time bases, track ID/name mapping, schema version,
  unknown fields and ownership. Keep generic MP4 handling in the
  container rather than redefining MPDS Dataset semantics.
- [ ] Independently validate large streams, codec profiles, browser
  device/resource paths and native hardware reconfiguration. Review
  MP4 sample-description changes when a codec renegotiates, and the
  container's open-GOP roll/preroll semantics.
- [ ] Preserve precise timestamp/picture mapping; never paper over
  upstream codec defects with MP4 padding, fake timestamps or silent
  frame substitution.

### P1 — Codec-domain and Dataset API

**Design gate:** See [architecture and API boundaries](architecture.md).

**Concurrency implementation order:** (1) overlapping reads on one Dataset,
(2) concurrent write submissions, then (3) parallel direct encoding. Do not
advance encoder scheduling ahead of Dataset read/write concurrency work.

- [ ] Support **overlapping reads on the same Dataset instance** (non-P0).
  Currently `OperationGuard` rejects them; existing concurrent-reader
  tests cover separate Dataset instances / forked MP4 readers only.
  Isolate per-operation seek/decoder state, coordinate shared indexes and
  file access, and test concurrent reads of different tracks, timestamps,
  random seeks, cancellation and close without serializing all decoding.
- [ ] Support **concurrent Dataset write submissions** (non-P0), while
  serializing MP4 mutations. Preserve per-track timestamp order, whole-row
  validation, writer failure handling and close/finalization semantics.
  **Live read/write of an unfinished MP4 is out of scope**; readers operate
  on finalized datasets only. No snapshot or fragmentation work is required.
- [ ] **Parallelize independent direct encoder pumps** without replacing
  Dataset's serial metadata/MP4 writer executor with a thread pool.
  Give each codec a serial execution context that can run concurrently
  with other codecs; preserve per-codec command order, task/executor lifetime,
  flush, reconfiguration, cancellation and output draining. Verify multi-track
  Dataset roundtrips and compare direct versus queued throughput, latency and
  context switches on x86 and Thor before changing encoding defaults.
- [ ] Design codec-domain registration for data formats and AV, custom
  codec precedence, typed value ownership and runtime options. No
  handler/dispatcher layer is permitted.
- [ ] After the codec/Dataset API gate, implement JSON, NPY and
  ArrayCodec typed feature conversion with independent `mpds-python`
  fixtures. Reject unsafe pickled/object NPY arrays by default.
- [ ] Keep codec/backend/device/GStreamer configuration at runtime,
  **not** in MPDS metadata. Keep GStreamer/GPAC details out of Dataset.
- [ ] Design separate reader/writer runtime options, e.g.
  richer `Dataset::create(path, schema, options)`, while preserving each feature's
  exact `Fraction` time base as a persisted schema property.
- [ ] Extend typed codec validation to actual hardware, long-stream resource
  limits and performance after separate confirmation. Native software and
  Chromium/Firefox coverage passes; HEVC browser decoding remains unsupported.
  Integration with the Python-facing package stays deferred.
  **Do not implement bindings yet.**
- [ ] Profile measured Dataset bottlenecks, particularly excess random
  seek decoding and opaque data tracks; benchmark actual video
  encoding/decoding and mixed tracks, not isolated codec microbenchmarks.

### Parallel — Browser/WASM (equal priority with hardware)

**Historical validation before the typed API redesign:** C++-only Chromium and Firefox H.264 encode/decode,
B-frame reordering, AV1 decode, typed `Image` transport, odd/cropped
geometries, signed timestamps, reset/reconfiguration, malformed AVC
recovery, real MP4/Dataset seeking, and finite burst lifecycle tests.
No JS/Python binding tests; HEVC decoding remains **unverified** because
the tested browsers explicitly report that configuration unsupported.
Full details in [platform validation](platforms.md).

- [ ] Verify HEVC where the browser truly supports it; add AV1 encoder
  support with correct codec output configuration and real C++ decoding.
- [ ] Test further color/matrix/plane layouts and larger resolutions,
  delayed asynchronous backend errors, Safari/mobile, and reset during
  outstanding frame copies.
- [ ] Complete efficient open-GOP roll/preroll metadata in the
  **container**, not the video codec.
- [ ] **Optimization, not a functionality blocker:** investigate
  input backpressure, bounded memory under slow consumers, CPU/GPU
  transfer and performance after correctness.

### Parallel — NVIDIA / Jetson

Use [platform validation](platforms.md#nvidia--jetson) for
validated encoder/decoder combinations and exact BSP versions.

- [ ] Thor V4L2 B-frame output has incorrect PTS/DTS; seek an upstream
  fix. Prefer validated `nvh264enc` for B-frame MP4 on Thor.
- [ ] Orin NX R35.3.1 V4L2 can drop incomplete trailing B groups and
  misassociate PTS with source pictures. Verify a newer supported
  BSP on an isolated Orin device before investigating workarounds;
  **native Orin Dataset integration is still untested**.
- [ ] Add codec-layer completeness warning when accepted frames are
  silently lost at EOS. Do not accept wrong picture-to-PTS association
  as warning-only; independently verify MP4 seeking and sample identity.
- [ ] Investigate longer V4L2 seek segment-event warnings and test
  resource/context sharing, concurrent device sessions and GPU-resident
  buffer ownership. Optimize zero-copy only with measurable benefit.

### Deferred — GStreamer provider selection / packaging

- [ ] Support selection of compatible **system vs bundled GStreamer
  when the native library loads**, independent of MPDS build choice.
  Use regular ELF loading, package-relative RPATH and selective
  preloading where necessary—not a custom GStreamer function loader
  or changing `LD_LIBRARY_PATH` after Python startup.
- [ ] Verify matching core libraries, GLib dependencies, plugin
  search/registry/scanner and hardware plugin compatibility in
  independent fresh-process C++ runs against both providers.
  **Neither provider-switching path is currently validated.**
  See [development](../development.md).
- [ ] Keep all deferred language bindings under `bindings/`, not in
  the codec, container or Dataset directories.
