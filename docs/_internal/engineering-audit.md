# MPDS Core — internal engineering audit

**Purpose:** Single source for established working conventions and the
per-change protocol. Update this document when a decision is agreed;
replace the latest audit snapshot rather than accumulating a diary.
[R3](dev-plan-r3.md) tracks roadmap and active work;
[architecture](architecture.md) owns component design.

## Protocol for every change

1. **Separate responsibilities.** Check which layer owns the behavior.
   If its existing API is insufficient, stop and review that API before
   adding Dataset glue, an adapter layer or a workaround.
2. **Correctness first.** Resolve compilation blockers, then target
   adversarial cases: independent multitrack seeking, keyframe
   boundaries, B-frame reorder, exact PTS/DTS, EOS, reset, async errors,
   memory ownership and lifetime. Prefer independent reference checks
   and test quality over test count.
3. **Scale validation to the change.** Use short, focused checks for small
   changes. Reserve time-consuming suites, browser/hardware runs and
   benchmarks for substantial changes, and obtain user confirmation before
   running them. For platform validation, exercise native C++ APIs,
   real Chromium/Firefox WebCodecs via C++ WASM fixtures, and actual
   hardware codecs. Explicitly distinguish passing, unsupported,
   skipped, failing and not-run tests. Never mask upstream codec
   picture/timestamp errors with invented samples.
4. **Benchmark when relevant.** Performance-sensitive changes require
   Dataset-level read/write, video encode/decode, sequential/random
   seek and representative mixed-feature measurements. Disclose codec,
   backend, device, pixel format, transfer path and timing scope.
   Do not rerun performance benchmarks for docs-only or structural header
   cleanup. Request confirmation before time-consuming benchmark runs.
5. **Report each change.** Report **Change / Reason / Validation /
   Performance (if relevant) / Remaining / Next**, with blockers and
   scope limits. Update affected docs; keep README high-level, R3
   active-only, and detailed evidence under `docs/_internal/reports/`.
6. **Do not commit without explicit instruction.** Preserve the
   existing working tree and avoid unrelated edits.

## Established conventions

- **Layer ownership:** `codecs` owns AV codec sessions, backend/device
  decisions and negotiation, plus future typed data serialization;
  `container` owns MP4 samples, track IDs, timing/indexes and seeks;
  `datatypes` owns Buffer/Image/Tensor memory; `Metadata` owns the
  declarative schema; `Dataset` coordinates metadata-based async
  feature operations. No GPAC/GStreamer details in Dataset.
- **Organization:** Keep backend code in `src/codecs/av_gstreamer/` and
  `av_webcodecs/`. Codec lifecycle now belongs to each backend; `av_common` retains no execution runtime
  pair; do not split it into transport/factory/session helper files. Bitstream
  conversions live with MP4; CPU image-layout helpers live with Image. GPAC
  internals stay directly in `mp4.cpp`. No Dataset test-access production layer.
  Browser fixtures and runner live under `tests/browser/`.
- **Examples:** Keep first-run C++ examples in `examples/`, buildable
  with CMake and runnable independently of tests. Exercise the public
  Dataset/metadata APIs and real MP4 round-trips; avoid test-only
  executors, mock codecs, and deferred typed serialization.
- **I/O ownership:** Dataset accepts `std::filesystem::path` for normal
  disk I/O or `std::shared_ptr<utils::FileIO>` for user-defined
  offset-addressed storage. It owns its MP4 container, with a default
  native serial executor; browser callers provide an event-loop
  `Schedule`. Never require user code to construct GPAC/MP4 objects.
  No public container constructor, track hooks or test friendship belongs in Dataset.
- **Source readability:** Apply `.clang-format`, but also use deliberate
  blank lines to separate variable setup, fallible operations, error
  handling, distinct logical branches, and return statements. Keep
  related expressions together; avoid dense consecutive statements or
  meaningless blank lines. Review changed functions manually because
  clang-format does not enforce semantic whitespace. The provided
  JSON decode example is the baseline.
- **API design gate:** Do not force one-shot JSON/NPY/ArrayCodec
  serialization into stateful async video codecs. Do not add
  redundant FeatureHandler/Serializer abstractions. Design custom
  codec registration/precedence and typed ownership together with
  Dataset reader/writer runtime options before changing semantics.
  The remaining `mpds::av` namespace is not the final registry design.
  JSON/ArrayCodec payloads remain opaque `Bytes` until then.
- **Public codec headers:** Keep backend configuration/factories in separate
  GStreamer/WebCodecs headers. The common AV header contains frame/chunk configuration and
  typed decoder/encoder contracts only. Raw frames are owning `Image` values; do not add
  a duplicate raw-input descriptor or capability getter. Backend-only
  helpers stay under `src/`.
- **Native codec backend:** Do not introduce a direct libavcodec
  backend. Retain GStreamer for native software/hardware decoding and
  WebCodecs for browsers. Address random-seek performance within the
  existing implementation, prioritizing native frame layout, strides,
  buffer ownership and avoiding implicit packing/host copies.
- **Concurrent Dataset I/O:** Same-Dataset overlapping reads and concurrent
  write submissions are non-P0 goals. Reads require independent codec/seek
  state; writes retain serialized MP4 mutations and ordered commits.
  **Live reads of an unfinished MP4 are out of scope.** Readers use finalized
  datasets; no MP4 snapshot/fragment publication design is required now.
  Implement overlapping reads first, concurrent write submissions second,
  and parallel direct encoding only after both.
- **Data model:** Dataset is an MP4-backed **MPDS** dataset; generic
  MP4 inspection belongs to the container. Existing mpds-python
  semantics define compatibility. Preserve MP4 **track IDs**, not
  mistakenly treating physical track indices as IDs. Each feature
  has its own exact `utils::Fraction` time base; avoid defaulting
  structured metadata to strings.
- **Configuration:** Per-feature clocks and types belong in schema.
  Hardware/software preference, device, encoder/decoder selection
  and advanced backend options belong in **runtime** configuration,
  not persisted metadata. Reader/writer options and
  `Dataset::create(schema, options)` remain a design proposal.
- **Fraction construction:** Store components only; validate on numeric use,
  reduce components on demand, and compare rational values. Parsing rejects
  invalid external clocks immediately. Do not add mutable lazy caches without
  addressing concurrent const access.
- **CUDA integration:** Shared GStreamer CUDA contexts use official development
  headers and an explicit build option. Do not redeclare third-party ABI
  functions to bypass required SDK headers.
- **Dependencies and portability:** Prefer fast established
  libraries, currently simdjson/jsoncons for metadata. No custom
  generic JSON helper or hand-built JSON string writer. Future data
  codecs must not introduce dynamic linking. Browser/WASM and
  Jetson/native have equal priority; JS/Python bindings remain
  deferred. Browser host transport is not a binding.
- **Evidence standards:** A valid elementary stream is not proof
  of Dataset MP4 correctness. Verify frame-to-timestamp identity,
  reordering, independent seeking and full read/write round-trips.
  Treat provider/device/BSP support as tested-configuration-specific.

## Latest audit — 30 October 2026

- **Change:** Breaking typed VideoDecoder/VideoEncoder API, now async-pull output/errors,
  reusable asynchronous flush, reset/close state, owning Image video rows and
  typed Dataset factories. No installed legacy session aliases or mixed buffer.
- **Public-only includes:** Audited all 16 current headers. GPAC state/callbacks
  and AsyncEvent are implementation-only. Dataset constructor/track hooks,
  friendship and metadata setters are gone; schema is supplied at create.
- **Simplification:** Removed mp4_backend.hpp, dataset_access.hpp, separate
  transport/factory headers and codecs/utils.cpp. GPAC callbacks live in MP4;
  packet conversions and pixel helpers live with their owners. Only one shared
  private codec lifecycle pair remains alongside the actual backend sources.
- **Reason:** Follow WebCodecs naming and direction-specific contracts while
  preserving exact clocks, container DTS and native Image ownership.
- **Validation:** After the backend-owned VideoFrame refactor, x86-64 GCC 12
  passes 15/15, x86-64 GStreamer/NVIDIA passes 21/21, and ASan/UBSan
  passes 18/18 with leak detection disabled. Updated WASM builds pass real
  Chromium and Firefox checks (19 passed + 1 unsupported HEVC skip each).
  Thor now passes 25/25 tests including software H.264, NVIDIA/V4L2 B=0,
  shared CUDA contexts, and Dataset decode smoke. Fixes were frame-ordered
  GStreamer key requests and strict AVC independent-restart detection;
  AVC sync verification reads only NAL headers, not full frame payloads.
  A benchmark fixture use-after-free was fixed and independently rechecked.
- **Performance:** Unmeasured. Reusable flush recreates private transports;
  reference-test MP4-to-MPDS preparation is outside the production API. Do not
  reuse historical benchmark numbers as evidence for this redesign.
- **Remaining / Next:** Browser asynchronous create/open, device-native
  frame ownership, verification of AVC roll/preroll beyond IDR starts,
  performance measurement, data-codec registry and concurrent I/O.
  No bindings or commits. The pre-existing GPAC submodule edit is preserved.
