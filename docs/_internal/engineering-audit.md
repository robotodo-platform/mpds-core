# MPDS Core — internal engineering audit

**Purpose:** Single source for established working conventions and the
per-change protocol. Update this document when a decision is agreed;
replace the latest audit snapshot rather than accumulating a diary.
[R3](dev-plan-r3.md) tracks roadmap and active work;
[architecture](architecture.md) owns component design.

## Protocol for every change

1. **Complexity and maintainability gate.** Every change must reduce
   complexity or improve maintainability. Prefer the simplest implementation
   that satisfies the requirement. Avoid unnecessary abstractions, indirection,
   duplicate paths, state, options, boilerplate and speculative extensibility.
   Before implementation, assess whether the proposed change makes the code
   simpler overall. If it cannot, stop: explain why the added complexity is
   necessary, compare simpler alternatives and discuss the trade-off with the
   user. Do not proceed until the approach is explicitly agreed. Do not
   overengineer to solve hypothetical future requirements.
2. **One canonical path; justify legacy support first.** Each operation has
   one implementation and one supported API. Remove obsolete and legacy paths
   rather than retaining compatibility dispatch, fallback implementations,
   shims or silent migrations. When legacy support is proposed, first explain
   the concrete requirement it serves, why removing it is not acceptable,
   its scope and removal criteria, and the maintenance cost. Discuss it with
   the user and obtain explicit approval before implementing or retaining it.
   Historical existence, convenience or speculative compatibility is not
   justification.
3. **Consistent design patterns.** Inspect the surrounding code before
   changing it. Keep naming, ownership, lifetimes, error handling, async
   composition, factory contracts, control flow, testing and documentation
   consistent across equivalent components. Address relevant inconsistencies
   rather than introducing another local pattern. If resolving an inconsistency
   requires a broader architectural decision, stop and discuss that decision
   before proceeding. **Do not infer semantics from opaque string heuristics
   or manipulate identifiers using magic offsets.** In particular, do not
   classify GStreamer plugins with ad hoc `starts_with()` checks on factory
   names, or rewrite codec identifiers with positional `replace()` calls.
   Prefer GStreamer factory/plugin metadata, pad-template caps, GObject
   property specifications, exact identifiers, and small typed capability
   descriptions. For standards-defined textual identifiers (such as RFC 6381
   codec strings), use an explicit, named parse/format operation; do not hide
   their grammar in scattered prefix checks or offset arithmetic. If the
   required fact cannot be obtained without a heuristic, stop and explain
   the limitation before introducing one. This is a hard review requirement,
   not a stylistic preference.
4. **Cleanup continuously.** Clean up early and in the same change that makes
   code obsolete. Remove unused code, includes, methods, classes, abstractions,
   dependencies, tests, build entries and documentation as soon as they are
   no longer needed. Update or remove stale claims and references; do not let
   known technical debt accumulate for a later cleanup phase. Keep cleanup
   scoped to the affected design and preserve unrelated working-tree changes.
5. **Breaking-change gate.** When a change causes or reveals a breaking API,
   storage-format, build, or behavior change, stop at that point and report
   what breaks, who or what is affected, and the reason. Do not silently
   continue through additional dependent changes; discuss the migration or
   removal boundary before proceeding.
6. **Separate responsibilities.** Check which layer owns the behavior.
   If its existing API is insufficient, stop and review that API before
   adding Dataset glue, an adapter layer or a workaround. Do not introduce
   non-standard behavior or a workaround without explicit user confirmation.
7. **Correctness first.** Resolve compilation blockers, then target
   adversarial cases: independent multitrack seeking, keyframe
   boundaries, B-frame reorder, exact PTS/DTS, EOS, reset, async errors,
   memory ownership and lifetime. Prefer independent reference checks
   and test quality over test count.
8. **Scale validation to the change.** Use short, focused checks for small
   changes. Reserve time-consuming suites, browser/hardware runs and
   benchmarks for substantial changes, and obtain user confirmation before
   running them. For platform validation, exercise native C++ APIs,
   real Chromium/Firefox WebCodecs via C++ WASM fixtures, and actual
   hardware codecs. Explicitly distinguish passing, unsupported,
   skipped, failing and not-run tests. Never mask upstream codec
   picture/timestamp errors with invented samples.
9. **Benchmark when relevant.** Performance-sensitive changes require
   Dataset-level read/write, video encode/decode, sequential/random
   seek and representative mixed-column measurements. Disclose codec,
   backend, device, pixel format, transfer path and timing scope.
   Do not rerun performance benchmarks for docs-only or structural header
   cleanup. Request confirmation before time-consuming benchmark runs.
10. **Report progress and milestones.** Report progress regularly, not only
    at task completion: after each meaningful change and at each milestone.
    Use **Change / Reason / Validation / Performance (if relevant) /
    Remaining / Next**. State blockers, breaking changes, unverified
    platforms and scope limits explicitly. Update affected docs; keep README
    high-level, R3 active-only, and detailed evidence under
    `docs/_internal/reports/`.
11. **Do not commit without explicit instruction.** Preserve the
    existing working tree and avoid unrelated edits.

## Established conventions

- **Layer ownership:** `codecs` owns AV codec sessions, backend/device
  decisions and negotiation, plus future typed data serialization;
  `container` owns MP4 samples, track IDs, timing/indexes and seeks;
  `datatypes` owns Buffer/Image/Tensor memory; `DatasetSpec` owns the
  declarative V2 schema; `Dataset` coordinates schema-based async column
  operations. V2 is the only supported Dataset format. No V1 parser,
  compatibility path or implicit migration. No GPAC/GStreamer details in
  Dataset.
- **Organization:** Keep backend code in `src/codecs/av_gstreamer/` and
  `av_webcodecs/`. Codec lifecycle now belongs to each backend; `av_common`
  retains no execution runtime pair; do not split it into transport/factory/session
  helper files. Bitstream conversions live with MP4; CPU image-layout helpers
  live with Image. GPAC internals stay directly in `mp4.cpp`. No Dataset
  test-access production layer. Browser C++ fixtures live under
  `tests/test_codecs/test_av_webcodecs/`; their browser transport runner
  lives under `scripts/`.
- **Samples:** Keep small C++/Python demos and notebooks under the local
  gitignored `workspaces/`; they must not be CMake dependencies. Keep
  regression tests under `tests/`, independent of workspace files. Avoid
  demo-only helpers, mocks and indirection.
- **I/O ownership:** Dataset accepts `std::filesystem::path` for normal
  disk I/O or `std::shared_ptr<utils::FileIO>` for user-defined
  offset-addressed storage. It owns its MP4 container but no scheduler or
  worker thread. GStreamer owns its deferred completion dispatch; WebCodecs
  uses the browser event loop. GPAC/FileIO calls remain synchronous until
  the separate async I/O enhancement. Never require user code to construct GPAC/MP4 objects.
  No public container constructor, track hooks or test friendship belongs in Dataset.
- **Source readability:** Apply `.clang-format`, but also use deliberate
  blank lines to separate variable setup, fallible operations, error
  handling, distinct logical branches, and return statements. Keep
  related expressions together; avoid dense consecutive statements or
  meaningless blank lines. Review changed functions manually because
  clang-format does not enforce semantic whitespace. The provided
  JSON decode example is the baseline.
- **Aggregate initialization (mandatory):** Always use C++20 designated
  initializers for nonempty aggregate structs: `VideoConfig{.width = w,
  .height = h}`, never positional `VideoConfig{"", {}, w, h}` or an unnamed
  positional aggregate in a call such as `encoder->configure({"", {}, w, h})`.
  Name fields at construction sites throughout production code, tests and
  benchmarks. Use `{}` only for deliberate value/default initialization of
  the whole object. This rule does **not** apply to constructor calls,
  `std::pair`/containers, or scalar/braced initializer lists. Do not add
  constructors solely to evade it; include this check in code review.
- **Class implementation style:** Define stateful implementation-only types as
  `class Name { ... };` in the owning `.cpp`, keeping methods alongside their
  state rather than flattening behavior into unrelated free functions. Use
  `struct` for plain aggregate data. Public class declarations still belong in
  headers when callers construct those types; keep method implementations in
  `.cpp` without adding PImpl layers solely to satisfy formatting. Use clear
  spacing between methods, logical steps, and member groups; avoid dense
  one-line method definitions.
- **API design gate:** Do not force one-shot JSON/NPY/ArrayCodec
  serialization into stateful async video codecs. Do not add handler,
  dispatcher or serializer abstraction layers. Design custom
  codec registration/precedence and typed ownership together with
  Dataset reader/writer runtime options before changing semantics.
  Public codec interfaces and backend factories use `mpds::codecs`;
  MP4 container/track contracts use `mpds::container`.
  Do not recreate an `mpds::av` namespace or compatibility aliases.
  The container treats JSON and future ArrayCodec sample payloads as opaque
  `Bytes`; codec implementations own serialization and codec URI selection.
- **Public codec headers:** `include/mpds/codecs/` contains only
  `common.hpp`, `av_gstreamer.hpp`, `av_webcodecs.hpp` and `data_json.hpp`.
  `common.hpp` contains generic video/data encoder and decoder contracts,
  frames, codec configurations and shared sample/state types. Backend-specific
  factories, GStreamer device/context options, and concrete JSON declarations
  stay in their named public headers. The implementations and pipeline helpers
  remain private under `src/codecs/`. No public forwarding headers or
  compatibility API. Raw frames hold
  `std::shared_ptr<const Image>`; do not add a duplicate raw-input descriptor
  or capability getter.
- **Pair access:** Prefer structured bindings over `.first` / `.second`
  when accessing pair elements, especially in loops and iterators. Preserve
  unrelated named methods (such as `std::span::first()`).
- **One logical codec configuration:** Use `VideoConfig` at both video encoder
  configuration and decoder initialization boundaries, and `DataConfig` for
  data codecs. Negotiated codec identity and initialization bytes are emitted
  through the same configuration type; do not add parallel encoder/decoder
  config structures. Preserve explicit per-frame keyframe requests through
  `VideoEncoder::encode(frame, bool key_frame)` without an options wrapper.
- **Native codec backend:** Do not introduce a direct libavcodec
  backend. Retain GStreamer for native software/hardware decoding and
  WebCodecs for browsers. Address random-seek performance within the
  existing implementation, prioritizing native frame layout, strides,
  buffer ownership and avoiding implicit packing/host copies.
- **Concurrent Dataset I/O (M4 complete 6 November 2026):** Same-Dataset
  overlapping reads use independent per-track decoder contexts; concurrent
  write submissions are ordered by a FIFO row gate, with MP4 mutations
  serialized by MP4Container. GStreamer-native encoder queues provide
  parallel execution across tracks without MPDS worker threads. Close drains
  accepted operations and rejects new ones. **Live reads of an unfinished
  MP4 remain out of scope.**
- **Data model:** Dataset is an MP4-backed **MPDS** dataset; generic
  MP4 inspection belongs to the container. V2 `DatasetSpec` column names
  resolve through native MP4 track titles. Physical track indexes and IDs
  are container details, not schema identities. V1 is unsupported; do not
  add a parser, compatibility branch or implicit migration. Dataset
  timestamps are exact `utils::Fraction` values.
- **Configuration:** Logical types belong in `DatasetSpec`; per-column MP4
  timescale overrides belong in `CreateOptions`. Hardware/software
  preference, device, encoder/decoder selection and advanced backend options
  belong in **runtime** configuration, not persisted schema.
- **Fraction construction:** Store components only; validate on numeric use,
  reduce components on demand, and compare rational values. Parsing rejects
  invalid external clocks immediately. Do not add mutable lazy caches without
  addressing concurrent const access.
- **CUDA integration:** Shared GStreamer CUDA contexts use official development
  headers and an explicit build option. Do not redeclare third-party ABI
  functions to bypass required SDK headers.
- **Dependencies and portability:** Prefer fast established
  libraries; jsoncons is the sole schema JSON dependency. No custom
  generic JSON helper or hand-built JSON string writer. Future data
  codecs must not introduce dynamic linking. Browser/WASM and
  Jetson/native have equal priority. The minimal Python binding proof of
  concept exists; full `mpds-python` integration remains gated on correctness
  and performance. Browser host transport is not a binding.
- **Evidence standards:** A valid elementary stream is not proof
  of Dataset MP4 correctness. Verify frame-to-timestamp identity,
  reordering, independent seeking and full read/write round-trips.
  Treat provider/device/BSP support as tested-configuration-specific.

## Latest audit — 3 November 2026, post-conversion cleanup

**Scope:** Image, native GStreamer, WebCodecs/Python byte export, MP4 codec
identity and tests. The original inspection was followed by a scoped
conversion-path cleanup. Codec lifecycle and direct/queued transport remain
unchanged.

**Confirmed simplification:** `PixelFormat` is the only image format enum;
`RGB`/`L` are aliases. `ImageSpec::shape` and `pixel_format` are
independently optional. `VideoFrame` is an aggregate containing a
`shared_ptr<const BaseImage>`; Dataset uses one V2 create/open path for
Image and JSON Object columns. The generic codec factories construct existing
interfaces without a forwarding hierarchy or V1 compatibility path. Native
GStreamer and WebCodecs retain separate backend-owned lifecycles. The
private GStreamer pipeline factory is used by codec integration tests and
benchmark fixtures, not a second public codec API.

**Conversion cleanup:** Removed `BaseImage::tensor()` and the
`Image(Tensor,...)` constructor. CPU `Image` owns `Buffer` storage;
`to_bytes()` explicitly packs/copies pixels. Native `GStreamerImage` keeps
a `GstSample`; passing it to a native encoder shallow-copies only its
GstBuffer header, retaining shared pixel storage without an intermediate
Tensor. `gst_codec_utils_caps_get_mime_codec()` replaces the manual
AVC/HEVC/AV1 codec profile formatter. Sample-entry distinctions and JPEG's
`mp4v.6C` identity remain explicit. Negotiated configuration is parsed
only on caps changes; default encoder selection no longer fabricates
profiles/levels. Native input GstCaps are built once per session and reused.
Packed byte export now uses `gst_video_frame_copy()` instead of custom
per-plane row loops, and CPU images use `gst_buffer_new_wrapped_full()`
instead of separately allocating GstMemory and appending it. A small
`GstVideoInfo` layout override remains necessary because GStreamer's
default row alignment differs from MPDS's packed byte contract.

**Deliberately retained:** The private `GStreamerCaps` descriptor is a
*one-way* typed pipeline construction format, not an actual
`GstCaps -> GStreamerCaps -> GstCaps` conversion loop. Replacing it in this
pass would move lifetime/setter bookkeeping into tests without reducing
the data-path transformations. Reassess it during graph/lifecycle cleanup.

### Findings by priority

1. **P0 — GStreamer backend/session layering: resolved 6 November 2026.**
   Removed `av_gstreamer/backend.hpp` and `session.cpp` and their CMake entry.
   The templated `Backend<Encoding>`, generic `Driver`, separate `Core` and
   `Session` alias are gone. `codec.cpp` now owns the concrete GStreamer
   `Pipeline` and one shared `Codec` lifecycle implementation. The latter
   owns command ordering, flush/reconfigure barriers, coroutine scheduling,
   output delivery, reset and cancellation; the pipeline owns the Gst graph,
   caps, timestamps and native resource lifetime. No public codec contract or
   runtime behavior was changed in this consolidation.

   **Remaining review item:** `codec.cpp` still combines graph construction,
   encoder/decoder pipeline behavior and shared lifecycle code, with direction-specific
   behavior selected by `if constexpr`. Do not split it into more files or
   add another abstraction by default. Only separate direction-specific code
   if a concrete reduction in complexity is demonstrated. Preserve exact
   PTS/DTS, seek/rewind, B-frame, cancellation, error propagation and CUDA
   ownership behavior.

   The 6 November appsrc-only experiment (see
   [random-seek profile](reports/video-random-seek-profile.md)) found that
   **unbounded appsrc overfeeds compressed packets during random seeks**.
   Removing MPDS's decoder command pump does not change the latency; native
   appsrc backpressure eliminates most of the excess decoder work. Bounded
   appsrc retains a smaller 6–24% random-read gap and about 11–12
   context switches/read versus nearly zero for direct input. `perf`
   attributes producer stalls to `gst_app_src_push_internal → g_cond_wait`.
   **Resolution — single transport:** Both codec directions now use
   `identity` + `gst_pad_push()`. Only the encoder inserts GStreamer's native
   `queue` to preserve parallel execution; decoding uses synchronous
   downstream backpressure. `appsrc`, input-mode flags and duplicated
   queued/direct test variants have been removed. The remaining MPDS codec
   command pump handles encoder submissions and codec flush/reconfigure barriers,
   not a second GStreamer input mechanism.

2. **P0 — Hardware frames still cross a CPU boundary.**
   `src/codecs/av_gstreamer/codec.cpp`:
   `decoder_pipeline()` explicitly inserts `nvvidconv` to host I420 or
   `cudadownload` followed by `videoconvert`. A decoded GstSample can
   now pass into a native encoder without converting to Tensor, but the
   hardware output still explicitly crosses into system memory.
   Device-native GPU-frame export is a separate codec/backend issue,
   not a Dataset or DLPack requirement.

3. **P0 correctness risk — Path creation truncates before preflight.**
   `src/dataset.cpp` constructs `DiskFile(path, Create)` before
   `create(FileIO,...)` validates the schema and codec options. Invalid
   input can therefore overwrite an existing file. Fixing atomicity and
   failure persistence needs an explicit I/O policy decision, not an
   unreviewed Dataset workaround.

4. **P1 — Reconfiguration machinery remains in the native codec lifecycle.**
   `src/codecs/av_gstreamer/codec.cpp` implements ordered `Change`
   commands, drain/reconfigure barriers and generation tracking;
   `av_webcodecs/codec.cpp` independently supports runtime reconfiguration.
   GStreamer and browser tests exercise it. Ordinary Dataset writes
   configure once per column. Reassess whether externally exposed codec
   reconfiguration is justified before removing this nontrivial machinery;
   do not silently break existing tests or sample-description changes.

5. **P1 portability — PixelFormat support is backend-dependent.**
   GStreamer accepts I420/NV12 and packs planes on explicit `to_bytes()`.
   WebCodecs currently rejects I420/NV12 encoder inputs and decoder
   output requests (`av_webcodecs/codec.cpp`), using an RGBA browser
   transport instead. Thus a native Dataset with a constrained planar
   `ImageSpec` is not assured to decode in a browser. No real browser
   verification was run in this audit.

6. **P1 performance evidence — Benchmark setup is not a clean default-path
   parity comparison.** `benchmarks/dataset_bench.cpp` and
   `benchmarks/nvidia_dataset_bench.cpp` call the real Dataset through
   `tests/support/dataset_fixture.hpp`, but use test-specific `CodecCollector`
   and private GStreamer pipelines. Do not treat their output as proof
   of normal `Dataset::create/open` performance against PyAV/TorchCodec.
   Consolidate benchmark setup onto the normal API before the M2 gate;
   preserve historical direct/queued comparison findings as dated evidence.

7. **P2 cleanup — Some reports describe retired interfaces.**
   `docs/_internal/reports/public-header-audit.md` still lists deleted
   `codecs/utils.hpp` and describes old image ownership. Historical
   reports need clear dating, or cleanup where they claim to be current.
   Codec-ID/profile restrictions already have a separate proposal at
   `docs/_internal/todos/codec-configuration-simplification.md`; avoid a
   second overlapping TODO.

**Additional audit:** Integer-width and duplicated validation sites are
classified in [numeric validation audit](reports/numeric-validation-audit.md).
It identifies impossible checks, a check performed after narrowing, and a
potential `uint64_t` bitrate-rounding overflow; the real GPAC/GStreamer/JS
ABI boundaries must still be enforced.

**Explicitly deferred:** Empty video track persistence remains the
codec/container issue tracked at
`docs/_internal/todos/empty-video-track-persistence.md`. DLPack, generic
data codecs and compressed still-image passthrough remain out of scope.

**Validation:** Fresh native CMake build passed and CTest passed **20/20**,
including GStreamer, Dataset schema, seeking, Python proof of concept and
benchmark smoke. `git diff --check` passed. On this host GStreamer CUDA,
NVIDIA and Jetson tests are disabled; Emscripten is unavailable. No
real-browser, Jetson, ASAN rerun or comparative throughput benchmark was
performed for this audit. Existing uncommitted work was preserved.

**Next decision:** Decide whether externally exposed midstream GStreamer
reconfiguration remains necessary. Then review the remaining
`Pipeline<Encoding>` direction sharing and encoder command-pump lifecycle;
remove an indirection only when its ordering/cancellation boundary is established.
Do not recreate the removed backend/session layers under new names.
Separately prioritize backend-native memory, non-destructive file creation,
browser/Jetson validation and representative Dataset-level benchmarks.
