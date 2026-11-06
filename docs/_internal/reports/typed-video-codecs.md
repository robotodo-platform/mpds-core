# Typed video API migration — 30 October 2026

> **Architecture update — 6 November 2026:** This report records the original
> migration. The subsequent GStreamer cleanup removed
> `av_gstreamer/backend.hpp` and `session.cpp`, including the `Backend`,
> `Driver`, `Core` and `Session` layers. Their responsibilities are now owned
> by the concrete `Pipeline` and `Codec` implementation in `codec.cpp`. The
> public typed codec contract and runtime behavior were preserved.

## Change

The approved breaking design replaces the public polling CodecSession and
mixed MediaBuffer with VideoDecoder and VideoEncoder, following WebCodecs
configuration/frame/chunk boundaries. Factories return unconfigured codecs.
Encoder input is VideoFrame retaining owning or backend-native pixel storage;
decoder input is VideoSample with optional config and packet. The API exposes
nonblocking `try_receive()` and awaitable `wait_for_output()`; errors propagate
through these operations and `flush()`. Native backend callbacks remain private.
The contract exposes no backend classes or legacy session aliases.

`flush()` queues a barrier immediately, including before its returned Task is
started. It resolves after preceding outputs have entered the pull queue and leaves the codec
Configured. A decoder needs Key input after configure/flush. `reset()` aborts
pending flushes/work and returns to Unconfigured. `close()` is final,
idempotent, releases resources and discards queued output. Backend errors
close the codec, and pending waits surface errors.

Timestamps remain exact Fraction seconds. WebCodecs microseconds and GStreamer
nanoseconds are transport details: quantization collisions fail explicitly.
Packet.decode_timestamp preserves native/container DTS as an explicit
extension. The encoder emits VideoSample with optional config followed by
optional packet; configuration takes effect before the associated packet.

Dataset uses the single V2 DatasetSpec schema. Create/open take per-column
runtime backend selectors and use `make_video_encoder()` /
`make_video_decoder()`, which return unconfigured codecs with no generic
forwarding façade. Only the backend chooses codec defaults and negotiates
stream metadata. Dataset forwards VideoSample values to decoders,
including the effective configuration from persisted stream descriptions.
Video column values are Images; nonvideo values are currently unsupported.
Whole-row key/type/clock validation precedes submission; failures after side
effects fail the writer closed. Missing encoder metadata or mid-track decoder
configuration changes fail closed. Files without a valid V2 DatasetSpec,
including V1 files, are rejected by open; there is no compatibility parser.

## Reason and implementation boundaries

`include/mpds` is for public contracts only. GPAC callback declarations and
handles live directly in mp4.cpp. Dataset's container constructor, registration
hooks, test friend and metadata setters are removed. Test setup uses public
create/open; reference MP4s are explicitly remuxed with an MPDS declaration in
test code. There is no production DatasetAccess layer.

Removed mp4_backend.hpp, dataset_access.hpp, transport.hpp, video_codec.hpp,
gstreamer_transport.hpp, video_codec.cpp and codecs/utils.cpp. At the time,
the private av_gstreamer/backend.hpp and session.cpp owned native async-pull
state, ordering, flush and cancellation; that GStreamer-specific implementation
has since been consolidated into codec.cpp. WebCodecs instead uses
browser callbacks and a small encoder reconfiguration boundary queue. No
codec driver remains in av_common/. Backend pipeline/host interactions remain
in their respective implementation directories. Encoded packets remain in
MP4-native representation, with no
shared Annex B or NAL-length conversion helper. I420 layout operations live
with Image. AsyncEvent is private under src/utils.

Native asynchronous-error/configuration/lifecycle regression tests now exercise
public typed factories rather than exported test-only native transport hooks.
Native direct-input GStreamer decoders can now rewind their private transport;
browser sessions rebuild as needed. Reset cancels/discards queued outputs.
Native GStreamer tests exercise cancellation, async errors and decoder reuse on
real codec pipelines; declared fake video codecs isolate Dataset coordination.
The real-platform cases are not substitutes for hardware validation.

## Migration

- Include `codecs/av_codec.hpp` for `make_video_encoder()` and
  `make_video_decoder()`. Include the concrete backend headers only for
  their advanced options or direct backend construction.
- Supply a serial asynchronous schedule to the backend factory; configure
  the encoder before encoding. Decoder configuration arrives in VideoSample.
- Replace submit/drain/finish with decode/encode, `try_receive()`,
  `wait_for_output()` and awaited flush.
- Use PacketType::Key/Delta and timestamp/decode_timestamp.
- Forward encoder VideoSample values to the MP4 container; it installs the
  initial decoder configuration, and detects unsupported midstream changes.
- Use Images in Dataset video rows; explicit pack_i420 is available when a
  consumer needs flat CPU bytes. No hidden packing or device transfer occurs.
- Construct Dataset with create/open and metadata, without MP4/track injection.
- Construct a fresh codec after an asynchronous error; Closed cannot reset.

Native encode/decode, metadata, B-frame output, async flush and retained frame
ownership are covered by the codec tests. Dataset usage is demonstrated by the
two-column `workspaces/cpp_dataset.ipynb` notebook. Older standalone C++
examples were removed to avoid maintaining duplicate demonstrations.

## Validation

- **PASS:** All configured native targets compile/link, including tests,
  examples and Dataset/NVIDIA benchmark consumers. Other MP4 comparison callers
  pass syntax checks. Compilation is not a runtime codec-support claim.
- **PASS:** Both WebCodecs C++ WASM fixtures compile/link with Emscripten.
- **PASS:** All 16 public headers compile independently as C++20 units with
  GPAC SDK include paths removed.
- **PASS, bounded unit checks:** typed codec lifecycle, Dataset, adversarial
  independent-track seeking, reserved/delayed track configuration, Fraction,
  metadata/Python fixtures and MP4 container errors. Each completed under a
  second; each had an eight-second limit.
- **PASS, user-authorized extended native validation:** 17/17 CTest software
  tests, including real GStreamer, native Image layouts, independent FFmpeg
  reference pictures/seeks, MP4 edit-list/remux interoperability, concurrency,
  exact clocks and Dataset errors. The complete run took 6.64 seconds. The
  public native encode/decode example also produced eight owning frames.
  A further native codec-suite run passed in 5.80 seconds after adding direct
  public API checks for repeated encoder/decoder flush, requested key frames,
  retained configuration and exact timestamps across the flush boundary.
- **PASS, real Chromium and Firefox:** Each browser passed all 19 supported
  checks across the full run and targeted corrected-error-fixture rerun. Each
  explicitly skipped HEVC `hvc1.1.6.L30.90` as unsupported. Full runs cover
  H.264 B-frames, signed timestamps, Images, changed descriptions, reset,
  destruction, duplicate timestamps, encode/decode, MPDS mixed/open-GOP seeks,
  cropped/odd dimensions, AV1 and 180/240-frame bursts.
- **Fixture migration evidence:** Initial runtime runs exposed old tests that
  omitted configure or assumed submission synchronously reports queued host
  errors. The native tests now preserve the complete encoder decoder_config
  for Annex B; browser duplicate/malformed tests wait for the actual failure
  before constructing a fresh codec. Final full browser runs had 18 passes,
  one stale malformed-input assertion failure and one unsupported skip; the
  corrected malformed case subsequently passed separately in each browser.
  No production backend error was suppressed to make these checks pass.
- **31 October 2026 backend ownership update:** `av_common` is an API and
  bitstream contract only; GStreamer owns its private session state machine,
  while WebCodecs uses browser execution and async callbacks. Both browser
  builds and the full native suite were rerun; the native suite passed 18/18,
  and Chromium/Firefox each passed 19 supported tests with unsupported HEVC
  skipped. A new browser encoder reconfiguration case passed separately in
  both browsers. Jetson was not revalidated on this change.

## Performance / limitations

Native direct-input GStreamer decoding retains its pipeline across seeks and
reusable flush. Other backends reconstruct the transport when required.
See the random-seek performance report for measured native flush costs.
Reference-test remuxing and reader preparation are outside timed operations.

GStreamer maps the common bitrate to known native encoder properties,
including x264, x265 and NVIDIA encoders; unknown plugin bitrate mappings
are rejected rather than guessed. Browser encoding currently supports
H.264 with configured bitrate/framerate; broader encoder families are deferred.
Advanced decoder profile compatibility and hardware key requests need more
platform coverage. GPU-resident interop remains unverified.

Dataset create/open now return awaitable Tasks, without internal `.get()` or
public encoder/decoder factories; native and browser tests verify serial
executor composition. Underlying GPAC/FileIO operations remain synchronous
when dispatched. Transactional filesystem creation, concurrent read/write,
data-codec registration and MP4 sample-description renegotiation remain open.
The pre-existing GPAC submodule change remains separate.

## Next

Verify advanced profiles and GPU/resource lifetime on actual supported devices.
Bounded backpressure and data-codec design remain open.

## Packet-path cleanup and API audit (31 October 2026)

### Implemented

MPDS now passes MP4-native access units unchanged through Dataset,
`MP4Container::read_packet`, and typed codec input/output. Removed both C++
`convert_codec_packet` overloads, the Annex B/NAL length-field rewriting
implementation and explicit-format container read overload. GStreamer
`configure_input` installs the requested codec_data and rejects incompatible
stream formats instead of returning a second format for adaptation. The
GStreamer's private decoder configuration function returns void; WebCodecs uses
the supplied `avcC` `codec_privdata` and length-prefixed AVC packets directly,
without JavaScript `mp4ToAnnexB` or SPS/PPS injection. Encoder chunks and
metadata remain typed. MP4 writes reject incompatible packet descriptions
instead of silently converting bytes. This changes behavior for callers that
previously depended on implicit Annex B or alternate NAL-length conversion:
configure a native-compatible encoder output/caps or provide the correct
MP4-format data instead.

**Validation:** Local native x86-64 CTest 18/18; rebuilt Emscripten fixtures
tested in real Chromium and Firefox, 19 supported tests passed per browser,
zero failures, HEVC capability test skipped per browser as unsupported. Cases
include B-frames, encoder round trips, alternate AVC descriptions, signed
timestamps, reset/failure recovery, open-GOP MPDS Dataset seeks, and high-volume
decoding/encoding. The first browser invocation accidentally used stale WASM
outputs; these results are specifically from the rebuilt fixture directory.
No mock browser or backend tests substitute for the real runs. Jetson NVENC,
NVDEC, and V4L2 paths were not retested.

**Complexity:** The cleanup removes 222 net production source/header lines
(`src/` and `include/`), with no replacement bitstream adapter. All
occurrences of `convert_codec_packet`, `parseAvcC` and `mp4ToAnnexB`
are gone from production and fixture code. The follow-up configuration
cleanup also removes `CodecParameters`, `CodecId`, `BitstreamFormat` and their
conversion source entirely. `VideoDecoderConfig` is now the only codec
configuration contract; MP4-native sample-entry identity, object type and
configuration bytes remain in `TrackInfo`.

**Post-change local CPU benchmark:** TorchCodec 0.9.0 and MPDS, four decoder
threads, same 64x64 H.264 inputs/indices, median of three runs:
B=2 steady 22.1 vs 22.7 µs/frame, exact random 274.1 vs 317.4 µs/read,
and random batch 39.1 vs 55.8 µs/frame, respectively. B=0 steady is
28.5 vs 23.5 µs/frame, so the small-frame overhead remains. These are
different output layouts (I420/RGB) and FFmpeg versions. Initial B=0
decoder plugin startup is still approximately 23.8 ms; this packet cleanup
does not resolve it. See the seek performance report for HD profiling.

### Review of the typed async API

`VideoDecoder` and `VideoEncoder` are separate, configure explicitly, accept
`Packet`/`VideoFrame`, provide `try_receive()` plus awaitable
`wait_for_output()`, and use an async `flush()` barrier. `reset()` cancels,
`close()` is terminal. Preserve the split and native frame ownership: a
single-frame-returning `decode()` cannot handle delayed/B-frame output,
and forcing packed I420 would regress CPU and hardware performance.
`Packet.decode_timestamp` is a necessary MP4 extension to
WebCodecs-style timestamps. A `VideoEncoder` outputs a chunk plus optional
new decoder configuration; Dataset owns the policy rejecting MP4 track
description changes. Backend selection and codec tuning remain runtime,
not MPDS metadata.

### Other similar patterns and ROI

| Priority | Code location / pattern | Review |
| --- | --- | --- |
| High | `av_gstreamer/codec.cpp`: each encoded output re-parses encoder codec strings and constructs/copies `VideoDecoderConfig` and extradata to detect metadata changes | Potential per-frame allocation/copy overhead. Profile per-frame config metadata before caching. Maintain correct renegotiation and initial codec metadata. |
| High | `av_gstreamer/codec.cpp`: async `decode()`/`encode()` command queue has a reported size but no bounded submission/backpressure | Embedded streams can grow unbounded under sustained producer/consumer imbalance. Design an awaited submission or a bounded failure mode without altering the pull output contract. |
| Resolved | Former mixed `TransportBuffer` payloads | The backend carries `Packet` and `VideoFrame` directly, with an internal `EncoderInput` holding a frame and its encode options. No Dataset or external codec API changes. |
| Resolved | Shared codec driver across GStreamer/WebCodecs | `av_common` no longer owns execution. GStreamer owns its ordered codec lifecycle in `codec.cpp`; WebCodecs uses browser callbacks and its own reconfiguration boundary. Check code size and performance separately. |
| Medium | `av_gstreamer/codec.cpp`: GstBuffer allocation and encoded-data copy on submission; `av_webcodecs/codec.cpp`: JS/WASM copies and I420 `copyTo` | Native lifetimes and browser/WASM memory require care. Investigate zero-copy only against benchmarks with retained ownership, hardware decode and reset coverage. |
| Medium | `dataset.cpp`: per-packet coroutine scheduling; GStreamer activity events and public `wait_for_output()` | Previous reduced-yield tests made seek latency worse; retain event-driven waits. Avoid another generic async-iterator layer without a concrete LOC/performance benefit. |
| Resolved | Redundant `VideoDecoderInit` and `VideoEncoderInit` wrappers | Backend factories and Dataset runtime factories now accept `utils::Schedule` directly. |

### Incremental GStreamer cleanup (31 October 2026)

Removed the extra virtual codec interface (`CodecTransport`). The native
command pump then operated on concrete GStreamer sessions, declared alongside
their private factories in `av_gstreamer/backend.hpp`. Replaced the
fake-transport driver test with a real GStreamer cancellation/recovery case.
Backend source size: 1,981 → 1,935 LOC. Native CTest: 17/17; three additional
GStreamer passes under `G_DEBUG=fatal-criticals`. No hardware or matched
performance benchmark was run. Simplifying the remaining command pump is a
separate increment. The 6 November cleanup subsequently consolidated the
pipeline and lifecycle into `av_gstreamer/codec.cpp` and removed both
`backend.hpp` and `session.cpp`.

GStreamer and WebCodecs receive `VideoDecoderConfig` directly. MP4 also
exposes `VideoDecoderConfig` directly through `video_config()`; it derives the
RFC 6381 codec string with GPAC's
`gf_media_get_rfc_6381_codec_name()` and caches it for the active sample
description. No shared codec-parameter or bitstream-format conversion layer
remains. GStreamer owns its caps and packet-framing mapping. MP4 data-track
configuration is a separate container concern. `add_data_track(timescale, track_id)` immediately installs the `mett`
sample description; `add_video_track(timescale, track_id)` reserves its stable
track index and `write_video_sample(track, VideoSample)` installs a configuration
when provided, then writes the optional packet. Indexed `read_video_sample` provides
the configuration on the first read or after a jump. The generic
`MediaKind`/`reserve_track`/`configure_track`
entry points and convenience video-track overload are gone;
the former `CodecId` and Dataset's synthetic codec-configuration call were removed.
Dataset's external API and row behavior are unchanged.

The major local x86-64 seek bottlenecks from the separate performance report
remain FFmpeg decoding, native flush and plugin cold initialization. Packet
conversion removal does not address the native flush or cold-start costs.
Do not add a direct-libavcodec backend solely to eliminate these issues.
