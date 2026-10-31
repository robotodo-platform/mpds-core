# Typed video API migration — 30 October 2026

## Change

The approved breaking design replaces the public polling CodecSession and
mixed MediaBuffer with VideoDecoder and VideoEncoder, following WebCodecs
configuration/frame/chunk boundaries. Factories return Unconfigured codecs.
Encoder input is VideoFrame retaining an owning or backend-native image; decoder input is an
EncodedVideoChunk. The current API exposes nonblocking `try_receive()` and
awaitable `wait_for_output()`; errors propagate through these operations and
`flush()`. Native backend callbacks remain private. The public surface contains no backend classes,
PassthroughSession, RawVideoInput or legacy session aliases.

`flush()` queues a barrier immediately, including before its returned Task is
started. It resolves after preceding outputs have entered the pull queue and leaves the codec
Configured. A decoder needs Key input after configure/flush. `reset()` aborts
pending flushes/work and returns to Unconfigured. `close()` is final,
idempotent, releases resources and discards queued output. Backend errors
close the codec, and pending waits surface errors.

Timestamps remain exact Fraction seconds. WebCodecs microseconds and GStreamer
nanoseconds are transport details: quantization collisions fail explicitly.
EncodedVideoChunk.decode_timestamp preserves native/container DTS as an explicit
extension. Encoder metadata carries decoder_config initially and on changes.

Dataset factories take direction-specific codec factories; encoder factories
return configured encoders. Dataset configures decoders from persisted stream
descriptions. Video feature values are Images, opaque data values are Bytes.
Whole-row key/type/clock validation precedes submission; failures after side
effects fail the writer closed. Missing encoder metadata or mid-track decoder
configuration changes fail closed. Metadata-free MP4s are rejected by open.

## Reason and implementation boundaries

`include/mpds` is for public contracts only. GPAC callback declarations and
handles live directly in mp4.cpp. Dataset's container constructor, registration
hooks, test friend and metadata setters are removed. Test setup uses public
create/open; reference MP4s are explicitly remuxed with an MPDS declaration in
test code. There is no production DatasetAccess layer.

Removed mp4_backend.hpp, dataset_access.hpp, transport.hpp, video_codec.hpp,
gstreamer_transport.hpp, video_codec.cpp and codecs/utils.cpp. The private
av_common/codec.hpp and av_common/codec.cpp consolidate shared async-pull state, ordering,
flush and cancellation; it avoids duplicating that behavior in the two
backends. Backend pipeline/host interactions remain in av_gstreamer/ and
av_webcodecs/. Encoded packets remain in MP4-native representation, with no
shared Annex B or NAL-length conversion helper. I420 layout operations live
with Image. AsyncEvent is private under src/utils.

Native asynchronous-error/configuration/lifecycle regression tests now exercise
public typed factories rather than exported test-only native transport hooks.
Native direct-input GStreamer decoders can now rewind their private transport;
browser sessions rebuild as needed. Reset cancels/discards queued outputs.
Unit-only fake transports
exercise the actual shared driver, and declared fake video codecs isolate
Dataset coordination. These do not count as real platform validation.

## Migration

- Include `codecs/gstreamer.hpp` or `codecs/webcodecs.hpp` for backend selection.
- Supply a serial asynchronous schedule, configure, then decode/encode.
- Replace submit/drain/finish with decode/encode, `try_receive()`,
  `wait_for_output()` and awaited flush.
- Use EncodedVideoChunkType::Key/Delta and timestamp/decode_timestamp.
- Persist initial decoder_config from encoded metadata; later chunks may omit it.
- Use Images in Dataset video rows; explicit pack_i420 is available when a
  consumer needs flat CPU bytes. No hidden packing or device transfer occurs.
- Construct Dataset with create/open and metadata, without MP4/track injection.
- Construct a fresh codec after an asynchronous error; Closed cannot reset.

`examples/video_codec.cpp` demonstrates public native encode/decode, metadata,
B-frame output, async flush and retained frame ownership. `hello_world.cpp`
remains the data-only first-run example. No JS/Python binding implementation is
introduced; existing deferred drafts still require migration when resumed.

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
- **Current pull-interface update:** 18/18 configured local native tests pass,
  including GStreamer and Dataset. The matched local H.264 benchmark shows
  no meaningful regression against the preceding callback build. TorchCodec
  is faster for individual random seeks but slower for steady sequential
  decoding with four MPDS decoder workers. The WebCodecs WASM/browser and
  Jetson targets were not revalidated after callback removal.

## Performance / limitations

Native direct-input GStreamer decoding retains its pipeline across seeks and
reusable flush. Other backends reconstruct the transport when required.
See the random-seek performance report for measured native flush costs.
Reference-test remuxing and reader preparation are outside timed operations.

GStreamer generic bitrate is rejected because encoder property units differ;
select explicit native encoder properties. Browser encoding currently supports
H.264 with configured bitrate/framerate; broader encoder families are deferred.
Advanced decoder profile compatibility and hardware key requests need more
platform coverage. GPU-resident interop remains unverified.

Synchronous Dataset::create still waits on initialization and must not run on
its own dispatcher/event-loop thread. Browser async create/open, transactional
filesystem creation, concurrent read/write, data-codec registration and MP4
sample-description renegotiation remain open. The pre-existing GPAC submodule
change remains separate.

## Next

Verify advanced profiles and GPU/resource lifetime on actual supported devices.
Browser async creation, bounded backpressure and data-codec design remain open.

## Packet-path cleanup and API audit (31 October 2026)

### Implemented

MPDS now passes MP4-native access units unchanged through Dataset,
`MP4Container::read_packet`, and typed codec input/output. Removed both C++
`convert_codec_packet` overloads, the Annex B/NAL length-field rewriting
implementation and explicit-format container read overload. GStreamer
`configure_input` installs the requested codec_data and rejects incompatible
stream formats instead of returning a second format for adaptation. The
private `CodecTransport::configure_input` now returns void; WebCodecs uses
the supplied `avcC` `description` and length-prefixed AVC packets directly,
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
are gone from production and fixture code. The remaining
`CodecParameters` description is required by the native container and
backend caps, not a conversion contract.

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
`EncodedVideoChunk`/`VideoFrame`, provide `try_receive()` plus awaitable
`wait_for_output()`, and use an async `flush()` barrier. `reset()` cancels,
`close()` is terminal. Preserve the split and native frame ownership: a
single-frame-returning `decode()` cannot handle delayed/B-frame output,
and forcing packed I420 would regress CPU and hardware performance.
`EncodedVideoChunk.decode_timestamp` is a necessary MP4 extension to
WebCodecs-style timestamps. A `VideoEncoder` outputs a chunk plus optional
new decoder configuration; Dataset owns the policy rejecting MP4 track
description changes. Backend selection and codec tuning remain runtime,
not MPDS metadata.

### Other similar patterns and ROI

| Priority | Code location / pattern | Review |
| --- | --- | --- |
| High | `av_common/codec.cpp`: each encoded output re-parses encoder codec strings and constructs/copies `VideoDecoderConfig` and extradata to detect metadata changes | Potential per-frame allocation/copy overhead. Profile per-frame config metadata before caching. Maintain correct renegotiation and initial codec metadata. |
| High | `av_common/codec.cpp`: async `decode()`/`encode()` queue has a reported size but no bounded submission/backpressure | Embedded streams can grow unbounded under sustained producer/consumer imbalance. Design an awaited submission or a bounded failure mode without altering the pull output contract. |
| Resolved | `av_common/codec.hpp`: mixed `TransportBuffer` payloads | The codec driver and backends now carry `EncodedVideoChunk` and `VideoFrame` directly, with an internal `EncoderInput` holding a frame and its encode options. No Dataset or external codec API changes. |
| Medium | `av_common/codec.cpp`: shared `CodecTransport` submit/drain pump duplicates typed codec concepts | The private layer currently centralizes flush, cancellation and queue ordering across GStreamer/WebCodecs. Removing it wholesale could *increase* LOC and duplicate lifecycle logic. Benchmark and compare an actual smaller replacement before changing. |
| Medium | `av_gstreamer/codec.cpp`: GstBuffer allocation and encoded-data copy on submission; `av_webcodecs/codec.cpp`: JS/WASM copies and I420 `copyTo` | Native lifetimes and browser/WASM memory require care. Investigate zero-copy only against benchmarks with retained ownership, hardware decode and reset coverage. |
| Medium | `dataset.cpp`: per-packet coroutine scheduling; `CodecTransport` event and public `wait_for_output()` mechanisms | Previous reduced-yield tests made seek latency worse; retain event-driven waits. Avoid another generic async-iterator layer without a concrete LOC/performance benefit. |
| Low | `VideoDecoderInit` and `VideoEncoderInit` contain only identical `Schedule` fields | Small redundant types, but keeping type-specific factory contracts costs little. Consolidate only alongside another API change, not as isolated churn. |

Codec transport now passes `VideoDecoderConfig` directly between the driver
and GStreamer/WebCodecs. MP4 sample descriptions still use `CodecParameters`
at the container boundary; their conversion helpers live in
`av_common/bitstream.cpp` rather than `mp4.cpp`. MP4 data-track configuration
is a separate container concern, not a reason to expose `CodecParameters` to
codecs. `add_data_track(timescale, track_id)` immediately installs the `mett`
sample description; `add_video_track(timescale, track_id)` reserves its stable
track index and `configure_video_track(track, VideoDecoderConfig)` installs the
negotiated description. The generic `MediaKind`/`reserve_track`/`configure_track`
entry points and convenience video-track overload are gone;
`CodecId::Data` and Dataset's synthetic codec-configuration call were removed.
Dataset's external API and row behavior are unchanged.

The major local x86-64 seek bottlenecks from the separate performance report
remain FFmpeg decoding, native flush and plugin cold initialization. Packet
conversion removal does not address the native flush or cold-start costs.
Do not add a direct-libavcodec backend solely to eliminate these issues.
