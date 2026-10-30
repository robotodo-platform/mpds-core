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
av_webcodecs/. Packet representation conversion lives with MP4; I420 layout
operations live with Image. AsyncEvent is private under src/utils.

Native asynchronous-error/configuration/lifecycle regression tests now exercise
public typed factories rather than exported test-only native transport hooks.
The old unused backend rewind/reset and browser reset host paths are removed;
reset cancels/discards the configured transport. Unit-only fake transports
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

To implement reusable flush over terminal native EOS,
the driver recreates a transport before resolving; browser transports currently
follow the same rule. Reset/configure also discard the previous transport.
This may regress seek/resource costs relative to graph-preserving reset and
requires measurement after correctness validation. Reference-test remuxing and
reader preparation are outside benchmark timed operations.

GStreamer generic bitrate is rejected because encoder property units differ;
select explicit native encoder properties. Browser encoding currently supports
H.264 with configured bitrate/framerate; broader encoder families are deferred.
Advanced decoder profile compatibility and hardware key requests need more
platform coverage. GPU-resident interop remains unverified.

Synchronous Dataset::create still waits on initialization and must not run on
its own dispatcher/event-loop thread. Browser async create/open, transactional
filesystem creation, concurrent read/write, data-codec registration and MP4
sample-description renegotiation remain open. No commit was created; the
pre-existing GPAC submodule change is preserved.

## Next

Measure transport recreation and Dataset seeking with matched reference pictures;
verify advanced profiles and GPU/resource lifetime on actual supported devices.
Browser async creation, bounded backpressure and data-codec design remain open.
