# Enhancement Proposal: Simplify Video Codec Configuration

**Status:** Core cleanup implemented — 2 November 2026; codec-ID contract audit pending

## Goal

Use `VideoDecoderConfig` as the single codec-configuration contract across
MP4, GStreamer and WebCodecs. Keep MP4 sample-entry details in the container
and GStreamer negotiation/framing details in the GStreamer backend.

## Implemented changes

### Canonical configuration

- Removed `CodecParameters`, `CodecId` and `BitstreamFormat`.
- Removed `decoder_config()` / `codec_parameters()` conversion functions.
- Deleted `include/mpds/codecs/bitstream.hpp` and
  `src/codecs/av_common/bitstream.cpp`, including the local RFC 6381 formatter.
- Removed the deleted source from CMake. No compatibility wrapper or
  replacement shared codec/framing abstraction remains.
- `VideoDecoderConfig` is passed directly through codec output, MP4
  configuration, GStreamer and WebCodecs. Its fields are `codec_id` (RFC 6381)
  and `codec_privdata` (codec-specific initialization bytes). The same
  `codec_id` name is used for the encoder request and `codec_privdata` for
  the matching MP4 track information.

### MP4

- Kept the existing `MP4Container::video_config()` API.
- Kept GPAC's `gf_media_get_rfc_6381_codec_name()` as the source of codec
  strings when reading MP4. The result is cached for the track's active sample
  description; no per-frame parsing or new cache abstraction was added.
- MP4-native sample-entry identity, object type, decoder configuration bytes
  and dimensions remain in `TrackInfo`.
- MP4 writing maps the codec string directly to its sample entry and retains
  the exact `avc1` / `avc3` and `hvc1` / `hev1` distinctions.
- JPEG-in-MP4 retains GPAC's `mp4v.6C` string. The writer no longer accepts
  private `jpeg` or `mjpg` aliases for the same path.

### Codec backends and tests

- GStreamer continues to consume `VideoDecoderConfig` directly. Caps,
  codec-data and Annex B / length-prefixed framing remain backend-local.
- GStreamer tests now validate actual NAL framing at the packet boundary
  rather than relying on a shared `BitstreamFormat` enum.
- WebCodecs fixtures pass the codec string explicitly. Their MP4 codec-string
  probe uses `MP4Container::video_config()` and GPAC, rather than recreating
  RFC 6381 formatting in a shared helper.
- Migrated browser Dataset/WebCodecs fixtures, adversarial and GStreamer tests,
  typed codec fakes, and MP4 benchmark consumers.
- Audited both GStreamer factory paths. The injected-pipeline path accepts an
  already assembled private graph for tests; it does not duplicate codec
  string parsing or introduce another codec configuration representation.

## Validation

- Native CMake build: passed, including examples, native tests and benchmarks.
- GStreamer integration tests: passed.
- Codec, MP4/isomedia, adversarial Dataset and other focused tests: passed.
- Browser runner syntax check (`node --check`): passed.
- Both browser C++ fixtures passed a host C++20 syntax-only check with
  `__EMSCRIPTEN__` defined and a minimal SDK declaration stub. The actual
  Emscripten build and real-browser execution were not run; `emcmake` and
  `emcc` are unavailable in this environment.
- Full native CTest: 15/18 passed. Three outstanding failures are outside the
  codec-configuration cleanup and remain to be investigated separately:
  `mpds_io_dataset_tests` (empty-writer close does not produce a decoder
  configuration), `mpds_reserved_track_dataset_tests` (an expected rejection
  is not raised), and `mpds_dataset_benchmark_smoke` (decoded frame size
  mismatch). The GStreamer suite itself passed.
- No performance benchmark was run: this removes a conversion layer and
  delegates MP4 codec-string generation to GPAC; it does not alter the
  per-frame codec path.

## Scope exclusions

- No changes to encoder/decoder construction, codec sessions or scheduling.
- No MP4 persistence-format change.
- No custom GPAC API or GPAC fork modification.
- No generic RFC 6381 parser shared across backends.
- No unrelated Dataset or GStreamer session refactoring.

## Open follow-up: remove artificial codec-ID restrictions (3 November 2026)

**Status:** Partially implemented — 3 November 2026. Negotiated GStreamer
codec strings now come from `gst_codec_utils_caps_get_mime_codec()` instead
of manual AVC/HEVC/AV1 parsing. Native encoder selection uses bare family
identifiers instead of fabricated profile/level strings; bare codec requests
are accepted by the GStreamer family selector. Remaining qualified-request
semantics and WebCodecs support still require review.

**Contract:** Keep `VideoEncoderConfig::codec_id` backend-neutral. A bare RFC 6381
sample-entry identifier (e.g. `avc1`, `hvc1`, `av01`) selects the codec
without imposing a profile/level; a qualified identifier conveys additional
constraints. Empty selects the backend default. Explicit constraints must not
be silently ignored; unsupported requirements must fail explicitly.

- **GStreamer (resolved):** Bare `avc1`/`hvc1`/`av01` codec families are
  supported. Default plugins select using the media family determined once.
- **GStreamer (resolved):** `gstreamer_encoder_codec()` and the private
  pipeline path no longer fabricate profile/level strings. The final
  description comes from negotiated GStreamer caps.
- **GStreamer:** The ordinary factory does not fully convey requested AVC
  profile/level; the custom pipeline only recognizes Baseline/Main/High and
  ignores level. Consolidate behavior and delegate constraints to the backend,
  without a generic RFC 6381 validation framework.
- **GStreamer/WebCodecs:** Strict equality of requested and produced RFC 6381
  strings can reject compatible output (including lower valid levels). Review
  satisfaction semantics rather than enforcing string identity.
- **WebCodecs:** The encoder rejects bare `avc1`; translate it to a concrete
  backend-supported configuration. Review the decoder bridge's omission of
  `avc3` / `hev1` while preserving their bitstream requirements.
- **MP4:** `sample_entry_for_codec()` rejects bare IDs; this is lower
  priority because MP4 writing normally receives the **actual negotiated**
  `VideoDecoderConfig`, not the encoder request. Do not relax persistence
  validation without need.
- **Dataset (resolved):** `src/dataset.cpp` now passes optional framerate
  unchanged, without substituting 30 fps. Preserve per-frame timestamps and VFR.
- **WebCodecs:** Validate the configured input pixel format against the
  implementation's supported input; review the fixed 16,384-pixel ceiling
  separately against actual backend/platform limits.

**Guardrails:** Keep distinct `avc1`/`avc3` and `hvc1`/`hev1`
parameter-set semantics, required MP4 codec private data, and WebCodecs'
need for concrete codec strings internally. Avoid duplicate paths, new codec
hierarchies, or speculative compatibility code. Review qualified constraint
semantics before implementing; then add focused regression coverage.

## Deferred: Jetson V4L2 CUDA device-index warning (16 November 2026)

- Selecting `DeviceType::CUDA` should choose available NVIDIA hardware codecs on
  Jetson Orin, without requiring an explicit device index.
- V4L2 ignores a supplied GPU index rather than injecting `gpu-id` or
  rejecting the request. The decoder's native output memory remains an
  implementation detail.
- TODO: Issue a backend warning if a nonzero index is supplied but cannot be
  honored. Defer until an appropriate logging mechanism exists; do not add
  `std::cout`/`std::cerr` just for this warning.
