# Codec–container API audit — 2026-11-08

## Scope and result

This change prepares MPDS for nonvideo codecs without implementing JSON, NPY,
ArrayCodec, data-track Dataset integration, or a second codec pipeline.
It intentionally changes the native C++ API. No legacy forwarding paths remain.

### Codec and container packet boundary

- Removed the redundant MP4 `Sample` structure. The common `mpds::Packet`
  is the one encoded sample exchanged by both codecs and MP4 storage.
- A packet carries rational PTS, optional DTS/duration, key/delta indication,
  encoded bytes, and an optional 1-based sample-description index.
  The container alone converts rational times into ISO BMFF track ticks.
- `VideoSample` and `DataSample` use the same `EncodedSample<DecoderConfig>`
  envelope. A config-only sample and configuration changes remain valid;
  `codec_privdata` is the name used by both decoder configurations.
- Added header-only `DataEncoder` / `DataDecoder` contracts and a logical
  `DataValue` variant of `Scalar`, `Tensor`, and `Object`. No format-specific
  codec or factory is implemented.

### Sample descriptions

- Replaced the flat union-of-everything `SampleDescription` with format-specific
  `Video`, `Text`, `Xml`, `Uri`, and `Opaque` alternatives.
- Retained all supported MP4 descriptions, per-sample description indices,
  unknown generic entries, and lossless URI-child preservation for remux.
- `Uri::codec_privdata` corresponds specifically to the optional ISO BMFF
  `uriI` box; it is not a promise that arbitrary descriptions can store bytes
  in a universal initializer box. Codec-to-sample-description mapping belongs
  with a format-specific track adapter, not the logical dataset schema.

### MP4Container surface

- `add_track(TrackInfo)` is the one track-creation path, accepting either an
  unconfigured track or declared descriptions. Removed `add_data_track`
  and `add_video_track`.
- `write_sample(track_index, Packet)` is the one generic sample write path.
  Removed `write_data_sample`.
- Removed unused `track_for_stream_key` and the redundant public raw-tick
  `timestamps` view. Callers use rational `presentation_times`; internal
  tick-based sample lookup is private.
- Standardized `TrackIndex` parameter and video-reader/writer member names
  to `track_index` / `track_index_`.
- Retained video-specific sample configuration/read helpers for existing codec
  callers. Moving them into existing video track adapters is a possible
  **separate** cleanup, but was not necessary to establish the data packet
  contract and would require replacing working codec call sites.

## Remaining boundaries and cautions

- No `DataEncoder` or `DataDecoder` implementation, Dataset dispatch, nor
  JSON format handler exists yet. The interfaces compile, but behavior is not
  claimed to be complete.
- The `Packet::duration` field is still not independently persisted by the
  current MP4 sample writer. A future duration-sensitive data codec requires
  explicit design and tests rather than assuming lossless duration round-trip.
- GPAC format-specific sample-description rules still govern what is permitted
  on disk. A `DataDecoderConfig::codec_privdata` byte vector does not imply
  every standard sample entry has a corresponding generic extension box.
- Existing video decoder progression, concurrency, seek/reorder machinery
  stays in the video reader; it is not copied into data codecs.
- Browser WASM compilation and runtime tests require an Emscripten/browser
  environment, separate from the native suite.

## Validation

The native build exercises the new data-codec type contract in the codec test.
The full applicable CTest suite exercises generic packet storage, GPAC
metadata entries, sample-description changes, remux, video decode, Dataset
operations, and NVIDIA codec integration. The CUDA-memory handoff test requires
the CUDA-enabled GStreamer build and is excluded in this local configuration.
