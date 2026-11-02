# Architecture and API boundaries

**Status:** The AV API defines separate typed VideoDecoder and VideoEncoder
interfaces, async-pull output and ordered configuration/flush. Dataset uses
owning Images for video and opaque Bytes for data. Codec registration and typed
data serialization remain deferred. No Python/JavaScript bindings are being
introduced. The configured x86-64 native suite passes 18/18 tests. Real Chromium and
Firefox browser runs pass the supported cases and skip explicitly unsupported
HEVC. GPU hardware platforms require separate verification.

## Source organization

```text
mpds-core/
├── include/mpds/             # Public C++ APIs, organized by domain
│   ├── codecs/
│   ├── container/
│   ├── datatypes/
│   └── utils/
├── src/
│   ├── codecs/
│   │   ├── av_common/        # Codec/bitstream utilities only
│   │   │   └── bitstream.cpp
│   │   ├── av_gstreamer/     # Native GStreamer session and pipeline internals
│   │   │   ├── codec.cpp
│   │   │   ├── backend.hpp
│   │   │   ├── session.cpp
│   │   │   └── pipeline.hpp
│   │   └── av_webcodecs/      # WebAssembly-only WebCodecs backend
│   │       ├── codec.cpp
│   │       └── webcodecs.mjs  # Browser transport, not a binding
│   ├── container/
│   │   └── mp4.cpp
│   ├── datatypes/
│   │   ├── buffer.cpp
│   │   ├── tensor.cpp
│   │   └── image.cpp
│   ├── utils/                # Fraction, IO, async primitives
│   ├── metadata.cpp
│   └── dataset.cpp
├── tests/
│   └── browser/              # Real browser runner + C++ WASM fixtures
├── bindings/
│   ├── js/                   # Deferred
│   └── python/               # Deferred
├── benchmarks/
├── thirdparty/
└── docs/
    └── _internal/           # Engineering protocol and audit
```

`av_common` contains no codec session, dispatcher or command pump. GStreamer
owns its serial session and internally assembled pipeline; WebCodecs uses
browser-owned execution and callback delivery, with a local queue only for
ordered encoder reconfiguration. Neither backend's internal types are installed. Packet representation conversions live in
`container/mp4.cpp`; explicit CPU I420 packing lives in `datatypes/image.cpp`.
There are no separate transport, factory or MP4 backend headers.

`include/mpds` contains supported public APIs only. GPAC callback declarations
and handles live directly in `mp4.cpp`. Dataset has no container constructor,
track-registration hooks, test friendship or DatasetAccess layer. Tests use
public create/open factories. Reference-test convenience code belongs in
`tests/`; plain MP4 reference inputs are explicitly remuxed with an MPDS schema
before Dataset reads. Deferred binding drafts are not an active consumer.

## Responsibilities

| Layer | Owns | Excludes |
| --- | --- | --- |
| `codecs` | Media encode/decode, backend/device selection, raw frame negotiation, asynchronous codec lifecycle; future data codecs | MP4 sample indexing and Dataset selection |
| `container` | MP4 track IDs, samples, sample descriptions, timing/indexing, seeking, persistence | Feature serialization and codec policies |
| `datatypes` | `Buffer`, `Tensor`, `Image`, device/plane/stride and value ownership | Format- or backend-specific behavior |
| `DatasetSpec` / `DType` (v2 model) | Ordered named columns, scalar/image/array type descriptions and JSON serialization | Runtime buffers, MP4 track IDs, codec choice |
| `Metadata` | Declarative MPDS schema and feature properties | Runtime encoder/device choice |
| `Dataset` | MPDS metadata-driven feature resolution, asynchronous reads/writes, sparse coordinates, independent seeks, lifetime and errors | GStreamer, GPAC and codec-specific internals |

**Native video frame layout:** A single VideoFrame type retains backend-owned
frame storage until pixel access is requested. GStreamer retains GstSample and
maps I420/NV12 planes on demand; WebCodecs retains transferred browser bytes and
normalizes their layout on demand. Image describes pixel storage and strides,
not color metadata. Color interpretation remains in the codecs. Native
hardware-frame zero-copy and cross-backend interop are not yet implemented.

A Dataset is an **MPDS dataset backed by MP4**. Generic MP4 inspection belongs
to MP4Container. Dataset::open rejects files without MPDS metadata.
The typed v2 `DatasetSpec` is currently a standalone schema model; Dataset
I/O still uses the existing `Metadata` / `FeatureInfo` path. Connecting v2
schema to track-title matching and Dataset create/open remains separate work.

For v2, use native MP4 `trak/udta/name` as the column identity.
`MP4Container::track_for_title()` resolves names and rejects ambiguity;
physical indexes and track IDs are not schema identities. Reserve a track
only after the Dataset knows its timescale (first nonzero timestamp, or
an explicit runtime override); the container already reserves video tracks
before decoder parameters are known. No scalar/array encoding is implemented
at this stage. Empty MP4 writers without any media sample currently do not
produce readable files; do not synthesize samples to hide this.

## Codec and Dataset API

`codecs/av_codec.hpp` contains VideoDecoder, VideoEncoder, their configuration,
init callbacks, VideoFrame, Packet and output metadata. It contains
no mixed raw/encoded buffer, polling session, backend configuration, raw-input
descriptor or capability query. Packet uses Key/Delta and exact
Fraction timestamps; optional decode_timestamp is an explicit native/container
extension because WebCodecs does not expose DTS. MJPEG uses the native codec
string `mjpeg`; H.264/HEVC/AV1 use RFC 6381 strings.

Configure before decode/encode. Outputs and errors run on the caller-owned,
asynchronous serial schedule. flush queues immediately and resolves after prior
inputs and their output callbacks, retaining configuration. A decoder requires
a key chunk after configure/flush. reset aborts queued work/flushes and returns
to Unconfigured; close is final and idempotent. Backend errors close the codec.
Queued callbacks from an old configuration are suppressed. Callback code may
close or destroy its codec. The dispatcher must outlive the codec and pending
operations. Calls on a codec must be serialized.

GStreamer EOS is terminal, so reusable flush currently recreates its private
pipeline before resolving. The shared implementation also recreates browser
transports at that boundary. This cost has not been benchmarked. Reusable native flush and key requests have direct typed API coverage.
Hardware resource/state transitions still require fresh validation.

GStreamer caps/elements/CUDA contexts and typed factories are in
`codecs/gstreamer.hpp`; browser factories are in `codecs/webcodecs.hpp`.
GStreamer generic bitrate is rejected: pipeline property units differ by
encoder, so use explicit typed backend properties. Browser encoding currently
supports H.264, configured bitrate and floating-point framerate; other encoder
families remain unsupported. MP4 persists native encoded access units without
packet conversion. Decoder configuration supplies avcC/hvcC/av1C; native
backends must accept that packet format or reject it at configuration time.

Dataset::create(path/FileIO, schema, schedule, encoder_factory) accepts a factory
returning a configured VideoEncoder per video feature. Dataset::open accepts a
VideoDecoder factory; Dataset configures decoders from persisted descriptions.
Video rows carry Image, opaque data rows carry Bytes. No public packed-video
byte compatibility path remains. Runtime backend choices do not enter metadata.
Encoder output metadata supplies the decoder description; missing initial
metadata or changed descriptions fail closed because MP4 renegotiation is not
implemented. Dataset caches descriptions across chunks that omit metadata.

Dataset constructs its container internally. Native callers can omit the serial
schedule; WASM callers must supply one. Creation still blocks on initialization
and must become asynchronous before browser event-loop creation is supported.
Do not call the synchronous create factory on its own dispatcher thread.

Each feature has its own exact Fraction clock. Construction only stores the
components; numeric use validates, and component access reduces without mutable
caches. Parsing validates external clocks immediately. Whole-row keys/types and
clock representability are checked before submission; downstream failures after
side effects make a writer unusable. Dimension/layout checks remain codec-owned.
Concurrent reads/writes and a custom data-codec registry are future work.

## Correctness gates for API changes

- Preserve existing Python-created MPDS media, feature types, and
  metadata semantics, but do not mechanically port PyAV stream hooks.
- When typed data codecs are reintroduced, validate JSON, NPY and
  ArrayCodec against independent fixtures; reject pickled/object NPY
  arrays by default. Until then, retain their encoded bytes exactly.
- Preflight a whole row's keys, values and timestamp representability
  before submitting to codecs; fail closed after partial side effects.
- Make sparse/multitrack seeking correct with independent keyframe
  boundaries, B-frames, exact timestamps and delayed output.
- Keep ownership valid beyond parser, codec, Dataset and device
  lifetimes. Use real native/browser/hardware implementations for
  codec validation; no fake WebCodecs backend.

See [Development Plan R3](dev-plan-r3.md) for priorities and active work.
