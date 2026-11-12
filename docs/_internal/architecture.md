# Architecture and API boundaries

**Status:** The codec API defines separate typed VideoDecoder/VideoEncoder and
DataDecoder/DataEncoder interfaces. Video uses async-pull output and ordered
configuration/flush. Dataset uses the V2-only DatasetSpec with `Image` columns
for video and JSON `Object` columns for structured data. V1 metadata parsing,
Dataset overloads and compatibility dispatch have been removed; V1 files are
rejected. JSON data is supported by the native data codec. Language bindings
are owned by the separate `mpds-python` and `mpds-js` projects; historical
binding experiments are described in the [Dataset API review](reports/dataset-api-review.md)
and [Python binding evaluation](reports/python-dataset-bindings.md). Native and
real-browser validation results are recorded in the development reports. GPU
hardware platforms require separate verification.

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
│   │   ├── data_json/        # JSON codec
│   │   ├── av_gstreamer/     # Native GStreamer codec and pipeline internals
│   │   │   ├── codec.cpp     # Pipeline ownership and async codec lifecycle
│   │   │   ├── image.hpp
│   │   │   └── pipeline.hpp  # Private graph-construction data
│   │   └── av_webcodecs/    # WebAssembly-only WebCodecs backend
│   │       ├── codec.cpp
│   │       └── webcodecs.mjs  # Browser transport, not a binding
│   ├── container/
│   │   ├── mp4.cpp
│   │   ├── mp4_track_decoder.*
│   │   └── mp4_track_encoder.*
│   ├── datatypes/
│   │   ├── buffer.cpp
│   │   ├── tensor.cpp
│   │   └── image.cpp
│   ├── utils/                # Fraction, IO, async primitives
│   └── dataset.cpp          # Dataset and DatasetSpec implementation
├── tests/                   # C++ tests including WebCodecs WASM fixtures
├── scripts/                 # C++ WebCodecs browser test harness
├── benchmarks/
├── thirdparty/
└── docs/
    └── _internal/           # Engineering protocol and audit
```

`dataset.cpp` selects the backend from the explicit per-column codec selector, with the schema providing only the default. There is no separate factory implementation or resolver registry. GStreamer
owns its pipeline and serial async codec lifecycle in `codec.cpp`; WebCodecs uses
browser-owned execution and callback delivery, with a local queue only for
ordered encoder reconfiguration. Neither backend's internal types are installed.
There is no separate GStreamer backend header, session implementation or
forwarding driver layer.
Packet representation conversions live in `container/mp4.cpp`; native I420/NV12
plane packing is confined to `av_gstreamer/codec.cpp`.
There are no separate transport, factory or MP4 backend headers.

`include/mpds` contains supported public APIs only. GPAC callback declarations
and handles live directly in `mp4.cpp`. Dataset has no container constructor,
track-registration hooks, test friendship or DatasetAccess layer. Tests use
public create/open factories. Reference-test convenience code belongs in
`tests/`; plain MP4 reference inputs are explicitly remuxed with an MPDS schema
before Dataset reads. Python bindings are developed in the separate `mpds-python`
project; JavaScript/TypeScript Dataset bindings belong in `mpds-js`.

## Responsibilities

| Layer | Owns | Excludes |
| --- | --- | --- |
| `codecs` | Video/data encoding and decoding; video backend/device selection, raw-frame negotiation and async lifecycle | MP4 sample indexing and Dataset selection |
| `container` | MP4 track IDs, samples, sample descriptions, timing/indexing, seeking, persistence | Feature serialization and codec policies |
| `datatypes` | `Buffer`, `Tensor`, virtual `Image`, `TensorImage`, pixel format, ownership | Codec- or backend-specific behavior |
| `DatasetSpec` / `DType` | Named-column schema map, scalar/image/tensor type descriptions and V2 JSON serialization | Runtime buffers, MP4 track IDs, codec choice |
| `Dataset` | V2 schema-driven column resolution, asynchronous reads/writes, sparse coordinates, independent seeks, lifetime and errors | GStreamer, GPAC and codec-specific internals |

**Native video frame layout:** `Image` is the four-method virtual interface:
`pixel_format()`, `width()`, `height()` and `tensor()`. `TensorImage` is the
concrete tensor/CPU-buffer-backed implementation; `GStreamerImage` and
`WebCodecsImage` remain backend-private. `tensor()` returns one tensor:
RGB24 (`[H,W,3]`) and GRAY8 (`[H,W]`) share compatible storage, while
YUV420P/NV12 materialize RGB24 as needed. No implicit device transfer is allowed.
YUV420P/NV12 use their conventional chroma-plane order. The `PixelFormat` enum uses
`GRAY8`, `RGB24`, `YUV420P`, and `NV12`, with `L` and `RGB` aliases. The V2
schema serializes these using FFmpeg-style strings `gray`, `rgb24`, `yuv420p`,
and `nv12`; pre-rename strings are intentionally unsupported. Dataset
specs use logical shape (RGB HWC, others HW). `ImageSpec` is declared in
`datatypes/image.hpp`, `TensorSpec` (formerly `ArraySpec`) and `DataType`
in `datatypes/tensor.hpp`, and `DatasetSpec` / `DType` in `dataset.hpp`.
The V2 `"array"` wire type is unchanged.
GStreamer retains `GstSample` natively; a compatible native source and encoder
input can share the same `GstMemory` through a shallow `GstBuffer` header copy.
GStreamer uses one input mechanism for both directions: `gst_pad_push()`
on an `identity` source with negotiated `GstCaps` events. Encoder graphs
insert a native GStreamer `queue` after that source so independent streams
can encode concurrently; decoders omit the queue for low-latency random access.
GStreamer renegotiates memory features; MPDS has no input-memory setting
and does not select GPUs based on incoming frames. For NVENC, `cudaupload`
accepts CPU/CUDA frames and `cudaconvert` handles format conversion on
CUDA. The same configured high-level encoder passed alternating CPU/CUDA
RGB24 and NV12 frames on RTX 4060, including decoded pixel-content checks.
Native sample caps carry memory features without a separate MPDS memory-mode
setting. Jetson NVMM, multi-GPU memory ownership, and
wrapping external CUDA tensors (including stream synchronization) remain
unverified. WebCodecs currently exposes RGB24/GRAY8 and materializes their
tensor from its native RGBA buffer.

A Dataset is an **MPDS dataset backed by MP4**. Generic MP4 inspection belongs
to MP4Container. Dataset::open parses the persisted V2 DatasetSpec directly
and rejects files without that schema or with the removed V1 format. There is
no Metadata / FeatureInfo model, V1 fallback, or automatic migration.

`MP4Container` synchronizes operations on its own GPAC handle, mutable I/O
cursor and lazily built indexes, so multiple readers may share one instance
without races (sample I/O on that handle is serialized). `fork_reader()`
remains available for parallel sample I/O through independent handles and
shared immutable indexes. `read()` is stateless: a decoder configuration is
returned when requested or when the underlying `stsd` entry changes.

`TrackInfo` contains only `title`, `kind` and `timescale`. A track's MP4 media
handler is fixed at creation (`Video` or `Data`); its sample descriptions may
change midstream. `MP4Container::write(track, EncodedSample)` is the only
sample-description and payload write path. The codec emits
`CodecConfig` (possibly without a packet) whenever initialization changes;
the container creates or reuses the corresponding `stsd` entry and associates
subsequent packets with it. GPAC's 1-based `stsd`/`stsc` indices remain
internal, not exposed through `Packet` or `TrackInfo`. Video configurations
carry their RFC 6381 identity and initialization bytes (`avcC`, `hvcC`,
`av1C`). Data configurations carry `codec_uri` and optional binary
`codec_privdata`, persisted in `urim` / optional `uriI` boxes. JSON uses
`urn:ietf:rfc:8259`. The container contains no JSON-specific dispatch.
Arbitrary `mett`, `metx` and opaque sample-entry remuxing is deliberately out
of scope. Unrecognized media tracks can be enumerated as `TrackKind::Other`,
but cannot be authored or decoded through the codec-facing interface.

`MP4TrackDecoder` takes the actual `TrackKind` from `MP4Container` as its
source of truth and validates the decoder factory against that kind at
construction. Video tracks use a bounded pool of up to four independent decoder
contexts; each owns seek progression, reorder cache and pending flush. Data
tracks retain one `DataDecoder`; independent sample reads reset and use it under
a per-track lock rather than constructing a decoder for every read.
`MP4TrackEncoder` owns one typed video or data encoder per track. Concurrent
configuration/write submissions are protected by its lock, ordered by the
Dataset write gate, and checked against strictly increasing timestamps. Flush
and close drain previously accepted operations. Both track components are
thread-safe; individual codec instances remain serialized.

Dataset admits overlapping reads and write submissions. Video reads acquire
independent contexts from each track's bounded decoder pool; data reads are
serialized through their retained per-track decoder. Cancelling a video read
returns its context; every read releases the Dataset operation lease. Writes
are linearized by a FIFO row gate, preserving strict per-track timestamp order
while MP4Container synchronizes
mutations to its GPAC handle. Close rejects new operations, drains accepted
work, then flushes/finalizes and closes the tracks. Concurrent close callers
share completion. Dataset has no executor or worker thread: state coordination
uses locks and inline event notification after unlocking. A cancelled close
leader releases ownership so another caller can take over. GStreamer's native
bounded encoder queue supplies parallel streaming execution across tracks.

Use native MP4 `trak/udta/name` as the column identity.
`MP4Container::find_track_by_title()` resolves names and rejects ambiguity;
physical indexes and track IDs are not schema identities. Dataset creates
tracks eagerly, using the per-column timescale override or the container's
1,000,000-tick default; it does not infer track clocks from the first write.
JSON Object columns are implemented; additional scalar and array/tensor
encodings remain open work. Persistence semantics for zero-sample datasets and
zero-sample tracks have not yet been decided.

## Codec and Dataset API

`include/mpds/codecs/common.hpp` declares the generic VideoEncoder, VideoDecoder,
DataEncoder and DataDecoder interfaces, frame/configuration types, typed sample
aliases, and codec state. Backend-specific options and factories live in
`include/mpds/codecs/av_gstreamer.hpp` and
`include/mpds/codecs/av_webcodecs.hpp`; concrete JSON codecs are declared in
`include/mpds/codecs/data_json.hpp`. Those are the only four public codec
headers. Internal backend implementation remains under `src/codecs/`.
Encoded packets and sample envelopes belong to
`container/common.hpp`, not the codec layer. Generic codec contracts contain no mixed raw/encoded buffer,
polling session, backend configuration, raw-input descriptor or capability
query. Packet uses Key/Delta and exact Fraction timestamps; optional
`decode_timestamp` is an explicit native/container extension because WebCodecs
does not expose DTS. JPEG-in-MP4 uses GPAC's codec string `mp4v.6C`; H.264/HEVC/AV1
use their RFC 6381 codec strings.

All video and data codec interfaces and internal factories live in `mpds::codecs`.
MP4 container and track interfaces live in `mpds::container`. There is no
`mpds::av` namespace or compatibility alias. Shared packet value types remain
in `mpds`, declared by `container/common.hpp`.

Configure before decode/encode. Calls on an individual codec instance are
serialized; independent decoder/encoder instances may progress concurrently.
Video outputs and errors are delivered through backend-owned deferred dispatch
(GStreamer's task pool or the browser event loop). Backend factories also
allow an explicit scheduler for callers and tests; their default dispatch
remains backend-owned. Dataset never supplies or owns a scheduler.
The JSON data codec produces output synchronously. Video flush queues immediately
and resolves after prior inputs and their output callbacks, retaining configuration.
A decoder requires
a key chunk after configure/flush. reset aborts queued work/flushes and returns
to Unconfigured; close is final and idempotent. Backend errors close the codec.
Queued callbacks from an old configuration are suppressed. Callback code may
close or destroy its codec. The dispatcher must outlive the codec and pending
operations. Calls on a codec must be serialized.

GStreamer EOS is terminal, so reusable flush currently recreates its private
pipeline before resolving. The shared implementation also recreates browser
transports at that boundary. This cost has not been benchmarked. Reusable native flush and key requests have direct typed API coverage.
Hardware resource/state transitions still require fresh validation.

GStreamer CUDA context handles/options and typed factories are declared in
`include/mpds/codecs/av_gstreamer.hpp`; browser factories are declared in
`include/mpds/codecs/av_webcodecs.hpp`.
Pipeline caps/elements remain private in `src/codecs/av_gstreamer/`.
The shared `Device { DeviceType, index }` type lives in `mpds/device.hpp`,
not in datatypes. GStreamer encoder/decoder options take an optional explicit
`Device`: CPU selects software, CUDA selects NVIDIA hardware on the required
index, and unsupported combinations fail. Omitted device preserves the
backend's default. Per-GPU nvcodec factories select CUDA indices other than
zero; the encoder's read-only `cuda-device-id` property is never written.
Device selection is independent of the device holding incoming frame storage;
there is no frame-driven GPU selection. Browser WebCodecs does not expose a
specific device identity; its options omit `Device` rather than treating
`hardwareAcceleration` preferences as enforceable selection.
GStreamer generic bitrate is mapped only for known encoder property conventions;
other plugins reject it rather than guess units. Use explicitly typed backend
properties for advanced control. Browser encoding currently
supports H.264, configured bitrate and floating-point framerate; other encoder
families remain unsupported. MP4 persists native encoded access units without
packet conversion. Decoder configuration supplies avcC/hvcC/av1C; native
backends must accept that packet format or reject it at configuration time.

Dataset::create(path/FileIO, CreateOptions) and
Dataset::open(path/FileIO, OpenOptions) return
`Task<std::unique_ptr<Dataset>>`. The caller awaits them; no user-supplied
codec factories or separate synchronous Dataset construction path remain.
Dataset selects codecs with `make_encoder(ColumnCreateOptions, Schedule)` and
`make_decoder(ColumnOpenOptions, Schedule)` local to `dataset.cpp`. Dataset
resolves empty user selectors from the schema *before* calling either factory.
The supported selector forms are `json`, `gstreamer:<plugin>`, and
`webcodecs:<codec>`; an empty backend suffix selects that backend's default.
The factories do not accept `DType`. Per-column encoder/decoder options are
string maps, and device selection is explicit through `Device`. Dataset maps
GStreamer options to plugin properties and WebCodecs options to its recognized
configuration keys; each backend validates its own options. Backend
implementations own codec configuration and negotiation; the selected encoder
determines the container track kind.
`CreateOptions` holds `DatasetSpec`, per-column encoder selectors,
backend-specific options, timescales and a `Schedule`.
`OpenOptions` holds per-column decoder choices and a `Schedule`. Both remain
aggregates supporting designated field initialization. Concrete stream
configuration uses a single `VideoConfig` for encoder requests and decoder
initialization. Encoder requests specify raw input dimensions and pixel format;
the negotiated encoder output fills `codec_id`, dimensions, and the
`codec_privdata` bytes (avcC/hvcC/av1C) persisted in MP4 `stsd` entries.
`DataConfig` similarly carries `codec_uri` and `codec_privdata` on the data
read/write path. The WebCodecs JavaScript API's `description` property
remains unchanged. Video `Row` values carry `Image`; JSON columns carry `Object`.
Other scalar and array codecs remain unimplemented; no legacy V1 path is retained.
`read_range` yields individual stored samples, not synchronized rows or a
resampled time grid. Runtime backend choices do not enter persisted metadata.
Encoder output metadata supplies the decoder description; missing initial
metadata fails closed. MP4 persists changes by selecting or adding sample
descriptions. Dataset's single-encoder-per-column policy is unchanged; codec
backends still determine which reconfiguration transitions they can decode.

Dataset constructs its container internally. Neither native nor WASM Dataset
callers supply an executor. Dataset coroutines begin on the calling thread and
resume on whichever thread/context completes their awaited operation; there is
no promised caller-thread affinity. GPAC/FileIO operations remain synchronous:
an awaitable Dataset operation is not guaranteed nonblocking. Synchronous
`.get()` belongs at external non-event-loop boundaries; in browsers, use
asynchronous completion instead of blocking the event loop.

Each column has its own exact Fraction clock. Construction only stores the
components; numeric use validates, and component access reduces without mutable
caches. Parsing validates external clocks immediately. Whole-row keys/types and
clock representability are checked before submission; downstream failures after
side effects make a writer unusable. Dimension/layout checks remain codec-owned.
Dataset supports overlapping reads and ordered writes through the M4
concurrency model. No generic data-codec registry is needed: Dataset selects
its concrete typed video/data codecs through the per-column selector.

**3 November 2026 — source-breaking changes:** The combined `VideoCodecOptions`
and the generic factory signature mixing selector, stream configuration and
integer-only properties were removed. Dataset creation now accepts one
`CreateOptions` holding `spec` and `executor`; opening accepts one `OpenOptions`
holding `executor`. GCC 12's invalid free with an aggregate `OpenOptions`
containing `std::unordered_map` was reproduced under ASAN independently of
MPDS `Task`, using an ordinary C++20 coroutine. Using `std::map` for the
small per-column configuration maps preserves designated initialization and
passes the same test. No special public constructor is needed, and the
former `open_impl()`/shared-options-copy workaround has been removed.

## Correctness gates for API changes

- Preserve useful Python-facing Dataset semantics while migrating its
  schema/storage implementation to V2 DatasetSpec. Do not add V1 metadata
  compatibility or mechanically port PyAV stream hooks.
- JSON Object columns are implemented. For additional data codecs, validate
  NPY and ArrayCodec against independent fixtures; reject pickled/object NPY
  arrays by default. Dataset currently rejects scalar and array/tensor columns.
- Preflight a whole row's keys, values and timestamp representability
  before submitting to codecs; fail closed after partial side effects.
- Make sparse/multitrack seeking correct with independent keyframe
  boundaries, B-frames, exact timestamps and delayed output.
- Keep ownership valid beyond parser, codec, Dataset and device
  lifetimes. Use real native/browser/hardware implementations for
  codec validation; no fake WebCodecs backend.

See [Development Plan R3](dev-plan-r3.md) for priorities and active work.
