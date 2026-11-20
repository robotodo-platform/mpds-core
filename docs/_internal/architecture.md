# Architecture and API boundaries

**Status — 17 November 2026:** Core owns native Dataset, storage, schema,
logical Value casting and codec lifecycle. V2 is the creation format; V1 has
explicit read-only import. JSON and ArrayCodec are native data codecs. Python
is a thin binding for native values/options/operations plus separately owned
Python codec plugins. Plugin-selected serializers/defaults are intentional.
Detailed cross-repository working notes are maintained outside this repository
in the shared workspace devdocs. Historical reports record their original
configurations, not current API definitions.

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

`DatasetCodecRegistry` resolves runtime selectors and compatible formats.
Each codec module owns its encoder/decoder registration, factory adaptation,
supported identifiers and default policy. The registry contains no backend
option translation. An empty registry can be populated explicitly; the default
constructor composes built-in module registrations.

GStreamer owns its graph and async lifecycle; WebCodecs owns browser execution.
Neither backend's private types are installed. Packet representation conversions
belong to the container. `cast_value()` in `datatypes/value.hpp` owns logical
Image/Tensor conversion; Dataset applies it before schema validation and any
codec/storage side effects.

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
| `DatasetSpec` / `DataSpec` | Named-column schema map, scalar/image/tensor type descriptions and V2 JSON serialization | Runtime buffers, MP4 track IDs, codec choice |
| `Dataset` | Versioned schema-driven column resolution, asynchronous reads/writes, sparse coordinates, independent seeks, lifetime and errors | GStreamer, GPAC and codec-specific internals |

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
in `datatypes/tensor.hpp`, and `DatasetSpec` / `DataSpec` in `dataset/spec.hpp`.
The V2 tensor wire type is `"tensor"`.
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
to MP4Container. Dataset::open parses versioned DatasetSpec metadata in core;
V1 import is read-only and V2 is the creation format. Files without MPDS metadata
are rejected. There is no Python parser or automatic storage migration.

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
JSON Object and ArrayCodec tensor columns are implemented; additional
scalar formats remain separate codec work. Persistence semantics for zero-sample datasets and
zero-sample tracks have not yet been decided.

## Codec and Dataset API

`codecs/common.hpp` declares typed VideoEncoder/VideoDecoder and
DataEncoder/DataDecoder contracts and shared sample types. Video codecs expose
their lifecycle state; data codecs have no shared state or configure step, with
optional encoder flush and decoder reset hooks.
GStreamer, WebCodecs, JSON and ArrayCodec each own their named public header,
implementation, factories and registration function. Backend internals remain
under `src/codecs`. Packet/sample envelopes belong to `container/common.hpp`.

CreateOptions/OpenOptions hold native runtime options, a dataset-wide default
codec execution device and an optional shared codec registry. Per-column
options contain selectors, codec properties, device overrides and (for creation)
time bases. The internal AV facade registers format selectors (h264, h265/hevc,
av1) once and delegates construction to the selected backend, which interprets
its own options. Schema describes logical data, not runtime codec/provider policy.
An empty registry may be populated by chosen modules; default construction
composes built-ins. Python plugin policy can choose different serializers and
defaults without duplicating native Dataset or storage behavior.

Python mirrors these option types and forwards read, batch and range operations.
Its general interop owns language representations/references; data_python owns
only codec adaptation. The C++ API has no executor requirement, language runtime
dependency, public container constructor or test-access hooks.

## Correctness gates for API changes

- Keep logical Image/Tensor conversion and schema validation in core. Bindings
  adapt language representations and lifetimes, not storage algorithms.
- Keep runtime options separate from persisted schema. Python mirrors native
  CreateOptions/OpenOptions and column options; codec defaults are plugin policy.
- Test native behavior in core and language conversion/lifetime behavior in its
  binding repository. Keep one authoritative golden-fixture set in core.
- Preflight rows before codec/storage effects. File creation atomicity and
  failure persistence still require an explicit I/O policy.
- Verify actual native/browser/hardware implementations separately; passing
  local Linux tests does not establish browser, CUDA or Jetson support.

See [R3](dev-plan-r3.md) for active work.
