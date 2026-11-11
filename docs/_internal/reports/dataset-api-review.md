# Dataset API review

## Read surface

The Dataset read API has three distinct operations:

- `read(timestamp, columns, mode)` retrieves a sparse `Row` at one requested
  timestamp.
- `read_batch(timestamps, columns, mode)` performs the same lookup for an
  explicit list of timestamps.
- `read_range(begin, end, columns)` traverses actual stored samples and
  returns one `DatasetSample` at a time: `{timestamp, column, value}`.

`read_range` does not generate a time grid, accept a step, apply `ReadMode`,
or group samples into rows. It returns each selected column's stored samples
in the half-open interval `[begin, end)`, preserving their timestamps. When
columns have different timelines, samples remain independent. Samples at
the same timestamp are separate results, ordered by the requested column
selection (schema order when all columns are selected).

The iterator lazily merges per-track presentation-order cursors. It does not
allocate and sort a second full copy of all timestamps. MP4Container exposes
`presentation_time_at` for this purpose; this is distinct from
`presentation_time`, whose index is in decode/sample order. This distinction
matters for B-frame streams whose PTS order differs from decode order. The
adversarial Dataset test covers out-of-order PTS and verifies the flat sample
sequence.

There is no separate `iterate` alias or regular-grid `read_range` mode.
Resampling and row grouping belong above the Dataset API.

## Column selection

`read`, `read_batch` and `read_range` use an optional span:

- `nullopt` means all columns;
- an explicitly empty span means no columns;
- a nonempty span selects those columns.

Selected names are copied when an operation/iterator is created, so the
caller's span need not outlive asynchronous execution.

## ReadMode

`ReadMode` applies to point and batch lookup only:

- `Exact` returns a column value only at an exact sample timestamp.
- `Previous` returns that column's latest sample at or before the requested
  timestamp.

Each column has an independent clock, so a row at a requested coordinate can
be sparse under `Exact` and filled independently per column under `Previous`.
The latter is an as-of/zero-order-hold lookup. It is not used by `read_range`,
which only returns stored samples.

## Dataset ownership

The earlier Pimpl proposal was not retained. Dataset owns its schema,
operation/lifecycle coordination and per-column track readers/writers
directly; MP4Container and track types remain private implementation details
behind forward declarations. This avoids an extra allocation and indirection
without exposing GPAC or GStreamer types in the Dataset header. Seek/reorder
state belongs to MP4VideoTrackReader, encoder/timestamp state belongs to
MP4VideoTrackWriter, and MP4 persistence/indexing belongs to MP4Container.

## Construction and runtime codec configuration

`Dataset::create(path/FileIO, CreateOptions)` and
`Dataset::open(path/FileIO, OpenOptions)` return
`Task<std::unique_ptr<Dataset>>`. Await them within coroutines; use `.get()`
only at an external synchronous boundary, never on the serial executor
needed to complete the Task. The factories schedule container work and
metadata initialization, return only after success, and propagate errors.
The same single-thread executor can safely run the calling coroutine and
Dataset operations. GPAC/FileIO operations are still synchronous once
scheduled; genuinely nonblocking storage is not implied.

The previous `VideoCodecOptions` and user codec factory overloads are removed.
`make_video_encoder`/`make_video_decoder` select a backend and return
`std::unique_ptr<VideoEncoder>`/`std::unique_ptr<VideoDecoder>` directly,
without façade instances or a resolver registry. The empty selector selects
the platform default and `gstreamer:<plugin>` explicitly selects a native
plugin. Unqualified codec-family selectors (`h264`, `hevc`, `h265`, `av1`,
`jpeg`) are removed; this is an intentional source-breaking change. Per-column
encoder and decoder options are `std::map<std::string, std::string>` values;
device selection remains an explicit `Device`. Dataset passes backend options
to the selected backend, which validates and interprets them. The backend alone
chooses codec defaults and negotiates output. The encoder is configured
*after construction* using `VideoEncoderConfig`; actual encoded stream metadata
is returned in `VideoSample::config` and persisted by MP4. Codec preferences,
per-column timescales and bitrate/framerate remain runtime-only, not schema.
The create options aggregate contains the `DatasetSpec` and executor schedule;
the open options aggregate contains its executor schedule. Both retain
designated initialization, including `.columns = {...}`. Per-column options
maps now use `std::map`; this also avoids the reproduced GCC 12 invalid-free
with a temporary aggregate containing `std::unordered_map` in a coroutine.
`Dataset::open(FileIO, OpenOptions)` is the direct coroutine implementation:
the previous `open_impl()` and `shared_ptr<OpenOptions>` indirection were
removed. Its per-column settings move directly into Dataset state.

### GCC 12 aggregate coroutine-lifetime regression

The invalid-free was independently reproduced under GCC 12 and AddressSanitizer
with a standard C++20 coroutine, an aggregate containing an empty
`std::unordered_map<std::string, std::string>`, and an awaited expression
passing a temporary of that aggregate by const reference. No MPDS includes,
`Task`, executor, GPAC or codec code were required. This isolates the failure
from MPDS-specific lifetime ownership, though a specific upstream GCC bug ID
has not been established.

| Awaited options expression | `unordered_map` | `map` |
| --- | --- | --- |
| Inline temporary aggregate | ASAN invalid free | Passed |
| Named local aggregate | Passed | Passed |

The configuration maps are tiny, non-hot-path inputs. `std::map` keeps
designated initialization and avoids a public constructor or per-call-site
workaround. This is a compiler portability containment, not a fix to GCC.
Keep the native async factory/cancellation ASAN regression as a gate.

## Validation (3 November 2026)

- Full native CMake build, examples, and CTest: 19/19 passed.
- Native coroutine cancellation, same-executor create/open and failure
  propagation: passed; address-sanitized async, Fraction and adversarial tests passed.
- Browser WASM tests not rerun for this change (Emscripten unavailable here).
- Dataset benchmark smoke passed; an independent MP4 test fixture is 96×64,
  rather than the generated benchmark's 64×64, so its validation uses the
  source track's actual dimensions.
- Real NVIDIA/Jetson hardware validation was not run in this change.
  Native codec/device choice on other GPUs remains unverified.
