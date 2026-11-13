# Python Dataset first-read latency (4 November 2026)

The `workspaces/python_dataset.ipynb` timing repeatedly opens an MP4 containing
two short video columns (`front` RGB24 and `rear` GRAY8, both 96x64), then
decodes timestamp zero. The notebook's `11.7 ms` measures **cold read of both
columns**, not steady-state decoding or MP4 open alone. It does not explicitly
close the reader in the timed cell, so destruction timing may also be affected
by Python lifetime/GC behavior.

Measured on the local x86 host against `build/pixi/mpds_core` with 35 trials,
using the former `benchmarks/python_dataset_latency.py` (removed with the in-tree
nanobind bindings) and the same `cameras.mp4` fixture:

| Operation | Median |
| --- | ---: |
| Open file and install column readers | 0.413 ms |
| First exact read at `0` (both columns) | 10.179 ms |
| Read next frame at `1/25` (same readers) | 0.041 ms |
| Read the same `1/25` frame again | 0.081 ms |
| Close readers | 1.032 ms |

An independent single-column RGB24 fixture with the same size and eight frames
measured approximately 4.9 ms cold first read, 0.03 ms warm next read, and
0.10 ms open (medians over 25 trials). Timing varies with test order and cache
state; treat numbers as an order-of-magnitude diagnosis, not stable cross-build
performance results. The two-column cost scales approximately with the number
of cold decoders. `Dataset::read_impl` initializes and configures the decoder
on the first submitted sample and then retains it for subsequent reads.

**Decision:** Keep lazy initialization and decoder reuse for now. Moving work
into `Dataset.open` only relocates the expense; eager parallel setup or a cache
of codec pipelines would add significant complexity without evidence of a
net workload benefit. For M2, profile first-frame decoder construction,
GStreamer state transitions, and actual decode as separate stages in a
**Release** build. Benchmark matched PyAV and TorchCodec workloads, including
sequential, random and batched access, before changing thread or buffering
policies. The historical random-seek over-decoding findings remain unverified
on the current implementation.

The existing `mpds_dataset_bench --smoke` completes and produces latency
metrics, but its current build is `Debug`; those results are not suitable for
cross-library performance parity claims. M1 adversarial Dataset, async
factory, Fraction, reserved-track, I/O and schema tests passed in this check.
Filesystem replacement/rollback and zero-frame persistence remain open
architecture decisions; neither was silently modified.

An independent **Release** Dataset benchmark was subsequently built in
`build/bench-release` (no source changes). For a matched comparison on 64x64
H.264, see [the current random-seek follow-up](video-random-seek-profile.md).
It found first-frame latency substantially above steady decoding even with
one decoder thread. The Python notebook and the Release benchmark use
different fixtures, so their absolute first-frame values are not comparable.


## Follow-up: Python first-read and decoder thread policy (5 November 2026)

Re-ran the notebook fixture with both the current Debug Python build
(`build/pixi`) and a separately configured Release Python build
(`build/python-release`). The file is `workspaces/cameras.mp4` (4,069
bytes): two H.264 tracks, each 96x64, eight frames at 25 fps, with B-frame
reordering.

| Operation | Debug build | Release build |
| --- | ---: | ---: |
| `Dataset.open()` | 0.389 ms | 0.259 ms |
| First exact read of both columns | 7.436 ms | 7.348 ms |
| Next frame, same readers | 0.040 ms | 0.016 ms |
| Repeated cached frame | 0.044 ms | 0.062 ms |
| Explicit close | 0.905 ms | 0.890 ms |

The earlier 10.179 ms first-read figure is not the current stable median.
A fresh-process Release run of the exact `open + read` timeit measured
12.026 ms/iteration for its first ten-iteration batch, then 7.847–8.175 ms
for subsequent batches (8.609 ms mean across all seven batches). A further
35-trial rerun with the isolated Orc-enabled GStreamer 1.28.8 runtime measured
`open()` at 0.372 ms and the first two-column read at 7.613 ms; the next-frame
and repeated-frame reads were 0.037 and 0.044 ms. Repeating the notebook's
open-plus-first-read loop ten times gave 38.621 ms for the first process-cold
iteration (plugin load), then 11.634, 10.414, 9.780 and 8.3–8.5 ms; median
8.454 ms. The reported 10.3 ms is therefore plausible for cold open plus
first read and destruction, but it is not a steady-read number.

`Dataset.open()` installs unconfigured decoder objects; it does not create
the GStreamer pipelines. The first submitted sample carries codec
configuration, which causes the decoder driver to construct the pipeline and
set it to PLAYING. `Dataset::read_impl` processes the columns in order, so
the two cold decoder paths are driven serially. Debug native C++ single-column
controls measured about 3.37 ms for the first `front` read and 3.15 ms for
`rear`; reading both was about 7.04 ms. This is why open itself is cheap while
the first row is not. The next-frame read is already about 16–40 us.

### Separate observation: decoder thread configuration on a tiny B-frame stream

This A/B is a separate decoder-configuration observation, not the requested
MPDS-versus-TorchCodec comparison and not an explanation of the remaining
first-read gap. The native cross-library comparison below fixes the FFmpeg
worker count to one on both sides.

`gst-inspect-1.0 avdec_h264` reports `max-threads=0` (automatic) and
`thread-type=auto` by default. At the time of this A/B measurement, the Python
`ColumnOpenOptions` binding exposed only decoder name and device, so the notebook
could not pass plugin properties. The binding now exposes `decoder_options` as
a string dictionary. In contrast,
`benchmarks/dataset_bench.cpp` explicitly sets `max-threads=1` by default
for its matched CPU benchmark. Thus the notebook's default path and the
one-worker benchmark were not using the same decoder configuration.

A Release C++ A/B test on the exact two-track file, 15 repeated trials with
round-robin configuration order, measured:

| Decoder configuration | First read of both tracks |
| --- | ---: |
| Default: max-threads auto, thread-type auto | 7.236 ms |
| max-threads=1 | 5.062 ms |
| thread-type=slice, max-threads auto | 5.829 ms |

FFmpeg/GStreamer call interception explains the difference. Across both
tracks, the default path submitted 18 packets, received 16 decoded frames,
called `avcodec_flush_buffers` six times, and converted 16 output frames
before returning the requested first row. With `max-threads=1`, it submitted
six packets (three per track, including the B-frame reorder lead-in), returned
one frame per track, and required no decoder flush. Slice-only threading also
returned one frame per track without draining the entire eight-frame file,
but remained slower than the one-thread setting. The default frame-threaded
decoder is buffering output long enough that this short file is effectively
decoded to completion before frame zero is delivered; the associated extra
packet submissions and flush/event processing cost about 2.2 ms in this
controlled comparison. Interposed function times overlap and must not be
summed as independent stages.

The synchronous Python `.get()` boundary is not the multi-millisecond cause:
the earlier matched native C++ study attributed about 24 us/read to repeated
blocking versus coroutine consumption.

### Decision and remaining work

- Keep decoder and pipeline initialization lazy. Moving construction into
  `Dataset.open()` would relocate, not remove, the cost.
- Do not add prewarming, a pipeline cache, a second decoder path, or a
  per-packet scheduling workaround.
- Do not globally force one decoder thread based only on this tiny fixture.
  Earlier HD measurements show that more workers can materially improve
  throughput; the correct setting depends on resolution and workload.
- The Python binding currently cannot select the same explicit decoder
  threading policy as the C++ benchmark. The remaining decision is whether
  to expose a small typed CPU decoder-thread option in Python or to define a
  consistent default policy across bindings. Make that decision only after
  matched small- and HD-CPU measurements.

No production source or API changes were made for this investigation.


## Native C++ comparison with TorchCodec (5 November 2026)

This is the direct cross-library check on `workspaces/cameras.mp4`. The MPDS
side is a Release C++ executable using `co_await Dataset::open()`,
`co_await Dataset::read()`, and `co_await Dataset::close()` throughout; there
are no blocking `.get()` calls in the measured Dataset path. It uses the
required single-thread serial Dataset executor. The TorchCodec side calls
TorchCodec 0.9.0's C++ `SingleStreamDecoder` core directly, avoiding Python
wrapper overhead; this is an internal benchmark API, not a public C++ API.

Both sides use the same MP4 file, CPU decoding, exact frame access, and one
FFmpeg decoder worker (`max-threads=1` for GStreamer and
`ffmpegThreadCount=1` for TorchCodec). The file contains two 96x64 H.264
streams, eight frames at 25 fps, with B-frame reordering. One warm-up trial is
discarded; the following 35 trials are summarized by their median.

The stream mapping was checked against `MP4Container::tracks()`: physical
track 0 / MP4 track ID 1 is `rear` and maps to FFmpeg stream 0; physical track
1 / MP4 track ID 2 is `front` and maps to FFmpeg stream 1. This is important:
the physical track order is the reverse of the Dataset column declaration
order. TorchCodec decoders are created and read in Dataset column order
(`front`, then `rear`).

For the closest output match, compare the `front` column: MPDS returns RGB24
and TorchCodec returns NHWC RGB24. The rear column is GRAY8 in MPDS, whereas
TorchCodec returns RGB24; it is therefore shown separately as a two-track
end-to-end measurement, not as an exact output-format match.

### FFmpeg 5-matched comparison

TorchCodec's installed C++ core uses libavcodec 59 (FFmpeg 5.1). To cross-check
the codec-version difference, MPDS was also run with the system GStreamer
libav plugin using the same libavcodec 59. That plugin is GStreamer 1.22.0
loaded against the GStreamer 1.28.8 runtime, so this is a codec-version-matched
cross-check rather than the default GStreamer plugin build.

| Workload / metric | MPDS C++ | TorchCodec C++ |
| --- | ---: | ---: |
| **Front only — open / decoder setup** | 0.113 ms | 1.287 ms |
| **Front only — first frame** | 2.547 ms | 0.231 ms |
| **Front only — setup + first frame** | **2.655 ms** | **1.519 ms** |
| Front only — next frame | 0.065 ms | 0.019 ms |
| Front only — repeated same frame | 0.0015 ms (cached) | 0.119 ms (new exact request) |
| **Both tracks — open / decoder setup** | 0.111 ms | 1.124 ms |
| **Both tracks — first row** | 4.736 ms | 0.338 ms |
| **Both tracks — setup + first row** | **4.849 ms** | **1.457 ms** |
| Both tracks — next frame | 0.085 ms | 0.036 ms |
| Both tracks — repeated same frame | 0.0017 ms (cached) | 0.203 ms (new exact request) |

For the strictly matched front/RGB24 path, MPDS takes about **1.75x** as long
for open plus first frame, and about **3.5x** as long for the next frame. The
TorchCodec setup number includes its exact-mode file scan and decoder setup;
MPDS opens the MP4 index quickly and defers GStreamer pipeline construction
until the first read. The combined setup-plus-first-frame measurement is the
appropriate end-to-end comparison.

The both-track result is indicative but not a strict pixel-format match. A
pixel check confirmed the stream mapping: front RGB24 differs by at most 2
levels per channel between the two decoders; TorchCodec's rear RGB channels
are equal, but its derived grayscale channel differs from MPDS GRAY8 by up to
15 levels. The two-track timing therefore includes different rear output
conversion work.

The repeated-frame numbers are also intentionally not presented as an equal
operation: MPDS returns its cached last image, while TorchCodec performs a
new exact frame request. This demonstrates Dataset's cache behavior, not a
decoder-throughput comparison.

### Current default GStreamer plugin cross-check

The normal GStreamer 1.28.8 libav plugin uses libavcodec 63 (FFmpeg 9). With
the same fixed one-worker setting, its MPDS medians were 2.444 ms for
front-only open plus first frame and 4.670 ms for both tracks. These are close
to the FFmpeg 5-matched MPDS results above (2.655 ms and 4.849 ms), so the
remaining gap is not explained by the FFmpeg major-version difference.

**Conclusion:** the thread-count A/B is not the answer to the cold-read gap.
With worker count fixed equally, the matched front/RGB24 C++ comparison still
shows a measurable first-read and sequential-read gap against TorchCodec.
The next useful investigation is the MPDS first-read path itself—GStreamer
pipeline construction/negotiation and its coroutine handoff—not another
thread-policy experiment. No production source or API changes were made.
