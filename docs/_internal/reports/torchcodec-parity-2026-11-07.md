# MPDS vs TorchCodec: 720p H.264 decoding, 7 November 2026

## Controlled setup

- Hardware: x86-64, NVIDIA RTX 4060, driver 610.57.04, CPU affinity 0–7.
- MPDS: current M0.5 CUDA-stream worktree, Release C++20 coroutine API
  (`co_await Dataset::open/read/close`), GStreamer 1.28 and NVDEC.
- TorchCodec baseline: CPU Torch 2.9.1/TorchCodec 0.9.0 and GPU
  Torch 2.10.0+cu128/TorchCodec 0.10.0+cu128.
- Exact same MPDS-created, disk-backed H.264 MP4 files: 1280×720,
  25 fps, 128 frames, GOP 16, B=0 or B=2; RGB24 NHWC output.
- Per decoder: first frame warmup, 127 timed steady sequential reads,
  64 deterministic non-monotonic random requests against a warmed decoder,
  then 32 timed fresh-open/one-random-read/close operations. Discard
  first fresh-open iteration. Four alternating serial process runs;
  medians of the per-run measurements.
- CPU decode: requested FFmpeg worker count 1. CUDA: no CPU fallback.
  MPDS synchronizes each returned CUDA frame's stream; TorchCodec calls
  `torch.cuda.synchronize()` to ensure output readiness before stop time.
  These differ in synchronization scope; results are not a pure decoder
  microkernel comparison.
- TorchCodec native CUDA beta backend fails non-monotonic warmed random
  access from frame 0 to frame 72 with \"no more frames left to decode\" in
  0.10.0. Consequently warmed random uses its working FFmpeg CUDA
  backend, while sequential/fresh measures include native beta separately.

## Initial results: median milliseconds per operation

| Device/backend | B | Workload | MPDS | TorchCodec | MPDS/Torch |
| --- | --- | --- | ---: | ---: | ---: |
| CUDA native beta | 0 | Steady sequential | 0.525 | 0.674 | 0.78× |
| CUDA native beta | 2 | Steady sequential | 0.548 | 0.535 | 1.03× |
| CUDA FFmpeg | 0 | Warm random | 6.975 | 25.156 | 0.28× |
| CUDA FFmpeg | 2 | Warm random | 7.158 | 24.993 | 0.29× |
| CUDA native beta | 0 | Fresh open + read | 82.039 | 12.175 | **6.74×** |
| CUDA native beta | 2 | Fresh open + read | 82.198 | 11.525 | **7.13×** |
| CUDA FFmpeg | 0 | Fresh open + read | 82.039 | 23.215 | 3.53× |
| CUDA FFmpeg | 2 | Fresh open + read | 82.198 | 22.804 | 3.60× |
| CPU | 0 | Steady sequential | 5.233 | 1.453 | **3.60×** |
| CPU | 2 | Steady sequential | 5.937 | 2.202 | **2.70×** |
| CPU | 0 | Warm random | 18.618 | 8.452 | **2.20×** |
| CPU | 2 | Warm random | 27.855 | 18.862 | **1.48×** |
| CPU | 0 | Fresh open + read | 24.176 | 12.804 | **1.89×** |
| CPU | 2 | Fresh open + read | 33.593 | 24.003 | **1.40×** |

Before CUDA context reuse, the C++ `Dataset::open` segment took only
~0.11 ms. The expensive CUDA work was in the **first read (~82 ms)**
and **close (~54 ms)**.
TorchCodec CUDA native beta closes in ~0.06–0.07 ms, and its FFmpeg
CUDA backend in ~5.6–5.8 ms. This establishes the expensive boundary,
**not its internal cause**.

## Profiling and implementation checkpoint

**CUDA context lifetime.** Repeated `Dataset::open + co_await read +
close` previously created a new GStreamer CUDA context for each
decoder pipeline. Reusing the existing explicit shared-context option
reduced first read from ~85 ms to ~17.6 ms and close from ~56 ms to
~6.1 ms, with no warm-read regression. Production now caches a
default `GStreamerCudaContext` per selected CUDA device through
GStreamer's existing `GstContext` support. Explicit context selection
still works. Device/plugin validation precedes cache lookup.

**Remaining GPU lifecycle.** A GStreamer interposition trace shows that
`gst_element_set_state(..., NULL)` generally takes 0.1–0.2 ms;
approximately 5–6 ms remains in final decoder pipeline
`gst_object_unref` / GPU-resource cleanup. The first compressed
packet invokes H.264 parser/NVDEC initialization (roughly 10 ms).
Eliminating these costs by keeping full decoder pipelines alive
across Dataset lifetimes would require a separate ownership/pooling
decision. No such pool was introduced.

**CPU runtime.** Linux `perf` identified unaccelerated
`video_orc_convert_I420_ARGB` as the initial CPU conversion hotspot.
The conda-forge GStreamer 1.28 build used in the first comparison
has no ORC dependency. An ORC-enabled GStreamer 1.28.8 +
ORC 0.4.41 was built externally for verification. The benchmark's
old-style DT_RPATH required explicitly preloading the replacement
`libgstvideo`; `ldd` and `perf` verified the correct library was
loaded. The fallback's share fell from ~30% of sampled CPU cycles to
~1%. Standalone GStreamer RGB decoding takes ~2.38 ms/frame
including process startup; the optimized MPDS steady path is about
1.95–2.04 ms/frame. Remaining CPU cycles predominantly occur in
libavcodec.

### After the fixes: four-run medians (ms/operation)

| Device / TorchCodec backend | B | Workload | MPDS optimized | TorchCodec | MPDS/Torch |
| --- | ---: | --- | ---: | ---: | ---: |
| CUDA / native beta | 0 | Steady sequential | 0.523 | 0.662 | 0.79× |
| CUDA / native beta | 2 | Steady sequential | 0.547 | 0.534 | 1.02× |
| CUDA / FFmpeg | 0 | Warm random | 6.954 | 26.177 | 0.27× |
| CUDA / FFmpeg | 2 | Warm random | 7.147 | 25.840 | 0.28× |
| CUDA / native beta | 0 | Fresh open + read | 17.411 | 12.816 | **1.36×** |
| CUDA / native beta | 2 | Fresh open + read | 16.996 | 12.246 | **1.39×** |
| CPU / ORC-enabled GStreamer | 0 | Steady sequential | 2.042 | 1.514 | **1.35×** |
| CPU / ORC-enabled GStreamer | 2 | Steady sequential | 2.736 | 2.255 | **1.21×** |
| CPU / ORC-enabled GStreamer | 0 | Warm random | 16.146 | 8.796 | **1.84×** |
| CPU / ORC-enabled GStreamer | 2 | Warm random | 25.058 | 19.365 | **1.29×** |
| CPU / ORC-enabled GStreamer | 0 | Fresh open + read | 21.418 | 14.344 | **1.49×** |
| CPU / ORC-enabled GStreamer | 2 | Fresh open + read | 32.017 | 25.892 | **1.24×** |

The CPU TorchCodec baseline uses FFmpeg 5.1, while default
MPDS/GStreamer uses FFmpeg 9. This is not strict FFmpeg-version parity.
TorchCodec 0.10's native beta and FFmpeg CUDA decoders are separate
backends. CUDA close after the context fix remains ~6 ms.

Raw benchmark:
`/tmp/mpds-cuda-sdk/torchcodec-bench/optimized_comparison.json`.
Profiles:
`/tmp/mpds-cuda-sdk/perf/cpu-convert.data` and
`/tmp/mpds-cuda-sdk/perf/cpu-orc-loaded.data`.
The ORC-enabled runtime is test-only, not a new MPDS dependency.

### Sequential CPU gap: decoder/converter parallelism (follow-up)

Initialization and decoder teardown cannot account for the *steady*
sequential gap. With ORC loaded, a standalone GStreamer pipeline on
the **same MPDS MP4** closely reproduces MPDS's throughput even with
Dataset, GPAC and coroutine scheduling completely removed:

| 720p sequential RGB output | B=0 | B=2 |
| --- | ---: | ---: |
| Standalone GStreamer `avdec_h264 ! videoconvert` | ~1.92 ms | ~2.68 ms |
| MPDS CPU, same runtime | ~2.04 ms | ~2.74 ms |
| TorchCodec CPU | ~1.51 ms | ~2.26 ms |

GStreamer **serializes H.264 decode and RGB conversion** in this
single streaming chain. Two native controls isolate the tradeoff:

- Adding a GStreamer `queue` **between** the decoder and converter,
  bounded to **one buffer**, improves standalone throughput to
  ~1.23/1.92 ms (B=0/B=2). The same change in MPDS improves
  sequential reads to ~1.31/2.0 ms, but worsens warmed random
  reads from ~16.15 to ~17.9 ms (B=0) and ~25.06 to ~29.1 ms
  (B=2), with additional first-read/teardown overhead.
  **Reverted**; a separate queued execution path would violate
  the single-path/complexity protocol without justification.
- Changing the existing `videoconvert` element's native
  `n-threads` property from its default **1** to **4**
  improves MPDS steady reads to ~1.63/2.40 ms, near TorchCodec,
  while random reads remain around ~16/25.6 ms. But standalone
  GStreamer total process CPU time rises from **2.31 to 2.70
  ms/frame** (B=0) and **3.10 to 3.48 ms/frame** (B=2).
  **Reverted**; globally allocating four converter workers per
  stream would risk oversubscription for concurrent datasets
  and target devices with fewer cores.

These experiments explain the sequential throughput gap as a
**GStreamer streaming/conversion parallelism configuration issue**,
not an MPDS per-row coroutine cost or CUDA startup issue. A stronger
per-platform converter-thread policy might improve throughput, but
must be justified by representative random, sequential, CPU-budget
and concurrent-stream tests before changing the backend default.

One further control: CPU FFmpeg 9 CLI decode was consistently faster
than FFmpeg 5.1 CLI decode on the same files (one decode thread,
128 frames; B=0 RGB output ~182 vs 249 ms total, B=2 ~279 vs
354 ms total). The FFmpeg version difference is therefore not
an established explanation of MPDS's slower sequential reads.

### 8 November: function-level pipeline initialization

An interposer profiled the exact interval from `gst_pipeline_new()`
through `gst_element_set_state(PLAYING)` in the Release C++ coroutine
benchmark, using the same 1280×720 MPDS B=0 and B=2 files. The table
reports medians from 34 **warm** pipeline constructions per fixture,
excluding the first construction in each process.

| Measured operation | CPU H.264 (4 elements) | CUDA H.264 (6 elements) |
| --- | ---: | ---: |
| `gst_pipeline_new` | 19–21 µs | 16–17 µs |
| All element factory calls | 26–27 µs | ~38 µs |
| All bin insertions | 8–9 µs | ~12 µs |
| All element linking | 13–14 µs | 14–15 µs |
| `gst_element_set_state(PLAYING)` | 47–49 µs | 95–97 µs |
| Other setup and callbacks | ~27 µs | ~33 µs |
| **Total warm pipeline construction** | **144–149 µs** | **213–215 µs** |

The **first** graph in a fresh process took ~24.8–24.9 ms CPU and
~15.2–15.4 ms CUDA. The first `avdec_h264` factory call accounts for
~24 ms on CPU, and the first `nvh264dec` call for ~14 ms on CUDA:
these are one-time plugin-load costs. Separately, an independent
standalone GStreamer-only program measured `gst_init` at ~4.4 ms
and the same four-element graph at **45–47 µs** warm (35 repetitions
per process, three processes). This reproduces the first-use cost
without MPDS and confirms that GStreamer factory/link operations
are not multi-millisecond after plugin loading.

CPU `avcodec_open2` is not called during this graph-construction
interval: it occurs during the first CAPS event, before the first
compressed-packet push. An additional interposer observed ~169 µs
for the first invocation and typically **27–31 µs** on subsequent
sessions. The first packet and ensuing keyframe pre-roll decoding
take additional time; the graph-creation measurement does not
include those operations. The `PLAYING` call does not establish
that negotiated decoder output is already ready.

**Correction to historical attribution:** The older 29–30 October
report described ~2.7 ms as a subsequent-decoder graph-creation cost.
That figure **is not reproduced by the current Release function-level
profile**; the earlier timing boundary is not documented precisely
enough to identify why it differed. Do not assume either a specific
regression or improvement between revisions from the two numbers.
Neither persistent pipeline caching nor a separate construction path
is supported by the current warm setup cost.

The interposers and independent control were temporary files in
`/tmp/mpds-cuda-sdk/perf/`; no codec implementation changed for
this measurement.

### 8 November: why first CPU random reads submit extra packets

Profiled the first-read packet path with native GStreamer and FFmpeg
interposers, using the same 720p H.264 MP4s, **identical 32 random
target indices** and one FFmpeg worker in MPDS and TorchCodec.
Both benchmarks warm their process/decoder before these 32 fresh
read sessions. With the test-only ORC-enabled GStreamer runtime:

| Median operation | MPDS B=0 | TorchCodec B=0 | MPDS B=2 | TorchCodec B=2 |
| --- | ---: | ---: | ---: | ---: |
| FFmpeg input packets to satisfy first random read | **13.5** | 9.5 | **13.5** | 11.5 |
| Time in FFmpeg packet submissions | ~17.3 ms | ~10.0 ms | ~28.4 ms | ~22.6 ms |
| Warm decoder `avcodec_open2` | ~0.03 ms | Included in constructor | ~0.03 ms | Included in constructor |

For **30 of 32 exact target indices**, MPDS sends **four additional
packets** on B=0 and **two additional packets** on B=2. This is not
extra GOP traversal in MP4 or MPDS coroutines: the same compressed
MP4 frames enter FFmpeg, but the GStreamer-backed decoder holds back
the first output. Cumulative calls to the FFmpeg decoder account for
most CPU first-read wall time. MPDS's GStreamer graph creation costs
~0.15 ms warm, and FFmpeg decoder opening only ~0.03 ms warm.

An independently constructed native GStreamer pipeline
(`qtdemux ! h264parse ! avdec_h264 max-threads=1`) confirms
the initial latency: with default `thread-type=auto` and
`std-compliance=auto`, its first decoded frame appears only after
**six input packets**, for **both** B=0 and B=2. Direct FFmpeg 9
on B=0 decodes its first frame after one packet, using the
**same 31-byte codec extradata and compressed packet bytes**.

Native FFmpeg context inspection explains the discrepancy:

- **GStreamer non-live pipeline:** `std-compliance=auto` resolves
  to FFmpeg `strict_std_compliance=1`; after the first B=0
  compressed packet, `AVCodecContext.has_b_frames=5`, even though
  the stream is Constrained Baseline and `ffprobe` reports zero
  B-frames. `thread_count=1` and `active_thread_type=0`: this
  is **not** five FFmpeg worker threads.
- **Direct FFmpeg 9:** default compliance is `normal` (0).
  After the same B=0 packet, `has_b_frames=0` and output
  arrives immediately. Explicit `-strict strict` reproduces
  `has_b_frames=5` in direct FFmpeg 9.
- GStreamer forwards packets to libavcodec with unset AVPacket
  PTS/DTS/keyframe flags, unlike direct FFmpeg, but a controlled
  temporary interposer restoring synthetic B=0 PTS/DTS and key
  flags did **not** eliminate the delay. The **compliance mode**,
  not those missing fields alone, is the verified difference.

**Native setting A/B (test-only; not retained):**

| GStreamer setting | B=0 fresh read | B=0 warm random | B=2 correctness |
| --- | ---: | ---: | --- |
| Default `std-compliance=auto` | ~20–22 ms | ~15–17 ms | 128/128 decoded |
| `std-compliance=normal` | **~14–15 ms** | **~9–10 ms** | **FAILED** |
| `thread-type=slice` | **~14–15 ms** | **~9–10 ms** | **FAILED** |

Both native settings eliminate the conservative B=0 five-frame
delay and approach TorchCodec's fresh-access performance.
**However, they are not valid global defaults:** the B=2 fixture
consistently returns only **127/128** frames under either
`std-compliance=normal` or slice mode, omitting the output with
**GStreamer PTS 0.12 s**. In the standalone `qtdemux` pipeline, timestamps
for this fixture are shifted forward 0.08 s relative to FFmpeg's MP4
presentation timestamps; the omitted picture is the file's **PTS 0.04 s**
frame. MPDS then raises `decoder did not produce requested MPDS sample`.
This reproduces in a standalone GStreamer pipeline across
`max-threads=0,1,2,4,8` for slice mode. The native FFmpeg 9 CLI decodes all 128
frames in both threading modes; the correctness regression
is specific to the tested GStreamer/libav path.

#### 8 November follow-up: initial H.264 reorder depth causes the lost B-frame

An independent native C++ FFmpeg 9 control reproduced the failure without
MPDS or GStreamer. The same 128 compressed MP4 packets were decoded with
`avcodec_send_packet` / `avcodec_receive_frame`, one worker, and a flushed
decoder at end of stream. Explicitly clearing input AVPacket timestamps,
duration, and flags **did not** cause the frame loss. The decisive input
was the **initial `AVCodecContext.has_b_frames`**:

| B=2 decoder mode | Initial `has_b_frames` | First output after | Output |
| --- | ---: | ---: | ---: |
| GStreamer `std-compliance=strict` | 0, conservatively buffered | 6 packets | 128/128 |
| GStreamer `std-compliance=normal` | 0 | 1 packet | **127/128** |
| Direct FFmpeg 9 `normal` with MP4 stream parameters | 2 | 3 packets | 128/128 |
| Direct FFmpeg 9 `normal`, forcibly reset to zero | 0 | 1 packet | **127/128** |
| Direct FFmpeg 9 `strict`, forcibly reset to zero | 0 | 6 packets | 128/128 |

After `avformat_find_stream_info`, the MP4 stream advertises
`AVCodecParameters.video_delay=2`, and `avcodec_parameters_to_context`
initializes `has_b_frames=2` before decoding. GStreamer's libav element
does not start with the corresponding reorder depth. With `normal`
compliance, FFmpeg emits the first picture before it has inferred the
stream's reorder depth; when it discovers two reordered B-frames, the first
B-picture has already been lost. Comparing the first outputs and synthetic
picture pixel values confirms the same loss in direct FFmpeg with an
initial reorder depth of zero. With `strict` compliance, the conservative
initial delay prevents it.

The `h264parse` element is **not** responsible: replacing it with an
`identity` between `qtdemux` and `avdec_h264` preserves the exact loss.
The two MP4 fixtures and all 128 inputs pass through to the decoder. Testing
`std-compliance=normal` with `thread-type=auto`, `frame`, and `slice`
at `max-threads=0,1,2,3,4,8` did **not** fix B=2 (127/128 in all 18
combinations). The B=0 fixture yielded 128/128 under those combinations.
This is not a thread-count issue.

**Implementation boundary:** The production decoder stays unchanged.
No GStreamer `avdec_h264` property exposes a stream-accurate initial
reorder depth; selecting `normal` only after inspecting an SPS/profile,
setting private FFmpeg context fields, or adding a separate preroll path
would violate the agreed single-path/complexity protocol. The appropriate
follow-up is a GStreamer/libav upstream correction to establish the
stream's reorder information before the first output, with regression
tests for B=0/B=2, variable GOPs, and seeks. An upstream fix must be
verified in MPDS before changing defaults.

Reproducer sources are ignored, test-only files
`build/perf-local/b2_output_trace.cpp` and
`build/perf-local/b2_libav_control.cpp`; no production decoder or
benchmark behavior was modified in this follow-up.

**Decision:** Stop at the correctness gate. Neither native setting
was retained, and no SPS/profile sniffing, special-case decoder
selection, private libav manipulation, duplicate input path, or
pipeline pooling was introduced. Any production optimization
must first demonstrate exact B-frame correctness across GOP,
timestamp, format and hardware cases, without introducing
complexity merely to select one mode for B=0 streams.

**CUDA first packet (separate diagnosis):** With the per-device
CUDA context reused, warm CUDA graph construction is ~0.21 ms.
Fresh reads submit a median ~15–16 H.264 access units, with
~14 ms measured inside `h264parse`'s downstream-inclusive
pad pushes. First output appears ~11.5–11.7 ms after graph
construction. A test-only probe before `cudaconvert` reduced
appsink outputs from ~8–9 pre-roll frames to one, but worsened
fresh and random-read latency; it was **reverted**. The CUDA
trace still does not separately attribute the pad-push interval
to H.264 parsing, NVDEC initialization, or device allocation.

Temporary profilers and reproduced read/packet traces reside
under `/tmp/mpds-cuda-sdk/perf/`, including
`matched-{mpds,torch}-cpu-b{0,2}.trace` and
`packet-cuda-b{0,2}.trace`. No production codec changes were
retained.

## Caveats and follow-up

- The fixture consists of synthetic monochrome frames with changing
  per-frame luma, not representative camera content. MPDS C++ and
  TorchCodec Python API overhead differs. Shape/device (both) and PTS
  (TorchCodec) are validated per timed read; pixel-accuracy checks are
  validated separately and not part of every latency measurement.
- **CPU 720p and fresh CUDA lifecycle are not at performance parity**.
  Do not attribute the regression to CUDA stream synchronization without
  profiling. Warm CUDA random reads outperform the TorchCodec 0.10
  FFmpeg-CUDA backend but do not establish parity with its native
  random-seek implementation, which failed the tested workload.
- TorchCodec 0.17 (latest stable as of this report) should be run
  separately; these initial baselines use 0.10/0.9.
- Historical reproduction: `benchmarks/torchcodec_parity.cpp` and
  `benchmarks/torchcodec_parity.py` (removed; comparisons require rewriting
  against the new `mpds-python` API). Raw observation JSON:
  `/tmp/mpds-cuda-sdk/torchcodec-bench/gpu_cpu_comparison.json`.
