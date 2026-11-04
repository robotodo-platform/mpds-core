# NVIDIA hardware H.264 Dataset benchmarks and reset investigation

**Updated:** 29 October 2026. **Hardware:** GeForce RTX 4060, NVIDIA driver
610.57.04, GStreamer 1.28.8. All operations use the native MP4-backed
`Dataset` API. Measurements use synthetic moving YUV420 video stored in a
memory-backed MP4. These are exploratory **throughput** comparisons, not
quality-/bitrate-matched encoder results.

## Method

- x264: `x264enc` speed-preset 1, GOP 16, B=0/B=2, I420 input. NVENC:
  `nvh264enc` default preset, GOP 16, B=0/B=2, NV12 input. Both use
  `h264parse`; encode times include first-frame startup, Dataset writes,
  final encoder flush and MP4 close.
- Software decode: `h264parse ! avdec_h264 ! videoconvert`, four FFmpeg
  workers. Hardware: `h264parse ! nvh264dec ! cudadownload ! videoconvert`.
  Both return **CPU I420** bytes. GPU upload/download, conversion, and
  synchronization are part of the measured operation.
- Compare decoder outputs on **the same encoded MP4**. A fresh Dataset/codec
  session is created for each first-frame/sequential, random, and random-batch
  workload; setup is excluded, while the first decode's lazy initialization
  is counted. Use the same deterministic random request sequence.
- 720p: 96 encoded frames and 48 random requests; 1080p: 64 frames and 32
  requests. Each number is the median of **three serial Release executions**
  with `G_DEBUG=fatal-criticals`; milliseconds per frame/read. Correctness
  checks include buffer dimensions and a lossy-tolerant luma marker.

## Encoding

| Resolution / B-frames | x264 (ms/frame) | NVENC (ms/frame) | NVENC speedup | x264 KB/frame | NVENC KB/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| 720p, B=0 | 2.497 | 1.098 | 2.27× | 9.82 | 51.91 |
| 720p, B=2 | 3.889 | 1.229 | 3.16× | 9.39 | 48.85 |
| 1080p, B=2 | 8.985 | 2.629 | 3.42× | 8.84 | 67.75 |

The GPU streams are around 5–8× larger. The encoder settings and quality
levels are **not matched**: these are not compression-efficiency comparisons.

### Direct versus queued encoding (1 November 2026)

Isolated GStreamer experiment (not an MPDS Dataset benchmark): replace only
the source element (identity with synchronous pad push versus nonblocking
appsrc), keeping the encoder/parser/sink graph and input frames constant.
Preallocated 25 fps I420 (x264) or NV12 (NVIDIA) frames, 4 Mbit/s bitrate,
GOP 30, and continuous output collection on a separate thread. Timings
include **all submissions plus EOS/drain**, not just input enqueueing.
Warmup is excluded, mode order alternates, and fatal GStreamer criticals
are enabled. Seven-run medians, 720p, 120 frames, frames per second:

| Host | Encoder | Direct | Queued | Direct gain |
| --- | --- | ---: | ---: | ---: |
| RTX 4060 | x264 B=0 | 1339 | 1301 | +3% |
| RTX 4060 | x264 B=2 | 1179 | 1106 | +7% |
| RTX 4060 | NVENC B=0 | 1065 | 958 | +11% |
| RTX 4060 | NVENC B=2 | 1019 | 915 | +11% |
| Thor | x264 B=0 | 461 | 451 | +2% |
| Thor | NVENC B=0 | 938 | 780 | +20% |
| Thor | NVENC B=2 | 968 | 795 | +22% |
| Thor | V4L2 B=0 | 1367 | 823 | +66% |

At 1080p (80 frames; five-run medians), direct also won every tested
single-stream case: RTX x264 B=0/B=2 +5%/+3%, NVENC B=0/B=2 +8%/+9%;
Thor x264 B=0 +20%, NVENC B=0/B=2 +15%/+17%, V4L2 B=0 +40%.
Nonblocking appsrc accepts frames almost immediately but completes them
asynchronously; enqueue latency is not encoder throughput. A bounded/blocking
appsrc policy was separately checked at 720p, with broadly similar total
throughput but very different per-submit latency.

Two pipelines sharing **one submission thread**, 720p, 100 frames *per
encoder*, seven-run median aggregate frames per second:

| Host | Encoder | Direct | Queued | Faster |
| --- | --- | ---: | ---: | --- |
| RTX 4060 | x264 B=0 | 1302 | 1442 | Queued +11% |
| RTX 4060 | x264 B=2 | 1095 | 1192 | Queued +9% |
| RTX 4060 | NVENC B=0 | 1071 | 1071 | Equivalent |
| RTX 4060 | NVENC B=2 | 1029 | 1022 | Equivalent |
| Thor | x264 B=0 | 370 | 557 | Queued +50% |
| Thor | NVENC B=0 | 1834 | 1455 | Direct +26% |
| Thor | NVENC B=2 | 1890 | 1109 | Direct +70% |
| Thor | V4L2 B=0 | 1727 | 1108 | Direct +56% |

A longer two-stream, 160-frame x264 check again favored queued input (RTX
approximately 1502 vs 1347 fps; Thor 687 vs 358 fps, queued vs direct).
Thor throughput varied substantially across repetitions; do not extrapolate
the precise gain across thermals, load, or other encoder configurations.

All measured runs returned the expected frame counts and unique valid PTS,
with keyframes and no GStreamer errors. Independent H.264 decoding verified
40/40 frames with unique PTS for both modes (x264, NVENC B=0/B=2, and Thor
V4L2 B=0). The known-failing V4L2 B-frame path is excluded.

**Decision:** a universal switch to direct encoding is **not** justified.
It benefits single-stream and NVIDIA hardware throughput, but synchronously
encoding x264 on a shared serial dispatcher can reduce concurrent track
throughput. Before changing production defaults, test typed encoder and
Dataset end-to-end scheduling. No production code changed in this experiment.

#### Why queued x264 can win: thread-level parallelism

The prior x264 experiments specified `tune=zerolatency`, which enables
**slice threading**. A GStreamer/x264 runtime log confirmed
`sliced_threads=1` and five threads in that configuration; the B-frame
setting does not make this a frame-threading benchmark. GStreamer exposes
`threads` and `sliced-threads` independently. To isolate the effect, a
follow-up experiment removed the zero-latency tune, explicitly selected
frame/slice threading and the number of threads, and compared two x264
encoders sharing one packet-submission thread. The workload is 720p B=0,
120 frames per encoder, four-run median **aggregate** throughput:

| Encoder threading | RTX direct / queued fps | Thor direct / queued fps |
| --- | ---: | ---: |
| One frame thread | 405 / 773 | 193 / 382 |
| Four frame threads | 1742 / 1840 | 1001 / 1280 |
| Automatic frame threads | 1348 / 1377 | 1274 / 1285 |
| Four slice threads | 1001 / 1414 | 257 / 589 |

Process CPU-time instrumentation found that the RTX one-thread direct case
averaged about **1.0 CPU core**, but queued averaged **2.0**. With four frame
threads, utilization reached about 7.1 versus 8.4 effective cores;
the queued throughput advantage was much smaller. Thus the multi-track
regression reflects **insufficient overlap between encoders**, not a
fundamental synchronous encoding overhead.

An affinity control using two one-thread encoders further confirmed this.
Pinned to **one** CPU, RTX throughput was 404 direct / 401 queued fps and
Thor was 208 / 208 fps. With all CPUs available, RTX was 404 / 780 fps
and Thor 192 / 404 fps. Measured utilization was about one core for
direct and two for queued in the unrestricted case. x264 frame threading
can close most of the gap, but changes latency and buffering behavior;
its best settings depend on stream count and CPU allocation. These remain
isolated GStreamer experiments, not Dataset end-to-end results.

#### Fix validated: concurrent direct submission

A separate isolated GStreamer test assigned **one producer thread per
encoder**, without using appsrc, rather than pushing both encoders from
one serial thread. Two x264 encoders at 720p, 100 frames each, seven-run
median aggregate throughput (frames/second):

| Host / x264 threading | Direct serial | Queued serial | Direct parallel |
| --- | ---: | ---: | ---: |
| RTX / one frame thread | 405 | 774 | 774 |
| RTX / four slice threads | 1053 | 1415 | 1485 |
| RTX / automatic frame threads | 1336 | 1384 | 1482 |
| Thor / one frame thread | 201 | 405 | 407 |
| Thor / four slice threads | 257 | 574 | 623 |
| Thor / automatic frame threads | 1304 | 1365 | 1351 |

The original two-stream regression disappears with concurrent direct pushes.
RTX x264 B=2 (three runs, auto frame threads) also recovered approximately
1307–1371 fps direct parallel versus 1292–1332 fps queued.
For one-thread x264 on RTX, measured median **voluntary context switches**
were 208 direct serial, 214 queued serial and 213 direct parallel across
200 encoded frames. The extra appsrc handoff does **not** imply a large
process-wide context-switch reduction: x264's workers and waits dominate
in other configurations.

**MPDS integration:** the GStreamer backend currently rejects direct
raw-video input, and Dataset passes its single serial executor to all codec
factories. Supporting direct encoding without the multitrack regression
requires enabling direct encoder input and running each independent encoder
pump on a concurrent schedule (e.g., separate existing SerialExecutors),
while preserving per-encoder command order, frame/keyframe events, EOS,
output draining, and reset/reconfiguration. No extra GStreamer input queue
is needed. Benchmark and test the typed encoder and multi-track Dataset path
before changing defaults. No production change was made in this experiment.

## Decoding: direct input and matched source MP4

| Encoded MP4 | Decoder | First frame (ms) | Steady sequential (ms/frame) | Random (ms/read) | Random batch (ms/frame) |
| --- | --- | ---: | ---: | ---: | ---: |
| 720p B=0 x264 | avdec | 4.351 | 0.333 | 4.089 | 1.009 |
| | NVDEC | 15.740 | 1.306 | 10.234 | 3.058 |
| 720p B=0 NVENC | avdec | 8.478 | 0.746 | 13.527 | 1.739 |
| | NVDEC | 17.566 | 1.430 | 13.874 | 3.379 |
| 720p B=2 x264 | avdec | 4.494 | 0.387 | 4.957 | 1.159 |
| | NVDEC | 15.588 | 1.306 | 11.995 | 3.044 |
| 720p B=2 NVENC | avdec | 28.363 | 2.251 | 47.391 | 5.255 |
| | NVDEC | 19.038 | 1.413 | 14.653 | 3.439 |
| 1080p B=2 x264 | avdec | 6.776 | 0.950 | 8.995 | 2.897 |
| | NVDEC | 19.525 | 2.799 | 21.960 | 6.556 |
| 1080p B=2 NVENC | avdec | 54.965 | 3.805 | 70.823 | 10.348 |
| | NVDEC | 29.485 | 2.990 | 25.669 | 6.935 |

For NVDEC, queued input was slightly faster on sequential/batch workloads
but significantly slower for individual random seeks. Queued NVDEC B=2
random-read medians were 35.407 ms (720p x264), 39.658 ms (720p NVENC),
47.632 ms (1080p x264), and 54.964 ms (1080p NVENC). Direct mode was
11.995, 14.653, 21.960 and 25.669 ms on the same respective streams.

Overall, NVENC markedly improves encoding throughput. NVDEC is **not
universally faster** than CPU decoding with CPU-resident I420 output. The
relative decoding performance depends on the encoded bitstream and random
versus sequential access; no GPU-resident or zero-copy output is measured.

## NVDEC queued reset correctness: reproduced and fixed

**Before fix:** Full-resolution and even a 320×180 Dataset benchmark
reproduced a GStreamer critical assertion under `G_DEBUG=fatal-criticals`:

```text
gst_nv_decoder_negotiate: assertion 'input_state != nullptr' failed
```

A native GDB backtrace on the appsrc streaming thread placed the assertion
inside `gst_nv_decoder_output_picture` while a new **stream-start** sticky
event invoked `gst_h264_decoder_drain_output_queue`. The previous generation
had asynchronously produced decoded pictures, but the queued pipeline's
`NULL → PLAYING` restart had already invalidated its decoder input state.

**Codec-layer fix:** Before the queued pipeline transitions to NULL, push
`FLUSH_START` followed by `FLUSH_STOP` downstream from the source pad, then
wait for the NULL transition and restart. This discards delayed decoder
pictures before destroying the old state; no changes to Dataset, MP4Container,
or decoder factory configuration are needed. The existing
direct-mode in-place flush remains unchanged.

**Validation after fix:** The 320×180 smoke test, 720p B=0/B=2, and 1080p
B=2 full Dataset benchmarks all pass with `G_DEBUG=fatal-criticals`,
including **three serial Release runs per full-resolution case** with zero
GLib criticals/warnings. The opt-in NVIDIA queued/direct tests compare every
I420 byte against an independent software decoder of the **same NVENC MP4**,
including B=0/B=2, nonzero presentation origin, forward/backward/repeated
seeks. The CUDA-free regression suite and selected ASan/UBSan tests also
pass. A new opt-in CTest `mpds_nvidia_dataset_benchmark_smoke` enforces the
formerly failing fatal-critical scenario.

These checks establish correctness only for the tested RTX/GStreamer/software
configurations. They do **not** establish Jetson V4L2/NVMM behavior or
GPU-resident image-buffer semantics.

### Follow-up: queued in-place reset (1 November 2026)

Queued decoders now reuse the GStreamer pipeline after EOS instead of
reconstructing it. Unlike a flush pushed directly onto `appsrc`'s source pad,
`gst_element_send_event(appsrc, FLUSH_START/FLUSH_STOP)` also clears appsrc's
internal EOS state, allowing further buffers. Direct mode keeps its existing
pad-push reset. Decoder sessions are cached only for identical codec headers;
changed decoder configuration constructs a fresh pipeline.

Correctness: native x86 tests (including 32 repeated decoder resets and
alternating AVC decoder descriptions), x86 NVDEC B=2, Thor NVDEC B=2, and
Thor V4L2 B=0 passed under `G_DEBUG=fatal-criticals`. Thor's short V4L2 B=0
test also passed `G_DEBUG=fatal-warnings`. The pre-existing Thor V4L2 **B=2
encoder timestamp defect remains**; it is not part of the supported set.

Matched Dataset random-read timings for the new in-place queued mode versus
unchanged direct mode (milliseconds/read, lower is better):

| Machine / stream / resolution | Direct | Queued in-place | Method |
| --- | ---: | ---: | --- |
| RTX 4060, x264 B=2, 1280×720 | 14.06 | 20.03 | Three-run median; 72 frames, 32 seeks |
| RTX 4060, NVENC B=2, 1280×720 | 16.69 | 23.24 | Three-run median; 72 frames, 32 seeks |
| Thor, x264 B=2, 1280×720 | 15.11 | 29.17 | Single run; 72 frames, 24 seeks |
| Thor, NVENC B=2, 1280×720 | 20.47 | 32.54 | Single run; 72 frames, 24 seeks |
| Thor, V4L2 B=0, 640×360 | 28.27 | 33.70 | Single run; 50 frames, 18 seeks |

In-place queued reuse removes most of the previous decoder-restart overhead,
but **still does not match direct input for random seeks**. Therefore the
two input modes remain available. Do not delete direct mode in the name of
simplification without a new matched performance result.

### Root cause: speculative input after asynchronous submission

The queued/direct gap is not just decoder initialization or `appsrc` overhead.
In the matched 720p B=2 Dataset random-seek workload (24 requests), temporary
backend counters recorded **284/285 packets submitted in direct mode versus
656 in queued mode** on RTX 4060 (x264/NVENC source MP4, respectively). Thor
showed 284/271 direct versus 656 queued. `Dataset::read_impl` submits the next
packet after a coroutine scheduling yield; the queued `appsrc` accepts packets
faster than its separate streaming thread can produce the requested output,
so Dataset reads ahead unnecessarily. Direct pad-push provides natural
backpressure because the submitting thread executes downstream decoding.
GStreamer's [appsrc contract](https://gstreamer.freedesktop.org/documentation/applib/gstappsrc.html)
explicitly requires queueing and a separate streaming thread.

A standalone pass-through test measured median submit-to-sample latency of
0.45 µs direct vs 3.80 µs queued on RTX, and 1.04 vs 18.54 µs on Thor
(300 samples per mode). This confirms a scheduling cost but is insufficient
alone to explain the millisecond-scale Dataset gap. A **diagnostic-only**
100–250 µs delay after Dataset submissions reduced queued packet counts and
improved RTX 720p queued latency (x264 MP4: 19.2 → 16.7 → 15.2 ms/read;
NVENC MP4: 22.5 → 18.9 → 17.0 ms/read). The delay is not a viable fix:
it blocks the executor and also slows direct mode. These are individual
diagnostic runs, not controlled performance medians.

**Next optimization target:** output-aware, nonblocking input pacing with
correct handling of delayed B-frames and codec reorder depth. `Driver`'s
`queued_inputs` counts only commands not yet submitted to GStreamer, not
buffers already accepted into `appsrc`; it is not sufficient as-is for
end-to-end backpressure. Keep synchronous direct input as the random-seek
baseline until a paced queued path matches it without extra decoding.

## CUDA context and decoder lifetime

GStreamer lifecycle traces for the short opt-in tests (two encoded streams,
one NVENC and one NVDEC session per stream) showed:

| Event | NVDEC queued | NVDEC direct |
| --- | ---: | ---: |
| New CUDA contexts, including encoder | 4 | 4 |
| Decoder-object finalizations | 8 | 2 |
| Decoder negotiation log lines | 32 (~8 cycles) | 8 (~2 cycles) |
| GLib criticals | 0 | 0 |

With no explicit context sharing, CUDA contexts are created **per codec
session, not per seek**. The direct path avoids much of the decoder
reinitialization on seeks. These events are not a direct measurement of GPU
utilization.

### Explicit GStreamer CUDA context sharing (verified)

The AV backend now exposes `av::make_gstreamer_cuda_context(device_id)` and
an optional `GStreamerEncoderOptions::cuda_context` or `GStreamerDecoderOptions::cuda_context` shared pointer. Independent
encoder/decoder sessions can use the *same* GStreamer CUDA device context;
its lifetime is tied to reference-counted session/configuration ownership,
not to Dataset. There is no automatic global cache.
The implementation uses GStreamer's supported `GstContext` propagation and
is compiled only when its CUDA runtime library is found; the CUDA developer
SDK is not required merely to use its opaque context API. The caller must
choose an appropriate device for all sessions receiving the context.

Across 320×180 smoke tests, GStreamer logged **one CUDA context creation**
with sharing, instead of separate contexts for codec sessions. Both queued
and direct NVIDIA Dataset tests pass byte-exact software H.264 comparison
with and without sharing, including B=0/B=2 and independent seeks.

Three-run Release medians for B=2, same Dataset MP4 workloads and request
sequences, `G_DEBUG=fatal-criticals` on an RTX 4060:

| Setup operation | 720p fresh | 720p shared | 1080p fresh | 1080p shared |
| --- | ---: | ---: | ---: | ---: |
| NVENC session | 71.64 ms | 0.34 ms | 73.93 ms | 0.31 ms |
| NVDEC direct, NVENC MP4 | 76.18 ms | 1.56 ms | 79.13 ms | 1.41 ms |
| NVDEC queued, NVENC MP4 | 74.45 ms | 1.39 ms | 77.70 ms | 1.34 ms |
| Initial CUDA context (once) | — | 83.02 ms | — | 84.44 ms |

The shared-mode setup figures **exclude the separately measured initial
context creation**. For many independent sessions on one GPU this can
amortize the initial ~84 ms cost; for a single session it may not help.
The observed steady NVDEC and random-read latencies changed little:
720p NVENC B=2 direct steady 1.397 → 1.411 ms/frame and random reads
14.748 → 14.718 ms/read; 1080p steady 3.055 → 2.888 ms/frame and random
25.551 → 25.378 ms/read (fresh → shared). Do not claim a per-frame
throughput win from this optimization.

Example of sharing an AV-layer context without exposing pipelines:

```cpp
auto cuda = mpds::av::make_gstreamer_cuda_context(0);
mpds::av::GStreamerEncoderOptions encoder{.cuda_context = cuda};
mpds::av::GStreamerDecoderOptions decoder{.cuda_context = cuda};
auto writer = mpds::av::make_gstreamer_encoder("nvh264enc", encoder, schedule);
auto reader = mpds::av::make_gstreamer_decoder("nvh264dec", decoder, schedule);
```

The current Dataset Image output remains CPU-owned; GPU-resident output has
not been validated. Native
Jetson AGX Thor B=0 V4L2/NVMM encode/decode has subsequently been validated
in [the Thor report](jetson-thor-hardware-validation.md). However, Thor
V4L2 B-frame MP4 is affected by incorrect PTS/DTS despite actual B-slices;
GPU-resident output and concurrent multi-device stress remain separate
validation work. This feature does **not** change Dataset codec-factory
contracts or add a backend cache.

### Unified CPU/CUDA input caps — 4 November 2026

The public NVENC encoder now forwards the actual input sample's caps via
`gst_app_src_push_sample()`; the backend uses `cudaupload ! cudaconvert`
and retains one configured encoder across changes between system memory
and `memory:CUDAMemory`. RTX 4060 integration tests passed CPU/CUDA
alternating RGB24 and NV12 frames with independently decoded image-content
checks. No input-memory API or second pipeline-lifecycle path was added.

Follow-up verification on the RTX 4060 ran `mpds_nvenc_rgb_gray_tests` and
`mpds_nvenc_cuda_handoff_tests` with `G_DEBUG=fatal-criticals`. Both passed;
the latter uses 12 alternating CPU/CUDA frames for **each** of RGB24 and NV12,
checks every decoded frame, and retains the native CUDA samples after shutting
down their producer. The backend no longer inspects `gst.cuda.memory` or
rejects inputs based on a separate memory-domain rule; GStreamer receives
the native sample caps and negotiates the input itself. Pixel-format and
dimensions checks remain independent of memory negotiation.

**NVDEC negotiation failure resolved (4 November 2026):** The Dataset fixture
uses the selected `gstreamer:nvh264dec` backend, not the test's handwritten
pipeline. Its actual decoder pipeline omitted `h264parse` and passed the
MP4 `video/x-h264,stream-format=avc,codec_data=...` caps straight to NVDEC;
`nvh264dec:sink` rejected them with `GST_FLOW_NOT_NEGOTIATED`. The backend
now inserts the standard GStreamer H.264/H.265 parser ahead of the corresponding
NVDEC decoder. The test's I420-sized decoded-frame expectation was also
updated to match Dataset's RGB24 output. On RTX 4060, all five NVIDIA CTest
cases pass, including queued/direct Dataset roundtrips and the NVIDIA Dataset
benchmark smoke test. No MPDS-side bitstream conversion or special-case
negotiation was added. Jetson/NVMM validation remains deferred.

An **isolated GStreamer graph comparison** used 1280×720 RGB, 120 synthetic
black frames and NVENC B=0. Seven runs alternated order; medians include
pipeline setup and drain, not MPDS Dataset or appsrc overhead:

| Graph | Median elapsed |
| --- | ---: |
| `videoconvert ! NV12 ! nvh264enc` | 0.527 s |
| `cudaupload ! cudaconvert ! CUDA NV12 ! nvh264enc` | 0.294 s |

The CUDA conversion graph was approximately 1.79× faster in this isolated
case. These are not compression-quality-matched, real-image, or Dataset
performance results; a Dataset-level comparison remains necessary.

## Reproduction

```sh
# CUDA-capable desktop machine with the listed GStreamer elements:
cmake -S . -B build/pixi -DMPDS_TEST_NVIDIA=ON
cmake --build build/pixi --target mpds_gstreamer_tests mpds_nvidia_dataset_bench
ctest --test-dir build/pixi -R 'mpds_nvidia' --output-on-failure

# For measurements use an optimized build:
cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release -DMPDS_BUILD_BENCHMARKS=ON
cmake --build build/bench --target mpds_nvidia_dataset_bench
G_DEBUG=fatal-criticals ./build/bench/mpds_nvidia_dataset_bench 1280 720 96 48 2
G_DEBUG=fatal-criticals ./build/bench/mpds_nvidia_dataset_bench 1920 1080 64 32 2
G_DEBUG=fatal-criticals ./build/bench/mpds_nvidia_dataset_bench 1280 720 96 48 0

# Compare fresh CUDA contexts with one explicitly shared AV context:
MPDS_BENCH_SHARE_CUDA_CONTEXT=1 G_DEBUG=fatal-criticals \
  ./build/bench/mpds_nvidia_dataset_bench 1280 720 96 48 2
```

**Next hardware work:** Validate Jetson Orin V4L2/NVMM separately, resolve
the Thor B-frame presentation-timestamp issue, and test GPU-resident
output and concurrent/multi-device context lifetime where supported.
Explicit CUDA context sharing is opt-in and verified on RTX and Thor's
CUDA codec path; it is not an NVMM/V4L2 sharing contract. Typed data-codec
registration remains a separate P1 design task.
