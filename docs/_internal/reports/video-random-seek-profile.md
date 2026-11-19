# Random-access video decoding: MPDS vs TorchCodec

## Matched native C++ random-seek attribution (5 November 2026)

**The remaining random-seek gap is primarily a synchronous benchmark-boundary
effect.** The original Dataset benchmark repeatedly called
`Dataset::read(timestamp).get()`, blocking and waking the calling thread on
every frame; TorchCodec's `get_frame_at` is synchronous and does not make
that handoff. For native async C++ callers, one `Task` looping over
`co_await dataset->read(timestamp)` avoids the per-request caller wakeup
without changing the existing GStreamer codec pump, decoder threads, or API.

To isolate the native cost, two *independent C++ Release executables* decoded
the same in-memory 64x64 H.264 MP4 bytes using one CPU FFmpeg decoder thread,
RGB24 output, warm persistent decoders, and identical exact requested indices.
MPDS used the real `Dataset` API with Orc-enabled GStreamer 1.28.8; the other
executable linked directly against TorchCodec 0.9's **native
`SingleStreamDecoder`**, `AVIOFromTensorContext` on the same bytes, and
`VideoStreamOptions` specifying NHWC, `SWSCALE`, and one FFmpeg thread. Both
checked frame dimensions and exact presentation timestamps outside the
measured decode operation. Output RGB math can differ between GStreamer and
swscale, as described below.

The original seeded 64-index sequence contains an immediately repeated frame
(frame 34 at request 7). MPDS caches that frame; TorchCodec's scalar API
decodes it again. To compare equal decode work, the second adjacent 34 was
changed to 35 **in both request lists** (not in either MP4); all other indices
and the encoded source files were unchanged. FFmpeg function interception
confirmed **identical send, receive and decoded-frame counts on every
request** with that list: across 64 requests, 391 packets for B=0, 506
packets for B=2, and 391 decoded frames in each B-frame configuration.

**11 alternating, uninstrumented C++ trials (10 full traversals/trial),
median wall latency:**

| Warm random request | MPDS `.get()` | MPDS `co_await` | TorchCodec C++ |
| --- | ---: | ---: | ---: |
| H.264 B=0 | 380.65 us | 358.86 us | 348.92 us |
| H.264 B=2 | 437.61 us | 410.21 us | 404.17 us |

TorchCodec's normal Python API was benchmarked separately but is **not** the
native C++ reference above. The C++ coroutine path is within ~1.5–2.8% wall
latency of native TorchCodec on random seeks and removes ~22–27 us versus a
blocking `.get()` on every request. An earlier nine-run MPDS `co_await` vs
TorchCodec *Python* comparison was essentially equal on this exact fixture,
but Python time is not a substitute for the stricter native target.

**CPU overhead:** Three further alternating native C++ `perf stat` runs
excluded process startup and removed per-frame diagnostic-stat queries from
the TorchCodec timing harness. MPDS async used ~**1.511M CPU cycles and
2.486M instructions/request** at B=0 versus TorchCodec C++ **1.527M cycles
and 2.558M instructions**; B=2 used **1.751M/2.855M** versus
**1.766M/2.973M**. MPDS therefore used ~1% fewer CPU cycles and ~3–4%
fewer instructions on this matched native workload despite modestly higher
wall latency. With a single coroutine, MPDS also avoided the approximately
two context switches/read measured in the `.get()`-per-frame pattern. These
process-wide counters include the different post-read frame validation and
image ownership implementations, not just the decoder call; do not treat a
1% result as a general performance win across codecs/resolutions.

**Direct measurement of the remaining stages:** A temporary `LD_PRELOAD`
interposer counted/timed the actual FFmpeg calls in *both native C++ processes*
over 30 identical 64-request passes, on the same library binaries (MPDS:
FFmpeg 63; TorchCodec: FFmpeg 59). Values are averages per request and are
**diagnostic**, since interception itself perturbs timing:

| Stage | MPDS B=0 | TorchCodec C++ B=0 | MPDS B=2 | TorchCodec C++ B=2 |
| --- | ---: | ---: | ---: | ---: |
| `avcodec_send_packet` calls | 6.109 | 6.109 | 7.906 | 7.906 |
| `avcodec_send_packet` accumulated time | 313.1 us | 333.0 us | 359.4 us | 379.5 us |
| Decoded-frame return count | 6.109 | 6.109 | 6.109 | 6.109 |
| `avcodec_receive_frame` time | 1.18 us | 1.57 us | 1.37 us | 1.74 us |
| `av_read_frame` time | — | 34.9 us | — | 39.6 us |
| `gst_pad_push` inclusive time | 346.9 us | — | 393.6 us | — |
| RGB conversion time | 4.24 us | 1.50 us | 4.12 us | 1.46 us |

`gst_pad_push` invokes nested downstream FFmpeg decoder calls; therefore its
time and `avcodec_send_packet` time **must not be added together**. TorchCodec
separately calls `av_read_frame` to demux; MPDS uses GPAC sample extraction
(~8–10 us/request in the Dataset stage profile). GStreamer pad/stream/caps
work, output buffer allocation/transfer, decoder reset, and RGB conversion
consume some of the faster FFmpeg 63 decoder's advantage. B=2 GStreamer also
invokes slightly more flushes (~1.06 vs ~0.92 per request), but no extra
decoded frames. The hook data do not justify attributing the final ~4–7 us
native wall-time difference to any one removable operation.

The temporary Dataset stage timers also showed ~3.7–4.0 us/request at initial
executor entry, ~8–10 us GPAC sample extraction, ~11–13 us decoder reset and
~9–10 us packet enqueue, with the dominant remaining interval spent
**decoding during coroutine yields**. Do not misinterpret yield duration as
idle scheduling time or subtract stage totals across different libraries.

**Result:** Native coroutine MPDS Core is close to but **not reliably faster
than native TorchCodec in per-request wall latency** on these 64x64 fixtures.
The repeated synchronous `.get()` benchmark overstates that gap. Orc-enabled
GStreamer, original codec pump, and the existing asynchronous Dataset API
remain intact. Neither a second codec backend nor additional per-packet
scheduling paths are justified by these measurements. Broader
resolutions/real footage and matched cross-platform tests remain open. All
temporary tracing code resides only under ignored `build/perf-local/`.

### Automatic decoder threading is workload-sensitive (5 November 2026)

The matched comparison above deliberately uses one decoder worker in both
libraries. A separate seven-trial, ten-traversal comparison tested GStreamer's
default `max-threads=0` (`thread-type=auto`) against explicit one-thread
decoding and TorchCodec with one FFmpeg thread:

| Workload | MPDS one thread | MPDS automatic threads | TorchCodec one thread |
| --- | ---: | ---: | ---: |
| B=0 sequential | 65.8 us | **26.7 us** | 60.6 us |
| B=2 sequential | 59.7 us | **27.2 us** | 53.4 us |
| B=0 random | 378.8 us | 455.6 us | 369.7 us |
| B=2 random | 441.8 us | 471.7 us | 419.6 us |

Automatic threading reduces sequential wall time by ~2.2–2.5x, but process
CPU time rises ~1.3–1.4x and voluntary context switches reach ~2.2–2.8 per
frame. On random seeks, automatic threading is ~12–23% slower than the
one-thread MPDS path. Three additional 50-traversal CPU measurements found
~1.31–1.35 ms CPU/request and ~52–57 voluntary context switches/request with
automatic threading, versus ~0.37–0.43 ms CPU/request and effectively zero
voluntary context switches with one thread. The random workload repeatedly
flushes and restarts the decoder, so frame-thread synchronization is
particularly costly there.

**Do not force one decoder thread globally.** Automatic threading can improve
sequential latency substantially, while one thread is better for these small
random seeks and uses less CPU. The Python binding currently cannot express
GStreamer's decoder thread properties, so choosing a consistent default or
exposing a small typed option remains an API/default-policy decision. The
thread count is not changed by this benchmark.

### Can per-read `co_await` be removed? (5 November 2026)

There are two different coroutine yields in this path and they must not be
conflated:

- The **caller-level** `co_await dataset.read(timestamp)` composes one async
  Dataset read into the caller's task. Replacing it with `.get()` for every
  timestamp adds a blocking wait/wakeup per request. On the matched random
  workload above, that costs ~22–27 us/request; a separate 11-run, sorted,
  unique-index test measured `.get()` ~7–10% slower than one coroutine
  consuming the reads with `co_await`.
- The **per-packet** `co_await schedule_on(executor)` inside `read_impl`
  yields to the GStreamer codec pump. `decoder.decode()` queues a packet for
  that pump, which is itself dispatched on the same serial executor. Removing
  the yield starves the pump while `read_impl` continues feeding packets,
  preventing incremental output/backpressure. The prior ablation regressed
  random seeks by ~5–7x; retain this yield.

`read_batch` already avoids a separate initial executor dispatch per read:
it acquires one Dataset operation lease, schedules once, and calls
`read_impl` directly. It also sorts/deduplicates requests and retains all
returned rows until the batch completes. To isolate scheduling from that reordering,
an ignored Release harness compared 46 **unique, already sorted** timestamps
from the same 96-frame 64x64 H.264 fixture, 20 traversals per run, one CPU
decoder worker, and 11 alternating trials:

| Per requested frame | B=0 | B=2 |
| --- | ---: | ---: |
| `.get()` per read | 128.48 us | 116.61 us |
| One coroutine, `co_await read()` | **117.22 us** | **108.93 us** |
| `read_batch().get()` | 122.44 us | 111.97 us |

The batch medians were ~3% slower than the streaming coroutine medians
(paired differences were small and noisy), despite avoiding per-read
dispatch. Sorting, result-vector materialization and retaining all images
offset the saved scheduling. Thus batching does **not** justify replacing
the coroutine loop for an already ordered streaming workload. On the same
64-request random list, `read_batch` was much faster (~91/85 us per requested
frame versus ~385/442 us for the random coroutine loop, B=0/B=2), but that
benefit comes from sorting/deduplicating the indices and avoiding random
decoder resets—not from removing `co_await`.

**Decision:** keep the async `Task` API and caller-level `co_await` for
streaming reads; use the existing `read_batch` when the caller has a batch of
independent timestamps and can accept sorted execution plus temporary
materialization of the results. Do not add a synchronous per-frame API, a
new callback/visitor API, or executor-affinity plumbing just to remove the
small per-read dispatch. The measurements show no net batch win for ordered
streaming, and the internal per-packet yield is required for codec progress.

## Steady sequential RGB24 overhead: CPU profiling and Orc build gap (5 November 2026)

**Outcome: the primary measured steady-sequential difference is GStreamer's
I420-to-RGB24 converter, not MPDS scheduling, packet copies, or tensor mapping.**
Performance still does **not** meet the native C++ lower-overhead-than-TorchCodec
gate; no conversion implementation was replaced in MPDS.

Benchmark contract: identical in-memory H.264 MP4 bytes, the same 96-frame
presentation-index traversal, warmed/reused decoder, RGB24 output, CPU-only,
one FFmpeg decoder worker, and application startup excluded. The experimental
MPDS path called the **actual C++ `Dataset::read` API**, then optionally mapped
the returned tensor *outside* the read timer. TorchCodec 0.9 used CPU
`VideoDecoder.get_frame_at` with NHWC output. Repeating the traversal required
one backward seek per 96-frame cycle; that reset was timed separately.

| Steady sequential per frame | MPDS C++ | TorchCodec Python/native | Difference |
| --- | ---: | ---: | ---: |
| H.264 B=0, 64x64 | ~81–82 us | ~65 us | ~17 us |
| H.264 B=2, 64x64 | ~75 us | ~55.6 us | ~19 us |
| H.264 synthetic, 1280x720 | ~6.40 ms | ~1.87 ms | ~4.53 ms |

The small-frame comparison used 4,750 decoded requests per MPDS run and
9,500 per TorchCodec run, with additional 66,500-request `perf` runs. HD
used the same 96-frame synthetic MP4 and 760 decoded requests each. The
timing boundaries are closely matched but not exactly equivalent: TorchCodec
materializes a native tensor during decoding, whereas MPDS retains a native
GStreamer image until `tensor()` is called. MPDS tensor mapping costs only
~0.35–0.38 us for 64x64 and ~2.6–6.5 us for 720p; this does **not** explain
the gap. These are diagnostic CPU measurements, not generalized throughput
claims across other footage or codecs.

The same-process Linux `perf record` call-stack profiles (one worker, CPU
cycles, zero lost samples) showed:

| Exclusive CPU cycle share | MPDS 64x64 B=0 | MPDS 64x64 B=2 | TorchCodec B=0 | TorchCodec B=2 |
| --- | ---: | ---: | ---: | ---: |
| FFmpeg `libavcodec` | 57.8% | 53.6% | 74.6% | 71.6% |
| GStreamer `libgstvideo` | 24.9% | 25.7% | — | — |
| `video_orc_convert_I420_ARGB` alone | 21.3% | 23.1% | — | — |
| FFmpeg `libswscale` | — | — | 1.5% | 2.4% |

For the synthetic **720p steady** workload, `perf` attributed **74.6%** of
MPDS CPU cycles to `libgstvideo` (68.6% to
`video_orc_convert_I420_ARGB`) and 22.3% to `libavcodec`. TorchCodec spent
~74.6% in `libavcodec` and **14.4% in `libswscale`**. The `perf` percentages
are proportions, not additive stage latency; however, they point to the
conversion algorithm rather than MPDS's own methods.

An independent native C++ conversion benchmark used a cached converter,
identical I420 input, RGB24 output, one CPU worker, nine timing rounds, and
FFmpeg 9's `sws_scale`:

| I420 to RGB24 only | Pixi GStreamer 1.28.8 | FFmpeg `swscale` | Relative |
| --- | ---: | ---: | ---: |
| 64x64 | 20.4 us | 1.34 us | 15.2x |
| 1280x720 | 4.42 ms | 0.278 ms | 15.9x |

**Crucial build finding:** The project's Pixi `libgstvideo-1.0` 1.28.8 has
no `liborc` dynamic dependency, and setting `ORC_CODE=backup` does not change
its converter latency. The system GStreamer 1.22 `libgstvideo` **does** link
to `liborc-0.4`. Testing this *same* system GStreamer build with Orc JIT
enabled versus `ORC_CODE=backup` confirmed the effect:

| System GStreamer 1.22 I420 to RGB24 | Orc enabled | Orc fallback | Relative speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 5.9 us | 18.3 us | ~3.1x |
| 1280x720 | 1.16 ms | 3.85 ms | ~3.3x |

In both cases, the Orc-enabled and fallback results had **identical full-frame
RGB checksums**. The system and Pixi GStreamer versions differ; the matched
*within-system-version* Orc on/off result establishes Orc acceleration as a
material optimization, not necessarily the only difference between those
builds. The Pixi binary is already built without a usable Orc acceleration
path: merely adding `liborc` at runtime is **not** a verified fix. An
**Orc-enabled GStreamer build** is the lowest-complexity next experiment.

Image quality is also relevant. Matching GStreamer and FFmpeg source
colorimetry to BT.601 reduced mean channel differences on 720p I420 from
~9.3/255 to ~1.0/255, without materially changing the ~16x conversion-only
speed difference. Their RGB values are not byte-for-byte identical, so
substituting `swscale` inside MPDS would change output semantics and duplicate
conversion ownership; it is **not justified or implemented**. Dithering,
chroma-resampler, chroma-mode and `videoconvertscale` experiments provided
no reproducible major improvement (at most a few percent on a neutral-chroma
64x64 fixture); all temporary settings were reverted.

**M2 next step:** Establish a CPU-only GStreamer runtime with Orc enabled
for the actual MPDS Core build, preferably the same GStreamer version, then
rerun the exact matched Dataset/TorchCodec tests and color-rich image
correctness. Measure the remaining gap *after* fixing the environment.
Do not add a custom libswscale conversion path, a second decoder backend,
additional threads or an async-pump redesign on the current evidence.

### Orc-enabled GStreamer 1.28.8 verification (5 November 2026)

**Completed in an isolated local runtime.** Downloaded release sources for
GStreamer `gst-plugins-base` **1.28.8** and Orc **0.4.42**. Built Orc and
`libgstvideo-1.0.so.0.2808.0` from source using Meson in Release mode with
`-Dorc=enabled -Dorc-compiler=enabled`, against the existing Pixi GStreamer
1.28.8 core. `ldd` confirms the rebuilt `libgstvideo` links to
`liborc-0.4.so.0`; the original Pixi library does not. All build outputs
remain under `build/perf-local/orc-enable/` (ignored by Git). **No system or
Pixi package-owned libraries were overwritten.** To run with the verified
runtime in this workspace:

```sh
export LD_LIBRARY_PATH="$PWD/build/perf-local/orc-enable/runtime/lib:$PWD/.pixi/envs/default/lib"
export LD_PRELOAD="$PWD/.pixi/envs/default/lib/libstdc++.so.6"
build/torchcodec-venv/bin/python benchmarks/torchcodec_compare.py build/bench-release/mpds_dataset_bench --runs 7 --threads 1
```

With one CPU decoder thread, **11 alternating Release trials** of the exact
same `mpds_dataset_bench` executable showed:

| MPDS Dataset API, 64x64 | Original Pixi 1.28.8 | Orc-enabled 1.28.8 | Speedup |
| --- | ---: | ---: | ---: |
| B=0 steady sequential | 89.39 us | 73.29 us | 1.22x |
| B=2 steady sequential | 80.66 us | 64.37 us | 1.25x |
| B=0 random seek | 442.67 us | 414.13 us | 1.07x |
| B=2 random seek | 501.65 us | 490.47 us | 1.02x |
| B=0 random batch | 131.06 us | 120.60 us | 1.09x |
| B=2 random batch | 125.29 us | 116.58 us | 1.07x |

The **seven-run matched TorchCodec 0.9 CPU comparison** with the Orc runtime
measured MPDS/TorchCodec steady sequential **73.6/65.6 us** for B=0 (1.12x)
and **65.3/57.4 us** for B=2 (1.14x); random seek **433.8/394.2 us** B=0
and **497.8/454.5 us** B=2 (both ~1.10x). The benchmark's *first frame*
still includes initial plugin/decoder startup and must not be conflated with
steady-state performance.

An independent synthetic **1280x720** fixture, using the real C++ Dataset
API, repeated 96-frame traversal, one decoder thread, and seven alternating
runs, improved from **6.35 ms to 2.49 ms per steady frame (2.55x)**. The
corresponding TorchCodec steady frame time was approximately **2.20 ms** on
this fixture. Thus the native lower-overhead-than-TorchCodec gate is
**not yet met** even after Orc, although most of the original HD performance
gap was eliminated. In Orc-enabled HD `perf`, `libavcodec` accounts for ~61%
of cycles, `libgstvideo` ~17%, and Orc JIT code ~15%, replacing the old
unaccelerated GStreamer conversion hotspot (~75% `libgstvideo`).

**Pixel correctness:** Full-frame RGB24 FNV hashes on chroma-varying synthetic
I420 frames were identical for the original Pixi converter, the rebuilt
Orc-enabled converter, and the same rebuilt converter with `ORC_CODE=backup`:
`9966403740779654461` at 64x64 and `7985496976276416810` at 1280x720.
On this same-version build, conversion-only 64x64 time fell from ~19.3 to
~3.43 us and HD from ~4.05 ms to ~0.66 ms. This proves Orc is active and
preserves RGB output for those fixtures. The complete native suite passed
**19/19 tests**, including GStreamer integration, with fatal GStreamer
criticals enabled and the replacement library loaded. No application/API
changes or decoder-thread increases were made.

**Remaining decision:** This is a verified *local benchmark runtime*, not a
supported Pixi or cross-platform packaging change. Adding an `orc` package
beside the original precompiled `libgstvideo` is insufficient; a genuinely
Orc-enabled `gst-plugins-base` build is necessary. The project should select
an appropriate Orc-enabled GStreamer distribution/build dependency before
shipping or changing `pixi.toml`/`pixi.lock`. Do not silently replace
package-managed shared libraries or introduce a second conversion backend.

## Native C++ overhead target — 4 November 2026

**Target:** MPDS Core native C++ Dataset CPU decoding should have *lower
steady-state overhead than TorchCodec* under the same source, output RGB24,
thread count (one) and seek workload. One-time application/GStreamer plugin
startup is **excluded** from this steady-state target; per-decoder setup is
measured separately. The target has **not** yet been met on the 64x64 fixture.

Five-run current baseline using one CPU decoder worker per library:

| Warm/steady workload | MPDS | TorchCodec | MPDS/TorchCodec |
| --- | ---: | ---: | ---: |
| B=0 random seek | 446.1 us | 380.0 us | 1.17x |
| B=2 random seek | 509.4 us | 434.7 us | 1.17x |
| B=0 steady sequential | 91.6 us | 63.5 us | 1.44x |
| B=2 steady sequential | 80.6 us | 55.4 us | 1.45x |

### Inline pump hypothesis: tested and rejected

A temporary direct-mode path submitted packets and drained output **inline
under the codec driver's existing mutex**, when no commands/flush/reconfigure
were pending, while Dataset skipped the per-packet yield. An execution counter
confirmed over 1,000 packet submissions used that branch. Seven alternating
one-thread CPU-only full-benchmark comparisons found **no material benefit**:

| Operation | Existing pump | Inline experiment |
| --- | ---: | ---: |
| B=0 random seek | 434.8 us | 439.3 us |
| B=2 random seek | 501.6 us | 499.1 us |
| B=0 steady sequential | 89.8 us | 89.6 us |
| B=2 steady sequential | 80.5 us | 79.4 us |
| B=0 random batch | 131.1 us | 134.6 us |
| B=2 random batch | 127.0 us | 128.1 us |

Nine alternating warmed, read-only Dataset trials (no encoding) found a
**2.5%** B=0 improvement (386.8 → 377.3 us/read), which did not carry through
consistently to the full benchmark. Five paired `perf stat` runs per B-frame
setting found only **0.4–1.5% fewer CPU cycles**, ~1% fewer instructions,
and **unchanged ~2 context switches/read**. The same experimental path passed
19/19 native tests with `G_DEBUG=fatal-criticals`; this verifies the tested
cases, not the complete general concurrency contract. All experimental code
was reverted. The existing caller→Dataset executor boundary remains, as do
GStreamer output notifications, so inline packet submission does **not**
eliminate the recurring task transitions. A unified-pump refactor is **not
justified** by this evidence.

**Measured and rejected native micro-optimizations** (all were experimentally
implemented and then reverted; production API/behavior unchanged):

- Transfer encoded `std::vector` payload ownership into GstBuffer instead of
  the existing allocate-and-copy. Eleven alternating Release comparisons:
  B=0 random ~1.2% better, B=2 ~0.2% worse, sequential/batch differences
  under 1%. Not enough benefit to justify extra ownership machinery.
- Cache and retain GStreamer's source pad instead of obtaining/ref-dropping it
  for each direct packet. Eleven alternating comparisons: B=0 random ~0.6%
  slower and B=2 random ~1.3% slower, with negligible throughput benefit.
  Not worth added resource ownership state.
- Coalesce multiple encoded-packet submissions between Dataset coroutine
  yields. Seven alternating comparisons, one decoder worker:

  | Yield after N submitted packets | B=0 random | B=2 random |
  | --- | ---: | ---: |
  | N=1 (current) | 446.2 us | 510.3 us |
  | N=2 | 480.4 us | 545.3 us |
  | N=3 | 525.2 us | 576.0 us |
  | N=4 | 555.2 us | 597.1 us |

  The producer/codec pump needs the per-packet yield; suppressing it entirely
  was previously shown to regress 5–7x. No alternative backpressure path was
  added.

A standalone 10,000-iteration `utils::schedule_on(test_schedule())` plus
`Task::get()` caller-to-executor microbenchmark measured a median **3.45–3.60
us per complete hop** across five runs. That metric includes a blocked caller
and must not be multiplied directly by packet count to infer Dataset latency:
in the real pipeline, per-packet coroutine scheduling and GStreamer decode
overlap. Previous stage profiling found roughly 6–8 submitted packets and
10 us MP4 sample extraction plus 11–13 us decoder reset per random request.

**Decision:** The apparent redundant codec handoff is **not** the primary
remaining bottleneck: a synchronous inline implementation did not materially
reduce CPU or wall time, and did not reduce context switches. Preserve the
current unified codec pump. Future work should compare native decoder/output
materialization under truly matched boundaries before considering changes to
ordering, cancellation, backpressure, or threading. Such changes remain
architectural decisions under the project protocol.

## M2 gap attribution — controlled CPU follow-up, 4 November 2026

All comparisons below use **CPU-only, one decoder worker**, identical MP4
bytes and the same seeded seek indices. Instrumentation was temporary and
was removed from production code and the benchmark harness afterward.

### Version, decoder API and GStreamer transport

To test the previously unverified "newer FFmpeg is slower" hypothesis, the
**identical temporary direct-decoding C++ probe** was compiled with FFmpeg
5/libavcodec 59 and FFmpeg 9/libavcodec 63 (same compiler flags). Eleven
alternating trials measured 64 exact seeks and packed-I420 checksums:

| Direct C++ decoding | libavcodec 59 | libavcodec 63 |
| --- | ---: | ---: |
| B=0 seek, per request | 403.9 us | 403.3 us |
| B=2 seek, per request | 474.9 us | 460.2 us |

All requested decoded I420 checksums matched exactly across both versions;
packet counts were equal (6.406 B=0 / 8.313 B=2 per seek). Therefore the
**FFmpeg decoder version does not cause the MPDS/TorchCodec performance gap**
on this fixture. The C probe always seeks/flushes and does not produce RGB,
so it must **not** be presented as a fully matched Dataset/TorchCodec score.
TorchCodec's C++ implementation uses `avformat_seek_file` and can skip
seeking when advancing within the same GOP. MPDS also reuses decoders, but
the exact cost of each library's seek policy has not been separated.

The optimized Dataset took ~448/510 us per random B=0/B=2 request in the
controlled appsink comparison. The same-version standalone decoder above
took ~403/460 us **without GStreamer, Dataset or RGB conversion**. Thus the
~45–50 us remaining *combined* Dataset/GStreamer/RGB difference has concrete
lower-level controls, but cannot be assigned to a single subsystem.

### Dataset stage timings and scheduling

Temporary stage timers measured ~3,000+ requests per setting. Values are
approximate per-request averages, including the per-packet decoder pump:

| Stage | B=0 random | B=2 random |
| --- | ---: | ---: |
| Decoder packets submitted | 6.09 | 7.84 |
| Decoder resets per request | 0.922 | 0.922 |
| GPAC sample extraction | 9.5 us | 10.5 us |
| Decoder reset | 10.7 us | 13.4 us |
| Index and sync lookup combined | <1 us | <1 us |
| Across `co_await schedule_on` (includes GStreamer decode) | 379 us | 422 us |
| Total instrumented read | 417 us | 465 us |

The ``schedule_on`` span includes **real FFmpeg/GStreamer decoding**, not
just scheduler overhead, so these numbers cannot be interpreted as a
~400 us coroutine penalty. Around two voluntary context switches/request
were observed when entering Dataset via synchronous `.get()` on a serial
executor. A six-run diagnostic that **removed the per-packet yield** caused
random-seek regressions of ~5–7x (B=0 ~448 to ~2924 us, B=2 ~508 to
~2676 us) and worsened startup. The yield provides necessary decoder pump
coordination; the experimental removal was reverted. Replacing the async
backpressure/scheduling contract is therefore **not** an authorized minor
optimization.

### Batch timing boundary and frame reuse

`Dataset::read_batch` and TorchCodec's `getFramesAtIndices` **both sort and
deduplicate** the requested frame indices; TorchCodec copies duplicate
images into its output tensor whereas MPDS can share retained images.
The original MPDS batch metric included first-decoder setup, while
TorchCodec performs substantial initialization in its constructor. With a
**warmed** decoder and 25 repeated batches of the same 64 indices, five
trials gave:

| Warm batch, us/requested frame | MPDS | TorchCodec |
| --- | ---: | ---: |
| B=0 | 92.9 | 80.6 |
| B=2 | 88.7 | 86.3 |

The remaining warm-batch gaps are ~15% B=0 and ~3% B=2, **not** the
~40–45% originally implied by mixing warm and cold lifecycles. Sorted
*unique-frame* scalar requests were ~147/143 us in MPDS versus ~118/116 us
in TorchCodec (B=0/B=2): roughly a 25–30 us differential on these tiny
frames. This is not solely indexing or redundant decoding; CPU cycle
profiles after the preroll fix still attribute most processing to FFmpeg,
with residual GStreamer conversion, buffer and allocation costs. Decode
version, seek strategy, RGB conversion and coroutine handoff together form
the remaining difference; no one component has independently justified a
new public API or codec backend.

### Decision boundary

Keep the existing pre-conversion filtering, direct decoding and simplified
appsink caps. Do **not** remove the necessary packet yield, add parallel
threads, introduce eager plugin loading merely to hide startup or add a
direct-libavcodec implementation. Production output is unchanged by this
investigation. The remaining unverified scope is real-world HD data,
broader codecs and fully matched end-to-end lifecycle/pixel-materialization
comparisons; embedded/GPU testing remains deferred separately.

## Further CPU-only investigation — 4 November 2026

The remaining direct-mode gap was profiled on the real Dataset API, with a
Release build, CPU H.264 and **one decoder worker**. A temporary, read-only
benchmark entry point replayed 6,400 small-frame seeks without encoding.
`perf record` attributed **71.2%** of sampled cycles to `libavcodec.so.63`,
**9.4%** to libc, **6.3%** to GStreamer video, **3.9%** to GStreamer core,
**2.5%** to GLib and **2.1%** to the benchmark executable. `perf stat` showed
~2.08 context switches/read at ~0.99 CPU utilization. The temporary profiling
entry point was removed. Seven alternating diagnostic runs found that the
benchmark's RGB mapping and pixel-copy verification adds only ~1–2% to
random-seek times, so validation overhead does not explain the gap.

**Graph simplification:** The pipeline used a terminal `capsfilter` to enforce
output caps that the existing `appsink` can enforce directly. Using
`gst_app_sink_set_caps` removes one element and one pad link. Nine alternating
one-worker Release comparisons of the old and new graph yielded:

| Dataset operation | Terminal capsfilter | Appsink caps | Improvement |
| --- | ---: | ---: | ---: |
| B=0 random seek | 455.5 us | 448.4 us | 1.6% |
| B=2 random seek | 526.0 us | 509.9 us | 3.0% |
| B=0 random batch | 148.2 us | 137.7 us | 7.1% |
| B=2 random batch | 148.2 us | 131.6 us | 11.2% |
| Subsequent B=2 first read | 3.53 ms | 2.50 ms | 29% |

Steady-sequential times were essentially unchanged. The simplified pipeline
passed all **19/19** configured native tests; the A/B environment toggle
was removed afterwards.

**Cold startup:** Nine fresh-process factory tests measured `gst_init()` at
~4.64 ms and the **first** `gst_element_factory_make("avdec_h264")` at
~21.44 ms, while a second `avdec_h264` factory takes ~0.007 ms. This isolates
the expensive GStreamer FFmpeg plugin load. Preloading would merely move
the cost outside the timed read; no eager initialization was introduced.

**Same-FFmpeg control:** Existing PyAV 19.0.2 in `build/compare-venv` uses
`libavcodec.so.63`, the same decoder major/minor version as this GStreamer
build. With the identical encoded MP4 bytes, 64 exact seek indices, one CPU
worker, and selected-frame RGB24 conversion, warmed PyAV trials yielded
roughly **0.46–0.52 ms B=0** and **0.53–0.61 ms B=2** mean latency depending
on file-backed versus memory-backed I/O and run order. Optimized MPDS is
~0.45 ms B=0 and ~0.51 ms B=2 on this fixture. PyAV's demux, seek, and
materialization timings do not align exactly with the Dataset benchmark, so
this is a diagnostic control, not final parity certification. TorchCodec 0.9
uses **libavcodec.so.59**, a separate source of differences; neither FFmpeg
version nor the Dataset coroutine handoff has been independently established
as the entire cause of its approximately 20% small-frame advantage.

**Decision:** Keep the standard appsink caps simplification and existing
pre-conversion preroll filter. Do not add a custom converter, second decoder
backend, plugin preloader, or extra threads. Changing Dataset/codec scheduling
to eliminate the ~2 context switches per request would affect async
backpressure and needs a separate correctness/performance evaluation under
the engineering protocol. Real-world HD/other-codec and equivalent-lifecycle
benchmarks remain open.

## Implemented CPU direct-mode improvement — 4 November 2026

**Status correction (19 November 2026):** The original converter-input
preroll probe was inadvertently removed by `8b24efa` during encoder
timestamp cleanup. It has been restored with segment-normalized
timestamp comparison and validated alongside independent multi-column
reads. See [CPU decoder follow-up](cpu-decoder-preroll-concurrency-2026-11-19.md).
The historical November 4 benchmark numbers below describe the original
implementation and are not a new 720p measurement.

**Root cause:** TorchCodec v0.9.0's `SingleStreamDecoder` decodes and selects
the requested raw `AVFrame` **before** `CpuDeviceInterface` converts it once
with `sws_scale` into an RGB24 tensor. MPDS's GStreamer graph previously sent
all decoded pre-roll through `videoconvert`, and discarded unwanted RGB frames
only when draining. The decoder must still process earlier reference pictures;
their RGB conversion is unnecessary.

**Fix:** The existing GStreamer backend now installs one standard buffer probe
at the **sink pad of `videoconvert`** in direct decoding mode. The backend
receives the existing output timestamp threshold and atomically exposes its
GstClockTime equivalent to the probe, which drops decoded frames with older
valid PTS **before conversion**. The codec session retains its exact rational
PTS check; the early transport-clock filter is purely an optimization. The
same source and decoder remain in use; no new public API, extra worker threads,
custom converter, alternative codec backend, or queued-mode change was added.

An isolated 12-request 720p sample showed 621 frames reaching the converter,
609 of them preceding their requested timestamps. A candidate GStreamer
segment-start-only clipping reduced this to 196 converter inputs, still with
184 unwanted frames. The pad probe drops all 609 pre-target frames in that
control. Combining the segment change with the probe showed no advantage, so
the additional segment logic was **not retained**.

| CPU-only workload, 1 decoder worker each | Original MPDS | Optimized MPDS | TorchCodec 0.9 |
| --- | ---: | ---: | ---: |
| 64x64 B=0 random seek | 567 us | **455 us** | 375 us |
| 64x64 B=2 random seek | 633 us | **522 us** | 429 us |
| 1280x720 random seek, synthetic v2 Dataset | ~230 ms | **67.2 ms** | 63.8 ms |

The 64x64 MPDS baseline comes from five interleaved baseline/probe-on runs;
the new MPDS/TorchCodec values come from a separate, **matched one-thread**
five-run Release comparison (same MP4 bytes, PTS indices, CPU-only). The
720p experiment used a 96-frame, RGB-source synthetic H.264 MPDS fixture,
64 fixed random seeks, `MemoryFile` input and one worker in each decoder.
The ~5% HD gap is evidence for that fixture only, not broad HD parity.

**Correctness:** 177 frame reads each from 64x64 B=0, 64x64 B=2, and
1280x720 MPDS fixtures, including consecutive, backward, repeated and random
requests, produced **531/531 byte-identical RGB images** versus the original
GStreamer pipeline. The complete configured native CTest suite passed
**19/19** under `G_DEBUG=fatal-criticals`. The temporary environment overrides,
pad counters and HD profiling entry point were removed after the experiment.
TorchCodec's nominal RGB values are *not* byte-identical to GStreamer's:
on three sampled 720p frames, mean absolute difference was ~1.4/255 and
maximum difference 5/255, reflecting distinct color-conversion implementations.

`perf record` on the 720p optimized direct-mode random-seek workload found
**88.2%** of CPU cycles in `libavcodec` and **6.4%** in `libgstvideo`.
The GStreamer `video_orc_convert_I420_ARGB` hotspot dropped to **5.6%** of
cycles, compared with **44.7%** under the segment-only candidate. Both had
zero lost samples. The earlier unoptimized small-frame profile below is
historical and must not be used to describe this final implementation.

**Remaining M2 gaps:** ~20–22% random-seek latency and ~45–48% steady
sequential latency on the 64x64 fixture, significant GStreamer first-decoder
startup, real-world HD/other codecs, and matched PyAV comparison. The HD
profile is now dominated by FFmpeg decoding, so further material improvement
would require first isolating version/decoder differences or making an
explicit architectural decision. Do not add another backend or threaded path
speculatively. Jetson validation remains deferred.

## Earlier profiling — 4 November 2026 (before pre-conversion filtering)

### Linux `perf`: CPU-only, direct-mode random seeks

To exclude encoding and startup from the **steady-state CPU profile**, a
temporary read-only Dataset benchmark reopened the exact encoded MP4 bytes
in `MemoryFile`, fixed `gstreamer:avdec_h264` to **one FFmpeg worker** and
`direct_input=true`, warmed the decoder, and replayed 64 seeded random seek
indices 100 times (6,400 verified reads). The profiling-only benchmark
entry point was removed afterwards. No CUDA/GPU acceleration was used.

On x86/Linux, `perf record -e cycles:u -F 999 -g --call-graph dwarf,8192`
recorded 3,556 B=0 and 3,899 B=2 samples, with **zero lost samples**.
The exclusive CPU-cycle distribution (`perf report --no-children`) was:

| Shared object | B=0 cycles | B=2 cycles |
| --- | ---: | ---: |
| `libavcodec.so.63` | 58.4% | 59.7% |
| `libgstvideo-1.0` | 23.2% | 21.2% |
| `libc` | 7.5% | 8.5% |
| GStreamer core | 3.2% | 3.1% |
| MPDS benchmark executable | 1.9% | 1.8% |

The most prominent identified leaf symbol was
**`video_orc_convert_I420_ARGB`**, at **20.4% B=0 / 18.8% B=2** of sampled
cycles. Call stacks lead from `avdec_h264` through `gst_video_decoder_finish_frame`
to `videoconvert`, confirming that CPU-side I420→RGB materialization is a
substantial component of the direct-mode path. FFmpeg's package is largely
stripped, so `perf` cannot yet attribute individual decode subroutines.

`perf stat` for B=0 measured about 3.28 seconds of CPU time and 12,982
context switches over 6,400 reads (~2.0 switches per request). The
unprofiled read-only latency was ~512 us/seek in that run.

For context, a separate **CPU-only** TorchCodec run used the same encoded MP4
bytes and random indices, `device='cpu'`, `num_ffmpeg_threads=1`, and NHWC
RGB output. A lower sampling rate, `perf record -e cycles:u -F 199`, was
required to avoid dropped samples. Across 150 repetitions, `libavcodec.so.59`
accounted for ~75.0% (B=0) and ~76.3% (B=2) of sampled cycles; `libc` for
~13.5–13.8% and the Python executable for ~5.2–6.5%. Timed seeks were
~371 us (B=0) and ~426 us (B=2). This does **not** prove TorchCodec avoids
color conversion: its FFmpeg version, conversion implementation and Python
runtime differ, and sampled-library percentages are not directly comparable
as absolute CPU times.

**Interpretation:** After fixing excess packet submission, the clearest
remaining optimization candidate is the existing **GStreamer I420→RGB
conversion path**. It accounts for about one-fifth of MPDS CPU cycles in
this small RGB24 fixture. An optimized color-conversion path *might* close
much of the ~40–50% latency gap, but this needs an isolated conversion
experiment with identical RGB results and a matched HD test; do not add a
custom conversion implementation or alternate backend on this evidence.
All M2 parity benchmarks are CPU-only; NVIDIA GPU throughput measurements
remain a separate platform-validation series.

### Direct-mode gap diagnosis (single-thread, current tree)

Temporary opt-in instrumentation in `Dataset::read_impl` and the native
GStreamer backend measured the actual sample count, reset time, decoder
graph creation, and duration of direct `gst_pad_push` calls. The
instrumentation was then **removed**; no behavior/API change was retained.

| Stage | Measurement | Interpretation |
| --- | ---: | --- |
| First graph creation in process | ~26.2 ms | One-time GStreamer/plugin initialization dominates the first read |
| Subsequent decoder graph creation | ~2.7 ms | Per-decoder GStreamer pipeline construction |
| First decoded packet submission | ~0.9 ms initially, ~0.6 ms subsequently | Includes initial caps/decoder negotiation |
| B=0 random seeks, 64 requests | 390 submitted packets; ~30.1 ms in pad push | ~6.1 packets/seek, ~470 us/seek spent in GStreamer direct push |
| B=2 random seeks, 64 requests | 502 submitted packets; ~33.4 ms in pad push | ~7.8 packets/seek, ~522 us/seek spent in GStreamer direct push |
| Decoder resets | Typically ~10–20 us per reset | Not the dominant cost |

The B=0/GOP=12 packet counts are consistent with decoding from preceding
keyframes; the current profile does **not** show the historical ~1,600+ packet
over-submission in 64 random seeks. The earlier TorchCodec packet counts were
collected against a different implementation and are not a current paired
call-count comparison. In this profile, downstream direct pad push (including
decode and pixel conversion) occupies roughly **80%** of random-seek wall
time. It already exceeds TorchCodec's entire per-seek wall time on this tiny
fixture, so avoiding Dataset reset or executor overhead alone cannot close
the gap.

Reversing the benchmark's B-frame order confirmed that the ~27 ms first
graph setup follows whichever decoder runs first; the other first read takes
~3.5 ms. For context, TorchCodec's constructor plus first frame (after Python
imports, same encoded MP4 bytes, 12 trials) took ~0.83–0.87 ms median, so
including constructor time does not eliminate the MPDS startup gap.

For three-run **matched** thread sweeps, direct-mode random seeks were:

| Decoder workers each | B=0 MPDS / TorchCodec | B=2 MPDS / TorchCodec |
| --- | ---: | ---: |
| 1 | 575 / 392 us | 635 / 453 us |
| 2 | 454 / 442 us | 524 / 410 us |
| 4 | 412 / 334 us | 454 / 357 us |

More threads narrow some absolute MPDS latencies but **do not consistently
eliminate the matched-thread gap**. These are 64x64 software-decode figures;
HD workloads need separate validation. No new codec backend, caching layer,
blocking workaround or alternate API is justified solely by these numbers.
Further work should separate `avdec_h264` decode from `videoconvert` and
GStreamer pad traversal with native GStreamer profiling, verify comparable
pixel outputs and FFmpeg versions, and measure realistic HD datasets before
making a production change.

An additional GStreamer 1.28.8 element-latency tracer run (`--smoke`,
`GST_TRACERS='latency(flags=element)'`, `GST_DEBUG='GST_TRACER:7'`) reported
medians of about **30 us** for `videoconvert` (201 observations), **123 us**
for `avdec_h264` (134 observations), and **6.5 us** for `capsfilter` (233
observations). These instrumented element latencies include tracer overhead
and may include downstream timing; **they are not independently additive**
or an isolated conversion microbenchmark. They reinforce the finding that
native GStreamer processing—not Python or MP4 file open—is the focus of the
remaining direct-mode gap. Measuring a true conversion/decode breakdown at
matched RGB output quality is still required before any implementation change.

### Direct vs queued input, temporary benchmark-only switch

The Dataset benchmark's test-helper `MPDS_BENCH_DECODER_FEED` switch does
**not** reach `Dataset::open()`: the real Dataset decoder uses the default
`GStreamerDecoderOptions::direct_input = true`. To compare the two actual
Dataset paths without modifying the public API, temporarily changed that
existing default to `false`, rebuilt the Release benchmark, ran identical
three-run, one-decoder-thread comparisons, and **restored `true` and rebuilt**.
No transport-mode API or production behavior change was retained.

| MPDS workload | Direct | Queued |
| --- | ---: | ---: |
| B=0 random seek | 593 us | 1,462 us |
| B=2 random seek | 648 us | 1,500 us |
| B=0 steady sequential | 92 us | 78 us |
| B=2 steady sequential | 81 us | 70 us |
| B=0 first frame | 26.1 ms | 29.0 ms |
| B=2 first frame | 3.51 ms | 3.76 ms |

The optional per-request instrumentation measured about **2 voluntary
context switches/read** in direct mode versus **24–25** in queued mode;
queued mode also consumed more CPU per random request. Thus the current
direct-input default is supported for random seeking, while queued input
has a modest steady-sequential advantage. Neither mode removes the major
cold-first-frame penalty. These runs were not interleaved, so small
differences should not be overinterpreted. No decoder scheduling change is
justified by this experiment alone.

Rebuilt `mpds_dataset_bench` in **Release** from the current typed VideoDecoder
and Dataset code. `benchmarks/torchcodec_compare.py` ran three trials against
TorchCodec 0.9.0, using identical H.264 MP4 bytes and frame indices. The
**primary comparison configures one FFmpeg decoder thread per library**. Both
request RGB24 output (TorchCodec NHWC, MPDS RGB24 Dataset column), although
materialization and FFmpeg versions still differ. Decoder construction is
excluded, but the first frame can trigger different amounts of delayed
internal initialization in each library.

| Workload | B=0 MPDS | B=0 TorchCodec | B=2 MPDS | B=2 TorchCodec |
| --- | ---: | ---: | ---: | ---: |
| First frame | 26,316 us | 203 us | 3,488 us | 278 us |
| Steady sequential | 92 us | 67 us | 82 us | 58 us |
| Random seek | 575 us | 392 us | 635 us | 453 us |
| Random batch | 167 us | 90 us | 162 us | 94 us |

In this thread-matched configuration, MPDS is slower across the measured
operations. Random seeks are about 1.40–1.47x slower; first-frame latency
includes different delayed initialization costs and must not be interpreted
as a pure decoder throughput ratio. A **separate, non-comparable tuning run**
used four MPDS workers versus one TorchCodec worker and achieved near-parity
random-seek wall time (425 vs 425 us B=0; 486 vs 490 us B=2). That result must
not be used as a fair head-to-head comparison. A two-run profile of the
unequal-thread configuration recorded 20–24 voluntary context switches per
MPDS request versus ~0 for TorchCodec, with process CPU medians of ~726–810 us
versus ~328–414 us; those are diagnostic, not matched-parity numbers.
The historical speculative-packet oversubmission is not yet verified as fixed.

The comparison script and native benchmark now use a **single `--threads`
setting applied to both decoders**, defaulting to one worker. Reproduction:

```sh
build/torchcodec-venv/bin/python benchmarks/torchcodec_compare.py \
  build/bench-release/mpds_dataset_bench --runs 3 --threads 1
```

The table reflects a fresh three-run reproduction after this benchmark
correction. An earlier 1-vs-1-thread run measured 607/405 us (B=0 random)
and 647/446 us (B=2 random), showing ordinary run-to-run variability;
neither should be mistaken for stable cross-machine throughput.

**Next investigation:** profile GStreamer state transitions/first packet
processing, decoder queue depth and decoded-frame counts under the current
code. Do not change thread count, add decoder caches or introduce a new
backpressure path until those measurements justify the complexity. Jetson
remains deferred. The PyAV comparison is still pending (PyAV is not installed
in the tested Python environments).

---

> Historical profile from 28 October 2026. The implementation at the time
> used the subsequently removed `CodecSession` API. These measurements are
> useful as historical performance evidence, not as a description of the
> current typed VideoDecoder/Dataset implementation.

Profiled 28 October 2026 on an Intel i5-12400F (12 logical CPUs). MPDS uses
GStreamer 1.28.8 with its FFmpeg 9.0.2 libavcodec plugin. TorchCodec 0.9.0
uses the system FFmpeg 5 libavcodec in this environment. The measurements
compare complete software-decoding paths, **not the same FFmpeg binary**.

## Reproduction

Build `mpds_dataset_bench` in Release mode. With TorchCodec and its matching
PyTorch wheel installed, run the **single** comparison script:

```sh
build/torchcodec-venv/bin/python benchmarks/torchcodec_compare.py \
  build/bench/mpds_dataset_bench --runs 5 --threads 1 --profile
```

The script exports the exact MP4 files and random indices from the MPDS
benchmark, uses those same bytes in TorchCodec, and reports per-request wall
time, process CPU time, and voluntary context switches. The historical
fixture compared different output formats; the current RGB24 fixture and
thread-matched procedure are documented above. Decoder object construction
is excluded, but timing boundaries differ for internal codec initialization.

## Matched benchmark (five runs)

64x64 H.264 at 25 fps, 96 frames, GOP length 12, 64 random requests per run.
Values below are microseconds per requested frame, median over five runs:

| Workload | MPDS Dataset | TorchCodec (one FFmpeg thread) |
| --- | ---: | ---: |
| B=0 sequential | 65.3 | 67.4 |
| B=0 random | 1734.7 | 368.0 |
| B=0 random batch | 91.4 | 86.0 |
| B=2 sequential | 45.3 | 52.6 |
| B=2 random | 1767.2 | 402.5 |
| B=2 random batch | 65.8 | 81.5 |

Across 320 random requests per B-frame configuration, per-request profiling
showed the following medians and average context-switch counts:

| B=2 random | MPDS (auto FFmpeg threads) | TorchCodec (one thread) |
| --- | ---: | ---: |
| Wall-time p50 | 2284 us | 367 us |
| Process CPU-time p50 | 3654 us | 367 us |
| Voluntary context switches per read (mean) | 109 | ~0 |

This process-wide CPU counter includes GStreamer streaming and FFmpeg decoder
workers. The profile itself adds measurement overhead; do not substitute these
numbers for uninstrumented end-to-end latency.

## Decoder-call counts: the principal finding

We temporarily intercepted `avcodec_send_packet`, `avcodec_receive_frame`, and
`avcodec_flush_buffers` through an external, **non-shipping** shared-library
probe. For the same 64 random requests:

| Video | MPDS submitted packets | TorchCodec submitted packets | MPDS produced frames | TorchCodec produced frames |
| --- | ---: | ---: | ---: | ---: |
| B=0 | 1622 | 401 | 1267 | 401 |
| B=2 | 1666 | 518 | 1261 | 401 |

MPDS includes 20 ms for already-queued decoder work to finish after the last
query; TorchCodec is synchronous. The immediate MPDS counts were already 1614
and 1660 packets, respectively. Thus the additional post-query work is small
relative to the excess. TorchCodec B=2 also made 60 decoder flush calls, so
its advantage is **not** simply fewer seeks.

For a control experiment, the MPDS GStreamer decoder was restricted to **one**
FFmpeg worker. Its B=2 counts were still 1310 submitted packets and 1236
decoded frames, with ~1820 us process CPU-time p50 and ~27 voluntary context
switches per read. Reducing threads substantially reduced CPU and scheduling
overhead without eliminating over-decoding. The one-thread override was not
retained as a default.

### Why this happens

In `Dataset::read_impl`, the loop drains available outputs then immediately
submits the next MP4 packet whenever no target frame is ready. With an
asynchronous GStreamer pipeline, the absence of output at this instant does
**not** mean the decoder needs another input packet. Consequently Dataset can
enqueue many packets beyond the target's dependencies. The decoder then
processes speculative data, consuming CPU and causing contention across seeks.

TorchCodec v0.9.0's `SingleStreamDecoder::decodeAVFrame()` is synchronous: it
tries `receiveFrame` first, and calls `sendPacket` when `receiveFrame` returns
`EAGAIN`. This naturally limits work to frames necessary for the target.

GStreamer pad probes corroborate that the extra time is upstream of appsink:
for B=2 random requests the first output after reset spent approximately
954 us between submission and decoder input, 732 us from decoder input to
output, and 77 us between reaching appsink and application drain. These are
**instrumented per-buffer intervals**, not independently additive components
of the total Dataset read latency.

## Conclusions and next checks

1. **Primary confirmed inefficiency:** excessive speculative packet feeding
   and decoding relative to TorchCodec on the same random requests.
2. **Amplifier:** GStreamer auto decoder threading raises process CPU use and
   context switching. Configuring four frame-decoder workers improved small
   benchmarks but caused an independent-fixture correctness failure; no
   threading override is accepted without full validation.
3. **Other measured cost:** resetting the retained GStreamer graph through
   NULL/PLAYING takes around 0.5 ms; it remains relevant but is not the only
   bottleneck.
4. **Low-ROI optimization:** parser, conversion, and appsink-to-application
   delivery are small compared with the input backlog and decoder delay.

Next experiment: design an asynchronous, target-aware feeding strategy that
increases input only when needed for decoder progress, while proving correct
B-frame reordering and delayed output. A fixed `appsrc` queue cap of 4 or 16
buffers already regressed random-read performance. Avoid committing to a new
decoder backend or to higher GStreamer thread priority before testing a
correct receive-driven coordination policy. The existing `CodecSession`
boundary must continue owning codec behavior; Dataset owns MP4 seeking.

## Quick causal check: packet pacing

A temporary diagnostic inserted a configurable pause **after each compressed
packet submission** in `Dataset::read_impl`. The same encoded B=2 workload
and random queries were benchmarked three times for each setting, with a
per-read count of Dataset-side packet submissions. None of this diagnostic
code was retained.

| Requested delay | Mean packets per random read | Median random-read time |
| --- | ---: | ---: |
| 0 us | 37.3 | 1807 us |
| `std::this_thread::yield()` | 37.3 | 1796 us |
| 10 us sleep | 21.6 | 2022 us |
| 50 us sleep | 17.0 | 2327 us |
| 100 us sleep | 16.8 | 3146 us |

The pause **causally reduces speculative submissions**: a 50-us requested
sleep cuts the packet count by approximately 54%. But it **increases**
end-to-end latency. These requested sleeps are not guarantees of actual
sleep duration, and the diagnostic logging adds overhead relative to the
regular benchmark.

This validates that MPDS submits packets before asynchronous decoding catches
up. It **does not establish** that eliminating those submissions, by itself,
would recover TorchCodec's latency: naïve pacing starves necessary decoder
input. A future experiment must provide asynchronous input-demand feedback
and check both packet counts and elapsed time without sleeping arbitrarily.

## Input-consumption feedback experiment

A second temporary experiment exposed a backend-neutral `input_ready()` check
and installed GStreamer pad probes to signal when a submitted access unit
reached either the `appsrc` source pad or the `avdec_h264` sink pad. Dataset
would await a codec activity notification rather than submit while the
configured number of access units were outstanding. This tested actual
streaming-thread progress, instead of using timers or arbitrary sleeps.

For the same B=2 Release benchmark, three-run medians (µs/random read):

| Outstanding input window | Appsrc source feedback | Decoder sink feedback |
| --- | ---: | ---: |
| Unbounded (baseline) | 1777 | 1777 |
| 1 | 2045 | 2096 |
| 2 | 2019 | 2060 |
| 4 | 2240 | 2002 |
| 8 | 1977 | 1981 |
| 16 | 1914 | 1920 |

The tests passed with window size 1, including H.264 B-frame decoding and
the Dataset benchmark smoke test, but both feedback locations consistently
regressed end-to-end random seek. Sequential and batched reads were largely
unchanged. These methods identify when GStreamer has **taken or passed a
packet downstream**, not when FFmpeg's decoder needs another packet (`EAGAIN`).
Waking Dataset on every consumed packet also adds scheduling overhead.

**Decision:** discard both feedback implementations and the new virtual
method; keep the original code and unrestricted stream feeding. Meaningful
input demand must instead be established at the decoder's actual consumption
boundary or from a target-aware decoding policy with safe B-frame lookahead.
Do not infer demand from GStreamer pad-level consumption alone.

## Hardware `perf` profiling (29 October 2026)

Kernel profiling became available with `kernel.perf_event_paranoid=1`.
`perf` 6.1.176 was unpacked **locally** into `build/perf-tools/` without changing
the system installation. Temporary CPU profiling drivers and the sampled
`perf.data` files are under that ignored build directory. No production code
was modified by this investigation.

The two drivers read the **same exported MP4 bytes** and exact same random
frame indices used by `benchmarks/torchcodec_compare.py`. Each performs 64
random Dataset / TorchCodec reads per iteration; repeated iterations provide
enough samples. MPDS uses its normal `Dataset`, `MP4Container`, `CodecSession`
and GStreamer pipeline. The TorchCodec driver uses `VideoDecoder` with
`seek_mode="exact"` and `num_ffmpeg_threads=1`. Dataset output size and a
lossy-tolerant luma marker, and TorchCodec timestamps, were checked.

### CPU sampling

`perf record -e cycles:u -F 499 --call-graph dwarf,8192` collected 9,181
samples for the B=2 MPDS run (2,688 reads), and about 2,159 for TorchCodec
(5,760 reads), with no lost samples reported. The profile is **CPU cycles**,
not elapsed-time attribution; TorchCodec's profile also includes Python
import/initialization. The decoder versions also differ (FFmpeg 9 in MPDS
versus system FFmpeg 5 in TorchCodec).

| CPU-cycle samples by module | MPDS B=0 | MPDS B=2 | TorchCodec B=0 | TorchCodec B=2 |
| --- | ---: | ---: | ---: | ---: |
| libavcodec | 16.9% | 18.5% | 42.9% | 50.7% |
| libc | 35.8% | 35.9% | 10.7% | 11.9% |
| GStreamer core | 20.1% | 19.0% | — | — |
| GObject + GLib | 15.0% | 14.3% | — | — |
| Python interpreter | — | — | 35.9% | 27.0% |

MPDS's largest exclusive hotspots include `strcmp`, `malloc`, `free`,
`gst_value_intersect`, `gst_value_compare_string`, and GObject value/type
handling. The sampled call chains show these operations under
`gst_caps_intersect_full`, `gst_pad_peer_query_caps`,
`gst_h264_parse_update_src_caps`, `gst_ffmpegviddec_handle_frame`, and
`gst_app_src_negotiate`. This implicates **caps negotiation and pipeline
coordination**, not only H.264 frame computation. It does not by itself
identify the exact number of renegotiations per seek.

### Performance counters (B=2, 2,048 random requests per process)

`perf stat -r 2 -e task-clock,cycles,instructions,context-switches,cpu-migrations`
reported:

| Measurement | MPDS | TorchCodec |
| --- | ---: | ---: |
| Wall time | 4.14 s | 2.50 s |
| Process task-clock | 7.19 s | 2.47 s |
| Hardware CPU cycles | 27.67 billion | 9.82 billion |
| Voluntary + involuntary context switches | 218,466 | 58 |

These are **whole-process counters** including setup and destruction; the
TorchCodec numbers include Python imports, so they should not be treated as
per-read steady-state ratios. They are consistent with earlier per-request
measurements of substantial MPDS thread scheduling and CPU overhead.

### Controlled pipeline ablation (B=2, 1,024 reads per run)

Three-run `perf stat` measurements on a temporary, independent C++ driver.
The original Dataset and codec implementations were unchanged. The H.264
decoder naturally produces the expected 8-bit I420 output for **this**
fixture; none of the following variants was adopted as a general-purpose
decoder default.

| GStreamer processing chain | Wall time per read | Instructions per 1,024 reads |
| --- | ---: | ---: |
| `h264parse → avdec_h264 → videoconvert → I420 capsfilter` | 2,000 µs | 20.91 billion |
| `h264parse → avdec_h264 → I420 capsfilter` | **1,431 µs** | **14.16 billion** |
| `h264parse → avdec_h264 → videoconvert` | 2,522 µs | 27.55 billion |
| `h264parse → avdec_h264` | 1,405 µs | 14.11 billion |

Omitting `videoconvert` while retaining the enforced I420 output improved
end-to-end random-read latency **28%**, despite no changes to Dataset packet
feeding or GStreamer reset. This establishes that redundant format-conversion
insertion and its negotiation overhead have a substantial causal cost.

An additional control omitted `videoconvert` and limited `avdec_h264` to one
worker: **1,364 µs/read**, 6.24 billion CPU cycles and 28,570 context
switches per 1,024 reads, compared with 1,431 µs/read, 11.50 billion cycles
and 110,154 switches with automatic decoder threading. Threading affects CPU
and scheduling markedly, but little of the remaining wall-clock latency.

**Revised conclusion:** surplus packet submissions are real but have not been
proven to cause the main latency gap. Native CPU sampling points to GStreamer
caps/value negotiation and allocation, and ablation confirms an unnecessary
`videoconvert` stage is costly for these I420 fixtures. Even without that
stage and with one decoder worker, ~1.36 ms/read remains; examine reset and
first-frame startup on the critical path next, rather than assume backpressure
will fix it. Removing conversion globally would be incorrect for codecs or
pixel formats where conversion is necessary.

## Reset-to-first-output and minimal GStreamer graph (29 October 2026)

Temporary pad probes during Dataset random reads measured the initial
`PLAYING → NULL → PLAYING` reset and first packet/frame transitions. The
`set_state(NULL)` call took approximately 0.1–0.4 ms, the subsequent
`set_state(PLAYING)` call around 0.04–0.07 ms; first packet submission to
the `appsrc` output pad around 0.3 ms, and first submission to the decoder
sink around 0.9–1.0 ms. Decoder output can be reordered relative to the
first input packet, so those intervals do not represent per-packet compute
time. All diagnostic hooks were removed after the experiment.

Two reset shortcuts were tested and **rejected**:

- Resetting only to `READY` (instead of `NULL`) caused a missing requested
  frame in the Dataset benchmark. The existing reset semantics are necessary
  until a correct alternative is demonstrated.
- Skipping baseline source-caps installation in `rewind` passed the smoke
  test, but five-run Release median individual-random latency was unchanged:
  B=0 1702→1691 µs; B=2 1725→1730 µs.

The benchmark's original GStreamer decoder graph contains
`appsrc → h264parse → avdec_h264 → videoconvert → I420 capsfilter → appsink`.
An independent, temporary Dataset driver then tested whether the container's
AVC-aligned access units and codec extradata allow the decoder to be fed
without `h264parse`. The following graphs all passed 64×64 H.264 B=2
random-frame checks (96 frames, GOP 12), with decoded output size and luma
marker verification:

| Intermediate GStreamer elements | Wall time/read | CPU instructions per 1,024 reads |
| --- | ---: | ---: |
| `h264parse → avdec_h264 → videoconvert → I420 capsfilter` | 2002 µs | 20.88 billion |
| `h264parse → avdec_h264 → I420 capsfilter` | 1420 µs | 14.13 billion |
| `avdec_h264 → I420 capsfilter` | **1347 µs** | **13.23 billion** |
| `avdec_h264` (no output filter) | **1336 µs** | **13.13 billion** |

Results are three-run `perf stat` means and compare the **same MP4 and
random indices** with the same Dataset API. This demonstrates that the
existing input bitstream can be fed directly to `avdec_h264` for the tested
file; it does **not** establish that parsers or converters can be omitted for
other codecs, raw NAL formats, or hardware decoders. An output capsfilter
remains useful when the output pixel format must be guaranteed.

Encoder-side evaluation also removed `h264parse`, using
`appsrc → x264enc → AVC/AU capsfilter → appsink`. The smoke and full
Dataset encoding/decoding benchmarks passed. FFprobe verified H.264 Main,
YUV420P, B=2, and 42 bytes of extradata in the produced MP4. Encoding
throughput did not improve materially. This is a potential simplification
for the specific x264 AVC case, but encoder bitstream requirements must be
validated before broad adoption.

**Architecture:** Even the minimal graph retains GStreamer input/output
delivery (`appsrc`, `appsink`), pad negotiation, events, and state handling.
Using `GstBin` instead of `GstPipeline`, or linking standalone elements
manually, does not make those requirements disappear and introduces lifecycle
work. Avoid replacing the codec backend merely to remove a container object;
prefer eliminating proven-unnecessary processing elements first.

## Retained benchmark configuration: minimal AVC decoder (29 October 2026)

Based on the native `perf` sampling and controlled graph ablations above,
`benchmarks/dataset_bench.cpp` now uses the **codec-specific** graph
`appsrc → avdec_h264 → I420 capsfilter → appsink` for the MP4 AVC test
streams. This is a configuration change in the public Dataset benchmark, not
a generic change to `GStreamerCodecBackend`. Other codec or bitstream
configurations retain control over required parsers and converters.

`tests/codecs_test/av_gstreamer/codec_test.cpp` now runs a separate minimal AVC configuration
through both the MP4 decoder bridge and Dataset reads. Its coverage includes
0/2 B-frames, negative initial DTS, nonzero frame origins, independently
seeking H.264 tracks with mismatched GOP boundaries, and the existing AVC
MP4 fixture. This catches incorrect shortcut assumptions without changing
the general decoding pipeline used by other tests.

Five-run Release comparison using the existing **single**
`benchmarks/torchcodec_compare.py` script, same MP4 bytes and exact random
indices, with TorchCodec 0.9.0 configured for one FFmpeg worker:

| Workload | MPDS original (µs/frame) | MPDS minimal AVC (µs/frame) | TorchCodec (µs/frame) |
| --- | ---: | ---: | ---: |
| B=0 sequential | 64.3 | **55.9** | 67.2 |
| B=0 random | 1740.8 | **1106.3** | 374.4 |
| B=0 random batch | 91.1 | **87.5** | 83.9 |
| B=2 sequential | 45.1 | **43.2** | 53.2 |
| B=2 random | 1785.2 | **1122.4** | 395.9 |
| B=2 random batch | 67.9 | **62.4** | 82.3 |

Original figures come from a preceding three-run comparison; optimized
figures from five runs. The gain is approximately **36–37%** on individual
random reads, reducing the B=2 TorchCodec gap from ~4.5× to **2.84×**.
Both decoders remain competitive on sequential and batched workloads.

Validation: all 14 Debug CTest targets passed and the three selected
ASan/UBSan targets passed with leak detection disabled. The remaining
~1.12 ms B=2 random-read latency is not yet attributable to one operation;
continue profiling the reset/first-output and GStreamer scheduling paths,
rather than changing packet feed logic without critical-path evidence.

## Profile-driven decoder-thread configuration (29 October 2026)

After minimizing the AVC graph, profiling the **first frame after reset**
showed that decoder worker count is a major driver of startup latency.
`strace -f -c -e clone3` found **2,163 thread-creation syscalls** for the
default automatic-threading full Dataset benchmark, **373 with two workers**,
and **731 with four workers**. The GStreamer streaming task alone does not
account for these differences; a shared GStreamer task pool failed to reduce
the `clone3` count at all (2,163 with or without the pool).

With the minimal AVC graph, 159 instrumented reset-to-first-output events
showed these medians (microseconds; first packet and output are not
necessarily the same presentation frame due to reordering):

| Reset/first-output stage | Auto FFmpeg threads | 4 threads |
| --- | ---: | ---: |
| `set_state(NULL)` + wait | 423 | 209 |
| Restart to `PLAYING` | 25 | 23 |
| First packet submission to decoder input | 324 | 113 |
| First packet submission to first Dataset drain | 821 | 404 |

These are temporary, instrumented measurements; the probes were removed.
An attempted *flushing seek* with an `appsrc` seek-data callback reduced
reset time from hundreds of microseconds to tens, but shifted the delay to
input delivery. Five-run medians changed B=2 random reads from 1304 to
1298 microseconds (no useful improvement). No seek/reset changes were retained.

The existing `benchmarks/dataset_bench.cpp` now sets `avdec_h264.max-threads`
to **4** for the synthetic MP4 AVC benchmark. This is a **benchmark fixture
configuration only**, not a global codec default: the best count depends on
CPU topology, resolution, simultaneous tracks and power constraints.
`MPDS_BENCH_DECODER_THREADS=0` selects FFmpeg automatic threading; the
environment variable can override the profiled count on an embedded target.

Seven paired, uncontended Release runs of the identical Dataset workload:

| Workload | Auto threading (µs/frame) | 4 workers (µs/frame) | Improvement |
| --- | ---: | ---: | ---: |
| H.264 B=0 random | 1098.5 | 710.3 | 35.3% |
| H.264 B=2 random | 1124.8 | 721.7 | 35.8% |
| H.264 B=2 sequential | 44.6 | 26.4 | 40.8% |
| H.264 B=2 random batch | 62.7 | 44.5 | 29.1% |
| Mixed H.264+JSON B=2 random | 1127.3 | 722.8 | 35.9% |

For the original comparison with TorchCodec using **one** FFmpeg worker,
seven runs gave MPDS B=2 random **716.6 µs** and TorchCodec **394.2 µs**
(1.82×). Comparisons with TorchCodec at four workers should be made separately:
with other stress jobs sharing the CPU, five runs gave MPDS B=2 random 854.7
µs and TorchCodec 394.6 µs. Do not treat that contended run as the final
uncontended ratio.

The **uncontended, matched-thread** final comparison is reproducible with:

```sh
build/torchcodec-venv/bin/python benchmarks/torchcodec_compare.py \
    build/bench/mpds_dataset_bench --runs 5 --threads 4
```

| Workload | MPDS 4 workers (µs/frame) | TorchCodec 4 workers (µs/frame) |
| --- | ---: | ---: |
| B=0 sequential | 41.1 | 28.0 |
| B=0 random | 721.9 | 291.4 |
| B=0 random batch | 55.6 | 53.5 |
| B=2 sequential | 27.9 | 25.3 |
| B=2 random | **723.6** | **325.3** |
| B=2 random batch | **43.4** | **56.3** |

At matched worker counts, the isolated B=2 random-read gap is **2.22×**.
This compares different FFmpeg versions and output formats (MPDS I420,
TorchCodec RGB), so it remains an end-to-end implementation comparison,
not a controlled comparison of identical underlying codec libraries.

Correctness: the optimized four-worker configuration passed the independent
MP4 fixture, B-frame and offset-origin Dataset reads, mismatched-GOP
two-track seeks, and 50 consecutive GStreamer test-suite runs. Three
ASan/UBSan targets passed. The general decoder pipeline remains unmodified,
and the default outside the benchmark does not force four workers.

### Non-P0: hardware decoder/context reuse on Jetson Orin

**Feasibility: plausible, but platform-specific and not yet benchmarked on
Jetson.** It is important to distinguish hardware *device context reuse*
from hardware *decoder object reuse*. TorchCodec v0.9.0 implements both:

1. `CudaDeviceInterface.cpp` caches FFmpeg `AVHWDeviceContext` references per
   GPU across decoder instances (`getHardwareDeviceContext`), and attaches a
   reference to each new codec context before `avcodec_open2`. Newer FFmpeg
   versions can use an existing current CUDA context rather than creating one.
2. `BetaCudaDeviceInterface.cpp` and `NVDECCache.{h,cpp}` cache complete
   `CUvideodecoder` NVDEC handles across stream instances, keyed by codec,
   coded size, chroma format, bit depth, and decode-surface count. The local
   v0.9.0 source has a default maximum of 20 cached decoders per GPU. Reuse
   calls `flush()` and unmaps outstanding frames before returning a decoder
   to the cache. The CUDA context and decoder-handle caches solve different
   problems.

On **Jetson Orin**, NVIDIA's documented `nvv4l2decoder` GStreamer element
uses the V4L2/NVMM hardware decode path. It is **not** interchangeable with
TorchCodec's FFmpeg/CUDA `AVHWDeviceContext` or desktop CUVID decoder handle.
GStreamer's allocator, buffer pools, memory features and hardware-decoder
state must be handled through the element/plugin's supported API. The local
x86_64 workstation has the generic `nvh264dec` plugin but not Jetson's
`nvv4l2decoder`, so it cannot validate Orin-specific lifecycle or latency.
For GStreamer CUDA-aware elements, **device-context sharing is already
supported** via the GStreamer `GstContext` mechanism: a `GstCudaContext`
can be wrapped or created once and propagated using
`gst_context_new_cuda_context()` and `gst_element_set_context()`. This is
the low-code equivalent of sharing a CUDA device context on compatible
elements, but it does **not** guarantee reuse of an NVDEC decoder instance,
nor that Jetson's V4L2 plugin will consume a CUDA `GstContext`.

The existing `CodecSession` already persists across random reads, retaining
the GStreamer graph. But the `NULL → PLAYING` reset may release hardware
decoder resources even though element objects survive. Verify this **on the
target** by profiling hardware decoder init/teardown, V4L2 ioctls, allocation
and time to first output. Do not infer retained hardware state from graph
identity alone. In-place flushing seeks might retain hardware handles, but
the earlier simplistic flushing seek did not improve software random reads;
a genuinely correct hardware-aware seek needs proper source repositioning,
segment/discontinuity delivery, and B-frame/DPB reset semantics.

The current frame output is another boundary: GStreamer `appsink` samples
are mapped and copied into `MediaBuffer::Bytes`, a CPU-owned vector. `Buffer`
already supports an opaque device-tagged, reference-counted allocation, but
the AV `MediaBuffer` contract does **not** yet transport such an allocation,
the output frame's planes/strides, or synchronization and ownership metadata.
Using NVMM/CUDA decoding with this path may incur device-to-host copies or
fail to map the memory. Before promising zero-copy tensors, review **AV-level**
output types and lifetime contracts; do not introduce GStreamer or NVMM
details into `Dataset`. Do not blindly remove parsing or disable the decoded
picture buffer: NVIDIA documents `disable-dpb` only for streams **without**
B-frames.

**Suggested priority and bounded investigation:**

1. **P2 measurement:** On a Jetson Orin, benchmark `nvv4l2decoder` on Dataset
   reads with separate initialization, reset, first-output, sequential,
   random and batch costs; record codec/format, CPU vs NVMM output, memory
   transfers, power, and multitrack concurrency. Confirm whether each reset
   tears down the V4L2/NVDEC session. Compare against a persistent session
   with a supported flushing seek only if correctness can be established.
2. **P2 design choice:** If retaining an active hardware session is safe and
   significantly faster, prefer that to a new cache. If hardware teardown
   remains necessary but recreation dominates time, investigate a bounded,
   per-device pool **only through supported plugin/element lifecycles**,
   keyed by codec, dimensions, chroma/bit depth and surface configuration.
   Explicitly bound idle GPU memory, support eviction, driver reset and EOS,
   and never reuse a decoder while an output surface is still owned by a
   caller. Avoid a generic cache abstraction without a measured need.
3. **Separate zero-copy evaluation:** If the goal is CUDA/Jetson tensor
   throughput, benchmark CPU copies versus NVMM-backed output before
   changing the AV frame interface. This may have higher ROI than cross-stream
   decoder caching for long-lived Dataset sessions.

**Decision:** Do not implement hardware caches now. The current hardware
context/decoder semantics depend on the Jetson plugin and cannot be validated
on the workstation. Do not alter `CodecSession` or `Dataset` for speculative
hardware requirements. Revisit after profiling on Jetson establishes the
dominant hardware-specific costs and a clean AV-layer contract.

## Confirmed worker-recreation root cause and fix (29 October 2026)

After adding the direct-input decoder path, the full Dataset benchmark still
showed 53 process-wide `clone3` calls versus 731 with four workers and the
original queued-input graph. **Whole-benchmark counts include encoder
initialization and multiple decoder sessions, not only seeks.** A trace
using the exported B=2 MP4 and exactly the same 64 random indices marked
each read sequence using `strace -f -tt -e clone,clone3,write`.

Before this fix, four-worker FFmpeg decoding created around 162–165 threads
during *each* 64-read sequence even when `appsrc` had been eliminated. An
FFmpeg interposer observed **one `avcodec_open2()` call but ~120
`avcodec_flush_buffers()` calls** for 64 reads: the decoder was not being
reopened, but redundant CAPS renegotiation on every flush caused its
threaded decoding state to be reinitialized.

The codec-layer fix retains the last `sync_caps` and sends a new CAPS event
only when codec parameters actually differ (`gst_caps_is_equal`). On an
ordinary seek the direct path sends flushing events and a new segment,
without re-emitting identical CAPS or stream-start. The queued `appsrc`
mode remains unchanged for pipelines that require it.

| Isolated four-worker H.264 B=2 run | Thread creations during 64 random reads |
| --- | ---: |
| Previous queued-input path | 165, 163, 163 in three runs |
| Previous direct-input path, redundant CAPS | 165, 162, 162 |
| **Fixed direct-input path, first pass in a new decoder session** | **4 initial workers** |
| **Fixed direct-input path, second 64-read pass in same session** | **0** |
| TorchCodec, four FFmpeg workers after construction | 0 |

Thus the fixed path achieves **zero new threads per seek after decoder
initialization** while retaining four-way decoding. One-worker decoding also
avoided repeated thread creation, but in paired Release runs was ~49% slower
on B=2 random reads and ~87% slower on B=2 random batches than four workers.

A regression test now alternates a **single direct-input decoder** between
two AVC streams with different codec extradata (with and without B-frames),
flushing and reconfiguring between streams. It validates frame counts,
presentation times, buffer sizes, and pixel markers to ensure necessary
CAPS renegotiation is not suppressed. Full Debug: **14/14**; selected
ASan/UBSan: **3/3**; repeated GStreamer tests: **100/100**. The reconfiguration
test also checks empty EOS after reset, without stale output.

Final uncontended Release comparison with 7 runs and **four FFmpeg workers
for both implementations** (`--threads 4` in the current script):

| B-frame mode/workload | Fixed MPDS Dataset | TorchCodec |
| --- | ---: | ---: |
| B=0 sequential | 41.6 µs/frame | 40.2 µs/frame |
| B=0 random | 340.6 µs/read | 382.7 µs/read |
| B=0 random batch | 58.3 µs/frame | 68.5 µs/frame |
| B=2 sequential | 29.9 µs/frame | 36.7 µs/frame |
| B=2 random | **343.7 µs/read** | **412.5 µs/read** |
| B=2 random batch | 42.6 µs/frame | 83.2 µs/frame |

TorchCodec also creates worker threads when initializing a new decoder,
but not on measured seeks. The fixed MPDS path now behaves equivalently:
four workers are initialized on first decoder use and reused. Decoder
construction remains excluded from the paired benchmark's steady-state
latency; output format differs (MPDS I420 vs TorchCodec RGB).

A later clean seven-run comparison, with no concurrent validation workload,
measured MPDS B=2 individual random reads at **275.7 µs** versus TorchCodec
**325.4 µs** (four workers each). B=2 batch reads were 40.6 µs/frame for
MPDS versus 56.6 µs/frame for TorchCodec. Exact latencies fluctuate with
CPU load; repeat comparisons under matched conditions before drawing
conclusions from modest differences.

**Correction (6 November 2026):** the benchmark's `MPDS_BENCH_DECODER_FEED`
switch selected `GStreamerPipeline::input_mode`, but `DatasetFixture` did not
copy that setting into `GStreamerDecoderOptions::direct_input`. Dataset reads
therefore used the default direct path even when the benchmark label said
`queued`. The earlier paired figures in this section are not valid direct vs
queued comparisons. The fixture now propagates the mode, and the comparison
below was rerun through the real Dataset open/read path.

## Appsrc-only decoder experiment (6 November 2026)

With the corrected fixture, the default appsrc configuration
(`block=false`) measured one-worker random reads at **420.5 / 484.8 µs**
(direct, B=0 / B=2) versus **1,062.1 / 1,047.9 µs** (appsrc). This reproduces
the large random-seek gap when appsrc is allowed to queue input without
backpressure.

A temporary appsrc configuration using `block=true, max-buffers=2` reduced
the one-worker appsrc medians to **498.1 / 545.9 µs**. Direct measured
**428.7 / 516.5 µs** in the same interleaved three-run comparison. With four
decoder workers, direct measured **283.1 / 291.5 µs** and bounded appsrc
**349.8 / 344.1 µs**. Thus bounded appsrc retains a **6–24%** random-read
penalty, depending on B-frames and worker count, rather than the 2.2–2.5x
penalty of the unbounded queue. Sequential and batch reads were near parity;
appsrc was slightly faster on sequential reads in these runs.

Queue limits of one, two and four buffers were tested; two was best for this
workload. Process-wide per-request profiling found median voluntary context
switches of **8** for unbounded appsrc, **14** for bounded appsrc, and **2**
for direct input (128 profiled random requests per mode). Median process CPU
time was about **916 µs** for unbounded appsrc, **524 µs** for bounded
appsrc, and **430 µs** for direct input. Backpressure therefore improves
random-read latency and CPU cost despite adding producer blocking/wakeups;
it does not remove appsrc's separate streaming-task handoff.

The same bounded-appsrc build was exercised with the host NVDEC pipeline at
720p. Random reads measured **23.0 vs 26.1 ms** (direct vs appsrc) for the
x264-produced file and **22.3 vs 26.5 ms** for the NVENC-produced file; batch
read differences were much smaller. The full GStreamer integration suite
passed with the bounded configuration, including the now-genuine queued
Dataset path. These hardware results are from the local NVIDIA host, not
Jetson validation.

The queue tuning was experimental and was not retained in the backend. It
does not eliminate the direct path's advantage on random reads, and the
`max-buffers` property has not been established as part of the project's
minimum GStreamer compatibility contract. **Conclusion:** appsrc is viable
and correct, but it is not a drop-in performance replacement for direct
input. Keep direct input for random-access workloads; do not refactor away
its small synchronous-feed mechanism on the basis of the default queued
implementation. Reassess only if accepting the remaining 6–24% trade-off is
more valuable than retaining the direct path.

## Direct decoder submission without the MPDS command pump (6 November 2026)

The native GStreamer direct decoder now submits compressed packets from
`VideoDecoder::decode()` using synchronous `gst_pad_push()` instead of queuing
them for the MPDS codec coroutine. `try_receive()` pulls directly from
appsink, and `wait_for_output()` awaits the backend activity event. The MP4
reader skips its per-packet executor yield when no dispatch work is queued.
The existing pump remains as an **on-demand lifecycle barrier** for flush or
ordered reconfiguration, and continues to serve queued GStreamer input and
encoders. The normal direct random-read path does not use it.

A test holds the codec executor blocked while submitting a B-frame stream;
direct input reports zero queued packets, while queued input reports the full
pending count. The GStreamer integration test and full native CTest suite
(19/19) passed, including independent FFmpeg picture comparisons.

Matched seven-round alternating A/B on one Release binary, with a temporary
benchmark-only switch forcing the original pump path (removed afterward),
measured one-worker B=0/B=2 random seeks at **420.5 / 482.1 µs** (pump) vs
**413.5 / 474.6 µs** (direct), and four-worker seeks at **298.7 / 293.4 µs**
(pump) vs **292.0 / 298.2 µs** (direct). Changes are small: this is a
complexity/scheduling simplification, **not** a demonstrated major speedup.
Decoder reset, B-frame correctness and multistream behavior remain acceptance
gates for any subsequent removal of the remaining flush/reconfiguration pump.

## Root cause of the appsrc random-read regression (6 November 2026)

**Located:** unbounded asynchronous packet *overfeeding* during seeks, not
the MPDS codec command queue. The MP4 reader checks `try_receive()` and, if
no target frame is available yet, immediately submits another access unit.
With `appsrc block=false`, `gst_app_src_push_buffer()` returns before the
GStreamer streaming task decodes that unit. The reader can therefore submit
the rest of a GOP or even all 96 remaining samples before the target frame
becomes visible. `gst_pad_push()` inherently paces these submissions by
executing downstream work synchronously. Configuring `appsrc` with
`block=true, max-buffers=2` supplies a similar pacing mechanism.

An experiment temporarily bypassed `Codec::commands_` and its pump **for
appsrc decoder packet submission and normal output retrieval**, retaining
the pump only on flush/reconfigure, as for the existing direct decoder. The
normal production code was restored after profiling; the experiment did
not introduce an additional permanent execution mode.

Six alternating runs of the same one-worker, Release Dataset workload
(64 random reads per B-frame configuration; median microseconds/read):

| Input path | B=0 | B=2 |
|---|---:|---:|
| Direct synchronous pad push | 413.8 | 475.4 |
| Default appsrc + MPDS pump | 1052.3 | 1050.1 |
| Default appsrc, no MPDS input pump | 1049.0 | 1053.4 |
| Bounded appsrc + MPDS pump | 478.7 | 523.0 |
| Bounded appsrc, no MPDS input pump | 475.7 | 526.9 |

Tracing actual compressed packet submissions per random Dataset read
(64 requests per B-frame setting, *mean packets/read*):

| Input path | B=0 | B=2 |
|---|---:|---:|
| Direct | 6.09 | 7.84 |
| Default appsrc, no pump | 36.98 | 37.31 |
| Bounded appsrc, no pump | 8.72 | 10.44 |

A separate native C++ coroutine-only probe (one open, 1000 pseudo-random
seeks of a 96-frame B=0 file) confirmed the mechanism across a longer run:
6.48 compressed packets/read with direct input, **32.21** with default
appsrc, and **9.42** with bounded appsrc; the corresponding read times
were approximately **412**, **1423**, and **527 µs/read** respectively.
These results show why an asynchronous source alone does not improve
the request-driven Dataset reader: it permits large amounts of unnecessary
decode work to run ahead of the requested timestamp.

`perf stat` on that isolated 1000-read probe (three repeated processes,
mean values, B=0) reported:

| Input path | Task-clock | Instructions | Context switches |
|---|---:|---:|---:|
| Direct | 425 ms | 3.16 billion | 7 |
| Default appsrc, no pump | 1529 ms | 10.52 billion | 3342 |
| Bounded appsrc, no pump | 578 ms | 3.80 billion | 11684 |

`perf record` attributed approximately 73% / 79% / 68% of sampled CPU
cycles respectively to `libavcodec`; in absolute terms, decoder CPU work
increases sharply when appsrc overfeeds. Interestingly, **bounded appsrc
causes more context switches yet is far faster**. The primary regression
is therefore unnecessary decoder work, not context switching alone.

The residual 6–24% penalty of bounded appsrc is consistent with its
separate streaming-thread handoff and approximately two or three extra
compressed packets submitted per request. These contributions have not
been partitioned individually. The principal 2–2.5x regression, however,
is explained and reproduced by packet overfeeding and its elimination
through bounded native backpressure.

### Context-switch attribution and rejection gate (6 November 2026)

The bounded appsrc path is **not equivalent in execution cost** to direct
`gst_pad_push()`. Although the same GStreamer decoder processes the same
compressed format, appsrc runs a separate source task, and the MP4 reader
submits more access units before observing its target output. A new
four-run `perf stat` queue-depth sweep on 1000 random H.264 B=0 reads
found the following approximate medians (the local isolated native C++
coroutine benchmark, with inline appsrc submissions and no MPDS input pump):

| Decoder input | Read latency (µs) | Context switches/read | Instructions (billion per 1000 reads) |
|---|---:|---:|---:|
| Synchronous direct | 445 | 0.01 | 3.15 |
| appsrc, unbounded | 1476 | 3.47 | 10.52 |
| appsrc, max-buffers=1 | 536 | 12.48 | 3.78 |
| appsrc, max-buffers=2 | 533 | 11.63 | 3.79 |
| appsrc, max-buffers=3 | 556 | 11.57 | 3.82 |
| appsrc, max-buffers=4 | 530 | 11.52 | 3.83 |

Simply adjusting the native queue depth between one and four does **not**
remove the extra wakeups. `perf record -e context-switches -g
--call-graph dwarf,2048` on a 300-read bounded-appsrc run captured 1221
sampled context-switch stacks out of approximately 3537 counted switch
events. Among 695 sampled switch stacks on the Dataset executor thread,
575 contained `gst_app_src_push_internal → g_cond_wait`; another 331
sampled switches came from the `appsrc0:src` streaming thread, including
102 containing `gst_app_src_create → g_cond_wait`. These are real producer/
consumer condition-variable waits inside GStreamer, not MPDS command-queue
dispatch. (The samples represent stacks, not exact counts of each call site.)

**Performance acceptance decision:** under a strict requirement that a
replacement decoder path add no latency or context-switch overhead relative
to direct input, bounded appsrc **fails**. The transports are equivalent in
codec algorithm and expected decoded output but not in scheduling or the
amount of compressed data submitted. Keep direct decoder input. Do not
conflate the large reduction from bounding appsrc with zero overhead, or
claim that further queue tuning can guarantee parity.

**Architectural implication:** the MPDS input command queue can be removed
from an appsrc-based decoder without changing random-read performance
materially. However, **unifying decoder input around appsrc is rejected
under the zero-overhead acceptance criterion**: bounded input still adds
many context switches and measurable latency. Preserve direct decoder
input and native appsrc encoding. Any future reconsideration would require
matched latency and context-switch parity plus native B-frame, seek, reset,
flush, reconfiguration, hardware, and supported-version verification.
Do not mistake the old unbounded appsrc numbers for an irreducible
threading penalty, or the bounded result for zero overhead.

### Final single-transport consolidation (6 November 2026)

The native codec now uses **only `identity` + `gst_pad_push()`** for both
decoders and encoders. The public decoder `direct_input` option, private
`GStreamerInputMode`, all `appsrc` calls, mode-dependent caps/EOS/flush code
and duplicate queued/direct test runs were removed. To avoid serializing
independent encoders on the caller's executor, **encoder pipelines insert
one GStreamer `queue` element** (four buffers; no byte/time limit) after
`identity`. Decoder graphs have no such queue and retain their existing
synchronous low-latency behavior. One transport remains; only the encoder
needs a native GStreamer streaming task. The MPDS command pump still
handles encoder input ordering and flush/reconfigure barriers.

On the same Release x86 host, seven full Dataset benchmark runs measured
random reads at **415/474 µs** (B=0/B=2, one decoder worker) and **282/286
µs** (four workers), consistent with the earlier direct-mode measurements
before consolidation. NVIDIA NVENC/NVDEC integration and smoke tests passed
on the local RTX 4060; this does **not** constitute Jetson verification.

Five-run 720p x264 multistream experiments also confirmed that `queue`
restores genuine parallel encoding with the **shared** MPDS executor.
The four-stream cases exercised B=0 and B=2 with all output packets counted.
Timings vary across runs, so parity must be assessed on comparable repeated
runs, not one pair of numbers. This removes `appsrc` without creating
MPDS-managed encoder worker threads.

**Dataset-level queue A/B (6 November 2026):** Added
`benchmarks/dataset_multitrack_bench.cpp`. On x86_64 (Intel Core i5-12400F),
Release, 1280×720 RGB24 → x264, encoder `threads=1`, 96 frames per track,
five runs (median), pinned to CPUs 0–7. The measured interval is Dataset row
writes plus close and MP4 finalization. Frame generation and post-write
MP4/readback validation are outside the timed interval. The no-queue variant
was a temporary local benchmark build only; the shipped implementation
retains the GStreamer `queue`. The host's perf utility is not installed, so
these are wall-time measurements rather than hardware-counter profiles.

| B-frames | Tracks | Native queue: ms / aggregate FPS | No queue: ms / aggregate FPS |
|---:|---:|---:|---:|
| 0 | 1 | 388 / 247 | 460 / 209 |
| 0 | 2 | 401 / 479 | 867 / 221 |
| 0 | 4 | 446 / 860 | 1,736 / 221 |
| 2 | 1 | 422 / 228 | 462 / 208 |
| 2 | 2 | 457 / 420 | 930 / 206 |
| 2 | 4 | 497 / 772 | 1,852 / 207 |

Without the native queue, aggregate throughput remains almost flat as tracks
are added. With it, four-track throughput reaches **3.7–3.9×** the no-queue
result; single-track results remain in the same performance range. This
confirms that the native GStreamer queue—not additional MPDS worker
threads—is the necessary parallel-execution mechanism. All benchmark cases
also verify per-track MP4 sample counts, exact PTS, and decoded payload
markers.

## P0 direct-decoder hardening: independent frame reference (29 October 2026)

An independent FFmpeg command-line decode is now the pixel-exact reference
for the **Dataset API**, rather than testing only decoded buffer sizes and
lossy-tolerant marker pixels. Both `GStreamerInputMode::Queued` and
`GStreamerInputMode::Direct` run the same deterministic forward, backward,
duplicate, post-EOS and randomized frame requests, and compare **every
decoded YUV420P byte** with the corresponding FFmpeg presentation-order
frame. The existing MP4 fixture exercises VFR, open GOPs and B-frames; FFmpeg
also generates 720p at 30 fps and 1080p at 30000/1001 fps, with VFR gaps,
open GOPs, four encoder B-frames and long GOPs. Optional `MPDS_TEST_4K=1`
adds a 3840×2160 reference stress test. The larger MP4s are generated in
temporary files during the test and are not stored in the repository.

The new reference first found a **real seeking bug**: an open-GOP B-picture
can have a presentation time earlier than the preceding sync sample's own
presentation time. Selecting only that RAP omits references from the prior
GOP, producing incorrect frame pixels. In `Dataset::read_impl`, start at
the preceding synchronization point whenever the candidate RAP is presented
*after* the requested picture. This uses only the container's sample and
timestamp API; it adds no GStreamer/FFmpeg details to Dataset.

The generated 30-fps / 30000:1001-fps fixtures also exposed GStreamer's
nanosecond transport limitation. These exact MP4 fractions cannot be
represented in a `GstClockTime` without rounding. The AV codec backend now
rounds the transport clock to the nearest nanosecond while preserving a
per-session map back to the submitted **exact rational** PTS. The decoded
PTS returned through `CodecSession` is restored exactly, before Dataset's
timestamp comparison. The map is emptied on reset and each entry retired
after its decoded frame(s) are drained. If **different** exact timestamps
would round to the same nanosecond tick while both are pending, the codec
raises an explicit error instead of silently identifying the wrong frame.
Output for ordinary nanosecond-representable timestamps is unchanged.

Validation after these changes: **14/14 Debug tests**, **3/3 selected
ASan/UBSan tests**, and the opt-in 4K reference run pass. Five-run Release
comparison with four decoder workers on each side (same encoded 64×64 MP4
and random index order, decoder construction excluded):

| Workload | MPDS (µs/frame) | TorchCodec (µs/frame) |
| --- | ---: | ---: |
| B=0 random | 270.6 | 300.1 |
| B=2 sequential | 28.7 | 26.3 |
| B=2 random | **290.0** | **335.2** |
| B=2 random batch | **42.2** | **57.6** |

This is comparable to the pre-hardening direct-decoder baseline; no material
performance regression was observed. The comparison still uses different
FFmpeg versions and output pixel layouts. These checks harden the native
software H.264 path; they do not establish hardware-decoder correctness.

## Investigation: small sequential gap versus TorchCodec (29 October 2026)

The previous five-run B=2 sequential comparison (MPDS 28.7 versus TorchCodec
26.3 µs/frame) suggested a roughly 2.4 µs/frame deficit. A fresh nine-run
comparison reproduced a small gap (29.5 versus 27.1 µs/frame), but the
96-frame average **includes the first decode after session construction**.
Neither decoder's object construction is timed, yet construction does not
place both implementations at the same codec-initialization boundary.

Native `strace` with start/end markers surrounding the **first read**, plus
an `avcodec_open2` interposer on MPDS, confirmed:

- TorchCodec opens its FFmpeg decoder and creates four FFmpeg workers in the
  excluded `VideoDecoder` constructor; zero threads are created in the first
  timed read.
- MPDS constructs the GStreamer graph before the timer, but opens FFmpeg and
  creates its four workers when the first compressed packet reaches the
  decoder **inside the timed first Dataset read**. Subsequent sequential
  reads create no new worker threads.

For an apples-to-apples view of *measured decode* costs, the Dataset benchmark
now reports `video_read_first_encoded_bframes{0,2}` and
`video_read_steady_encoded_bframes{0,2}` separately, alongside the original
96-frame average. The TorchCodec script reports the same three metrics.
These still use a single newly constructed decoder and 96 sequential frame
indices; splitting the timer does not prewarm either decoder or exclude the
first frame from the full sequential metric.

Final nine-run Release medians, identical exported 64×64 H.264 MP4 streams,
four FFmpeg worker threads on both sides:

| Stream / metric | MPDS | TorchCodec |
| --- | ---: | ---: |
| B=2: full sequential average | **27.6 µs/frame** | 26.6 µs/frame |
| B=2: first frame | **561.9 µs** | 393.9 µs |
| B=2: frames 1–95 only | **22.5 µs/frame** | 22.7 µs/frame |
| B=0: full sequential average | 36.4 µs/frame | 27.8 µs/frame |
| B=0: first frame | 1027.2 µs | 374.8 µs |
| B=0: frames 1–95 only | 26.0 µs/frame | 24.4 µs/frame |

The first-frame difference for B=2 is about 168 µs, which amortizes to
approximately 1.75 µs over the 96 frames; small full-run differences also
vary across repeated runs. An isolated 30-session experiment showed MPDS
steady-frame median around 19–21 µs, versus TorchCodec around 20–22 µs.
With repeated sequential passes after the first, MPDS was often faster.

Hardware `perf` CPU-cycle sampling of 150 sessions × 10 sequential passes
measured **68.5% of MPDS samples in libavcodec, 14.6% in libc, and 2.5% in
GStreamer core**. This confirms that the remaining steady-state path is
dominated by codec computation rather than GStreamer negotiation. TorchCodec
uses another FFmpeg version and produces RGB, while MPDS returns I420; the
exact native decoder work and output conversion are not equivalent.

A controlled experiment skipped `CodecSession::reset()` on a pristine direct
codec, but five paired 30-session trials showed no repeatable first-frame
improvement. This shortcut was **reverted**. The root cause of the observed
B=2 sequential gap is primarily **different timing boundaries for FFmpeg
initialization**, not an established MPDS steady-state decoding regression.
Do not retain speculative changes merely to optimize the 96-frame average.

## Typed-codec lifecycle regression investigation (30 October 2026)

The later typed VideoDecoder/VideoEncoder refactor changed native reset from
rewinding a retained direct-input pipeline to destroying and constructing a
new `GStreamerCodecBackend`. Removing the public output callbacks in commit
`bc0f410` did **not** remove this lifecycle cost. On this local x86-64 host,
the committed async-pull implementation passes 18/18 native tests but a
matched four-worker/five-run comparison measures B=2 exact random reads at
**701.1 µs** versus **319.7 µs** in TorchCodec 0.9.0. Output layouts and
the underlying FFmpeg versions differ.

Instrumentation on the same full Dataset benchmark (four decoder workers)
found a median **166 µs** in `decoder.reset()` and **99 µs** in
`decoder.configure()` for noninitial reconfigurations; about 265 µs of
the ~700 µs random-read time is spent recreating the decoder. `strace -f -c
-e clone,clone3` measured **891 clone3 calls**, including initialization,
writing, reading and seeks, in the clean committed build. The preceding
direct-input implementation's retained session had only 53 calls in its
historical full benchmark, with zero new FFmpeg workers on a repeat seek
pass. This is strong evidence that the typed lifecycle lost worker reuse;
the runs are from different revisions, so the syscall totals are not a
fully controlled A/B experiment.

The ~23–24 ms first-read spike is a separate **first decoder element
instantiation** cost: reversing the order of B=0/B=2 workloads moves the
spike to whichever runs first. Pre-instantiating `avdec_h264` at benchmark
startup reduces the first timed read to ~1.1 ms, moving rather than removing
that initialization cost. The prewarm was not retained.

Two temporary scheduling/transport ablations were rejected: yielding the
Dataset coroutine every fourth submitted packet worsened random latency,
while queued GStreamer input remained slower than the direct-input path.
Both diagnostic changes were reverted. **Next priority:** restore
correct decoder-session/worker reuse through the native backend's
supported flush/reset semantics, preserving exact B-frame seek/pixel identity
and reset cancellation. Do not introduce a libavcodec backend, generic
adapter abstraction, or merely move startup cost out of a timed section.

## Direct-input decoder reuse restored (30 October 2026)

The typed codec's private driver now retains a transport across explicit
`reset()` and `configure()` when its backend supports an in-place rewind.
GStreamer direct-input decoders use downstream flushing events to clear
queued output and the decoder picture buffer, then send a fresh segment on
the next input. Identical AVC CAPS remain installed, so FFmpeg workers stay
alive. After EOS, reusable `flush()` uses the same rewind. Backends without
rewind support (including queued GStreamer and WebCodecs) retain their prior
transport-reconstruction behavior. Dataset and public codec interfaces are
unchanged.

On the same local x86-64 four-worker H.264 benchmark (five runs, 96 frames,
identical MP4 files and random indices), the B=2 exact random latency drops
from **701.1 to 267.4 µs/read**, versus **321.0 µs** for TorchCodec 0.9.0.
B=0 random falls from **665.0 to 263.4 µs/read** versus TorchCodec's
**285.7 µs**. The full MPDS benchmark's `clone3` count drops from **891 to
63**. B=2 steady sequential is 21.8 µs/frame versus TorchCodec's 22.0.
The ~23 ms first GStreamer decoder-element startup cost is unchanged.
Output conversion (MPDS I420 vs TorchCodec RGB) and underlying FFmpeg versions
differ, so this remains a Dataset-level comparison.

Native CTest passes all 18 tests. The extended typed direct decoder test
exercises repeated flush/reset/reconfigure cycles, exact decoded bytes and PTS,
retained frame ownership across decoder destruction, and alternating AVC
descriptions with B=0/B=2. Hardware decoder lifetime and browser/WASM behavior
have not been verified for this change.

## Post-reuse performance audit (30 October 2026)

### Reproduction and limits

Host: Intel Core i5-12400F, Debian Linux x86-64. Optimized C++ build:
`Release -O3 -UNDEBUG`. MPDS uses GStreamer 1.28.8 with its FFmpeg 9
`avdec_h264` plugin; TorchCodec 0.9.0 uses a different system FFmpeg.
Both use CPU decoding, four FFmpeg workers unless a sweep specifies
otherwise. MPDS returns owning I420 Images; the existing Dataset comparison
packs I420, whereas TorchCodec returns RGB NHWC tensors. Consequently the
numbers below are end-to-end workload comparisons, not identical decoder
compute or pixel conversion comparisons. No hardware/GPU results are implied.

Two separately timed fixtures:

- **Small:** 64×64 AVC, 25 fps, 96 frames, GOP 12, B=0 or B=2, 64 seeded
  random indices. Five paired runs using
  `build/torchcodec-venv/bin/python benchmarks/torchcodec_compare.py
  build/mpds_dataset_bench --runs 5 --threads 4 --profile`.
- **HD:** 1280×720 AVC, 25 fps, 160 B=2 frames, with 64 deterministic
  random indices per pass. The local `build/pyav-compare/source-hd-b2.mp4`
  was remuxed solely to add MPDS metadata, preserving encoded samples.
  A temporary isolated driver under ignored `build/perf-reuse/` exercised
  the actual public Dataset and GStreamer decoder APIs. Four trials of
  three passes each were used for the HD MPDS/TorchCodec comparison; both
  used the same frame indices. TorchCodec was warmed by a preliminary frame
  read, and MPDS's initial startup was amortized across each three-pass
  measurement; cold-start is reported separately. The output formats differ.

The source benchmark, profiler command and extra scripts live only under the
ignored `build/` directory; no profiling hooks or test-only packet pacing
remain in production source. Independent frame-reference tests remain the
correctness guard, not the lossy marker checks in microbenchmarks.

### Matched performance after decoder reuse

Five-run small-fixture medians (µs/request or µs/frame):

| Workload | MPDS | TorchCodec | Observation |
| --- | ---: | ---: | --- |
| B=0 exact random | 274.0 | 289.5 | MPDS 5% faster |
| B=2 exact random | 275.9 | 321.2 | MPDS 14% faster |
| B=2 random batch | 37.6 | 55.0 | MPDS 32% faster |
| B=2 steady sequential | 22.4 | 22.6 | Equivalent at this resolution |
| B=0 steady sequential | 31.7 | 23.4 | MPDS 35% slower |
| First measured B=0 decode | **23,781** | 400 | MPDS incurs first-use initialization |

HD B=2 medians, same encoded source and query indices (µs/request):

| Workload | MPDS | TorchCodec |
| --- | ---: | ---: |
| Exact random seek | **7,131** | **7,009** |
| Sequential | **570** | **608** |
| Random seek, with explicit MPDS `pack_i420` | **7,217** | — |
| Sequential, with explicit MPDS `pack_i420` | **638** | — |

The HD random difference is approximately 1.7% in this run; do **not**
infer a new material MPDS regression from it. Conversely, small-frame
parity does not predict HD throughput. The ~24 ms first-read penalty is a
one-time GStreamer decoder-element initialization, verified previously by
reversing benchmark order and pre-instantiating `avdec_h264`. Moving that
work into startup is not an end-to-end optimization.

### CPU samples and critical-path attribution

`build/perf-tools/perf record -e cycles:u -F 499 --call-graph
dwarf,8192` sampled isolated Dataset random reads; `perf report` grouped
exclusive cycles by shared object. Sampling is CPU attribution, **not**
wall-time decomposition. Zero lost samples were reported.

| CPU module | 64×64 B=2 random (about 1K samples) | 1280×720 B=2 random (about 6K samples) |
| --- | ---: | ---: |
| FFmpeg `libavcodec` | 68.0% | **92.9%** |
| `libc` (allocation and memory operations included) | 16.6% | 5.7% |
| FFmpeg `libavutil` | 5.1% | below 1% |
| GStreamer core + GLib + GObject | 5.5% | below 1% |
| Isolated MPDS driver executable | 2.4% | below 1% |

A **temporary**, subsequently reverted, `Dataset::read_impl` phase probe
recorded 12 small random passes (discarding the first) and two HD random
passes (discarding the first). The values below are separate p50 wall
durations, **not additive**: execution overlaps asynchronous decoder work,
and a yield interval includes downstream work and wakeups.

| Phase | 64×64 B=2 | 1280×720 B=2 |
| --- | ---: | ---: |
| Whole read | 249 µs | 6,547 µs |
| Reset/reconfigure | **59 µs** | **1,242 µs** |
| All MP4 packet reads combined | 18 µs | 52 µs |
| All `decode()` submissions combined | 1.8 µs | 3.7 µs |
| All coroutine yield intervals combined | 164 µs | 5,058 µs |
| Output draining / image acceptance | 1.8 µs | 7.5 µs |
| Mean compressed packets submitted/read | 10.4 | 11.2 |

For HD, reset/reconfiguration is about **18% of the mean request wall
time** (1.19 / 6.74 ms from the same sample); its p95 is about 2.2 ms.
This is the largest remaining *plausibly avoidable* seek-specific cost.
The 5 ms yield interval must **not** be labeled 5 ms of scheduler overhead:
direct-input GStreamer and FFmpeg also perform decoding during these
intervals. Prior experiments reducing coroutine yields or pacing input
made random seeks worse, and were reverted.

### Additional performance issues and decisions

1. **P1 / first-frame latency:** Cold decoder instantiation incurs about
   **23–24 ms** before the first frame for the small fixture. Most steady
   measurements exclude or amortize this. Decide whether real-time clients
   require an explicit eager initialization policy, and measure the total
   lifetime cost rather than merely moving it out of a timer.
2. **P1 / HD random-seek reset:** Even with worker reuse, the GStreamer
   flushing reset takes **~1.24 ms p50** at 720p. Investigate the native
   flush/DPB/reset critical path under exact-picture reference tests and
   confirm no stale frames or B-frame dependency violations. Do not silently
   skip flushing or add a libavcodec backend.
3. **P1 / worker-count policy depends on workload:** With the HD B=2 source,
   isolated random-read medians are **13.36 ms (1 worker)**, **9.10 ms
   (2)**, **7.21 ms (4)** and **7.22 ms (8)**. Sequential medians are
   **1,609**, **963**, **606** and **475 µs/frame**, respectively. Four
   workers nearly saturate random-read throughput, whereas eight improve
   sequential throughput by ~22% over four. Never hardcode eight globally:
   resolution, source, CPU power budget, concurrency and Jetson hardware
   are different. Preserve explicit backend tuning and test common defaults.
4. **P2 / optional image packing:** At 720p, explicitly packing the returned
   I420 Image adds about **68 µs per steady frame** (~12% of the native
   570 µs path), or ~86 µs per individual random query (~1%).
   Dataset already returns owning native Images; do not reintroduce implicit
   tight-I420 copies for convenience. Quantify actual CPU/device transfer
   separately on Jetson.
5. **P2 / small-frame fixed overhead and mixed metadata:** B=0 steady
   decoding remains ~35% slower than TorchCodec at 64×64, although B=2 is
   equivalent. This does not establish a codec correctness issue.
   Seven-run native benchmarks also measure **4.8–5.0 µs** per standalone
   small opaque row read, versus **0.92 µs/row** for batch reads. There is
   scope for lower call/scheduling overhead, but its value should be judged
   against realistic Dataset workloads.
6. **Lower ROI / per-packet container and adapter overhead:** The measured
   packet-read total is only **18 µs at 64×64** and **52 µs at 720p** per
   random request. Encoded submission and output draining are smaller still.
   Redundant format checks/copies may be cleaned up, but they cannot explain
   the multi-millisecond HD gap. Avoid new adapter layers.

**Conclusion:** The major typed-codec seek regression is fixed. At HD, decoder
computation dominates the CPU, and the only remaining large measured
MPDS-controlled seek cost is flushing/reconfiguration. Focus the next
correctness-gated experiment there and on cold initialization. Local x86-64
results do not validate WebCodecs/browser or Jetson/NVIDIA device performance;
those require their own matched, hardware-specific benchmarks.

## Native startup, flush and packet-path follow-up (30 October 2026)

Direct GStreamer instrumentation isolates the two P1 latency sources:

| Native operation | Observed local time | Attribution |
| --- | ---: | --- |
| First `gst_init` on this path | 4.6 ms | GStreamer initialization |
| First `gst_element_factory_make("avdec_h264")` | **21.5 ms** | FFmpeg-backed GStreamer plugin loading / decoder factory creation |
| Decoder `FLUSH_START` | ~4 µs p50 | Negligible |
| Decoder `FLUSH_STOP(TRUE)` | **1,281 µs p50** | Downstream decoder state/DPB flush; ~2.3 ms at p95 |

The cold-start measurement is an isolated first decoder construction. A
`strace -f -e openat` trace confirmed dynamic loading and resolution of the
FFmpeg codec libraries from the configured Pixi/GStreamer environment. This
cost occurs on the first use of the plugin, not on each decode. Preloading or
pre-instantiation **moves** the cost but does not eliminate startup work. A
static/plugin build or a different decoder initialization model would be a
broader platform-specific change, with maintenance and portability tradeoffs.
No speculative global preloader was introduced.

A controlled A/B test used six alternating runs of the same 720p B=2 random
read workload: `gst_event_new_flush_stop(FALSE)` versus the existing
`TRUE`. Keeping running time did **not** improve the expensive decoder
flush (median **1,273 µs** versus **1,258 µs**) or end-to-end HD seeks
(**7,250 µs** versus **7,229 µs**), despite passing native GStreamer
correctness tests. The experiment was reverted. Skipping decoder flush
entirely is **not** an acceptable optimization: it could expose stale
reference pictures and incorrect B-frame output after random seeks.

One low-risk production improvement *was* retained: the MP4 container now
provides a direct `read_packet(track, sample)` overload returning the
stored MP4-native access unit unchanged. Dataset uses it, avoiding repeated
codec-description construction, redundant format checks, and the conversion
call for every packet. The explicit `read_packet(..., expected)` overload
still supports conversion where requested. Tests assert native packet bytes,
PTS and DTS, and the entire 18-test CTest suite passes.

Seven alternating before/after native-packet benchmark pairs at 64×64,
four decoder threads (median µs):

| Workload | Before | After | Change |
| --- | ---: | ---: | ---: |
| B=2 random | 276.37 | 269.65 | 2.4% faster |
| B=2 steady sequential | 21.77 | 21.37 | 1.8% faster |
| B=0 steady sequential | 32.39 | 29.42 | 9.2% faster |
| B=0 random | 258.41 | 261.81 | 1.3% slower / noise |
| 720p B=2 random | 7,233.7 | 7,233.9 | No measurable change |

After the change, a separate three-run matched TorchCodec comparison
measured MPDS/TorchCodec B=2 random at **275.2/319.8 µs** and B=2 steady
sequential at **21.9/23.3 µs** (small 64×64 fixture, different pixel formats).
The initial B=0 read still costs about **23.6 ms**. Experiments and
instrumentation were kept only under the ignored `build/perf-reuse/` area.

**Status:** Packet-path cleanup is a verified small win with less boilerplate;
the cold plugin load and mandatory HD decoder flush are **not fixed**.
Their location is established, but removing them safely requires either a
different native plugin-loading arrangement or an alternative decoder
state-reset mechanism proven pixel-correct on B-frame, open-GOP, multitrack,
hardware and browser scenarios. Do not claim they are solved by prewarming,
omitting flush, or adjusting its running-time flag.
