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
- Reproduction: `benchmarks/torchcodec_parity.cpp` and
  `benchmarks/torchcodec_parity.py`. Raw observation JSON:
  `/tmp/mpds-cuda-sdk/torchcodec-bench/gpu_cpu_comparison.json`.
