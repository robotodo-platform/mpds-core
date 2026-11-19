# Native Jetson AGX Thor hardware validation

**Follow-up (19 November 2026):** A separate Jetson AGX Orin R36.5.0 test
confirmed that codec-aware GStreamer timestampers can repair H.264/H.265
V4L2 timestamp association without first-output shift inference. See
[Orin R36.5 timestamp and EOS investigation](jetson-orin-r36-timestamp-eos-2026-11-19.md).
This is **not a Thor retest**: the R38.2.0 V4L2 B-frame results below remain
unverified with the revised pipeline, and the Orin B-frame EOS loss remains
open independently of timestamp reconstruction.

For the user-facing supported encoder/decoder choices, see the
[hardware compatibility table](../platforms.md#nvidia--jetson). In
particular, **prefer `nvh264enc` for B-frame encoding on Thor**;
the V4L2 B-frame timestamp issue below does not affect the separately
verified CUDA NVENC path.

**Tested:** 29 October 2026. **Remote device:** `wlrobot`, NVIDIA **Jetson AGX Thor Developer Kit** (not Orin), Jetson Linux **R38.2.0**, Ubuntu 24.04.3, Linux 6.8.12-tegra, AArch64 (14 CPU cores), NVIDIA Thor GPU, and GStreamer 1.24.2. MPDS-core and GPAC were built **natively on ARM64**. All code and builds were staged in a temporary device-local directory; no source checkout or installed system packages were changed. There were no commits.

## Hardware availability and functional verification

| Workload | Status | Evidence / scope |
| --- | --- | --- |
| Standalone V4L2 H.264 B=0 NVMM encode→decode | **Passed** | `nvvidconv ! video/x-raw(memory:NVMM) ! nvv4l2h264enc ! h264parse ! nvv4l2decoder ! nvvidconv`, 36 frames |
| Native MPDS Dataset V4L2 B=0, queued decode | **Passed** | MP4 persistence, nonzero start, exact I420 byte comparison with software decode, forward/backward/repeated seeks |
| Native MPDS Dataset V4L2 B=0, direct decode | **Passed** | Same independent reference and seek checks |
| Native MPDS Dataset CUDA NVENC/NVDEC B=0 | **Passed** | Queued/direct decode, fresh/shared CUDA contexts |
| Native MPDS Dataset CUDA NVENC/NVDEC B=2 | **Passed after AV clock fix** | Queued/direct decode, fresh/shared CUDA contexts; exact MP4 presentation/decoding checks |
| V4L2 `nvv4l2h264enc num-B-Frames=2`, default Baseline | **Stalls** | Incompatible profile; B=1 also stalls with default Baseline, unlike B=0 |
| V4L2 B=2, explicit Main/High profile | **Encodes actual B-slices, but MP4 timestamps incorrect** | Valid standalone H.264 bitstream; encoder emits PTS=DTS for reordered pictures; Dataset B-frame correctness test intentionally fails |
| GPU-resident Dataset output / zero-copy / external memory ownership | **Not tested** | Dataset output remains CPU I420; NVMM is used *internally* in V4L2 pipelines |
| Jetson Orin | **Not tested** | Thor cannot establish Orin support |

The native V4L2 tests passed with `G_DEBUG=fatal-criticals`. The short B=0 V4L2 queued and direct Dataset tests were also repeated three times each with `G_DEBUG=fatal-warnings`, all passes. Larger multi-seek benchmarks emitted occasional GStreamer **`Got data flow before segment event` warnings** on `h264parse → nvv4l2decoder`; this remains an AV-layer seek-event correctness issue to isolate, especially in queued mode. A successful benchmark must not conceal it.

The optional CUDA `GStreamerCudaContext` sharing API was also exercised on Thor with and without B-frames. It is not an NVMM/V4L2 context-sharing API; these are different hardware paths.

## Jetson-specific changes to the AV implementation

- The now-private typed GStreamer caps allow `GStreamerCaps::memory_feature = "memory:NVMM"`, and elements may specify typed `GStreamerElement::output_caps`. This makes intermediate NVMM selection possible without string-parsed pipelines or exposing GStreamer internals to Dataset.
- The AV codec transport now restores hardware encoder PTS/DTS to the *exact* input frame grid if the GStreamer nanosecond clock deviates by **no more than 2 ns**. A Thor CUDA encoder gave a DTS of `319999999/1000000000` for an exact `8/25` clock point. Without this limited correction, MP4 rejected the DTS as unrepresentable. Arbitrary off-grid times still preserve Dataset's strict exactness policy.
- Optional GPAC static link dependencies (`avdevice`, `avfilter`, `vorbis`, `nghttp2`, `lzma`, `GL`, and `GLU`) are discovered conditionally. Thor lacked several optional development links, while its compiled GPAC needed `lzma`/`GL`/`GLU`.
- Jetson B=0 V4L2 Dataset integration has separate opt-in queued/direct CTests. B=2 uses Main profile to prevent the Baseline+B hang, but the timestamp correctness test remains gated by `MPDS_TEST_JETSON_BFRAMES=ON`: the encoder's wrong presentation timestamp mapping makes MP4 seek/decode incorrect. A passing standalone encoder EOS is insufficient.

These changes stay within the AV backend; they do not require Dataset or
MP4Container API changes. The current build statically integrates GPAC and
uses jsoncons for DatasetSpec serialization. simdjson and msgpack-cxx are not
MPDS-core dependencies.

## Thor V4L2 B-frame diagnosis (29 October 2026)

**Root cause of the original hang:** The GStreamer `nvv4l2h264enc` defaults to H.264 **Baseline** (`profile=0`), which disallows B pictures. On Thor R38.2.0 the plugin accepts an invalid combination of `num-B-Frames>0` and Baseline, then fails to finish at EOS without a meaningful error. A timed 18-frame `gst-launch-1.0` experiment found:

| Encoder arguments | Result |
| --- | --- |
| `num-B-Frames=0` (Baseline default) | 0.37 s, exit 0 |
| `num-B-Frames=1` (Baseline default) | 9 s timeout |
| `num-B-Frames=2` (Baseline default) | 9 s timeout |
| `num-B-Frames=1 profile=2` (Main) | 0.77 s, exit 0 |
| `num-B-Frames=2 profile=2` (Main) | 0.78 s, exit 0 |
| `num-B-Frames=2 profile=4` (High) | 0.71 s, exit 0 |
| `num-B-Frames=2 profile=2 tuning-info-id=1` (HQ) | 0.74 s, exit 0 |
| `num-B-Frames=2 profile=2 control-rate=2` (CQP) | 0.69 s, exit 0 |

**Separate, unresolved correctness issue:** With Main profile, the encoder really emits B-coded pictures (8 B-slices in one 18-frame H.264 sequence). Its slice-header picture-order counts in **decode order** start `0, 6, 2, 4, 12, 8, 10, 14…`, meaning the pictures **must** be shown in a different order. However the V4L2 element labels successive encoded buffers with both PTS **and** DTS `0, 40, 80, 120, 160… ms`. Thus DTS and PTS are identical even though POC is reordered. The timestamps are already wrong **directly after `nvv4l2h264enc`**, before `h264parse`, and remain wrong after it.

The same input and B=2 settings through `nvh264enc` behave correctly: output PTS follow a nonmonotonic pattern `0, 120, 40, 80, 240, 160, 200… ms` with ordered DTS (modulo the encoder's large positive timestamp origin). The CUDA NVENC path passes the Dataset B=2 round-trip and seeks after the separate ≤2 ns transport-rounding fix.

**Attempted mitigations:** Changing to High profile, HQ tuning, preset P4, CQP, and inserting a 1 ms per-frame input delay did not repair the erroneous V4L2 PTS. GStreamer's `h264timestamper` changes DTS but preserves the original monotonically increasing PTS, so it does **not** solve the picture-to-presentation timestamp mismatch. Changing to Main/High profile cures **only the hang**, not the timestamp problem.

**Actual Dataset result:** With `profile=2`, 18-frame V4L2 B=2 MP4 construction completes, but the MP4's PTS/DTS show no reordering. The deliberately strict B=2 regression fails with “hardware B-frame stream lacks reordered PTS/DTS”. If that assertion is temporarily bypassed in the **remote-only diagnostic build**, Dataset reading fails later with “decoder did not produce requested MPDS sample”. Neither a successful gst-launch EOS nor syntactically valid AVC indicates usable MP4 B-frame timestamps.

Minimal standalone reproduction on Thor (change `profile=2` to `profile=0` with a timeout to reproduce the hang):

```sh
GST_DEBUG_NO_COLOR=1 GST_DEBUG=identity:7 timeout 10s gst-launch-1.0 -q -e \
  videotestsrc num-buffers=18 ! \
  'video/x-raw,format=I420,width=320,height=180,framerate=25/1' ! \
  nvvidconv ! 'video/x-raw(memory:NVMM),format=NV12' ! \
  nvv4l2h264enc profile=2 num-B-Frames=2 iframeinterval=8 idrinterval=8 ! \
  identity name=beforeparse silent=false ! h264parse ! \
  identity name=afterparse silent=false ! fakesink sync=false
```

NVIDIA's [Jetson R38.2.1 accelerated GStreamer guide](https://docs.nvidia.com/jetson/archives/r38.2.1/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html) advertises B-frame support but does not guarantee corrected presentation timestamps. [Prior NVIDIA forum investigation](https://forums.developer.nvidia.com/t/gstream-nvv4l2h264enc-b-frames-display-ordering-is-not-right/77852) documents a similar encoder PTS/DTS problem. The 2025 reported DeepStream fix in [a related timestamp thread](https://forums.developer.nvidia.com/t/nvv4l2h264enc-returns-frames-in-wrong-order-when-pts-doesnt-align-with-framerate/257363) must **not** be assumed to apply to this R38.2.0 plugin.

**Current policy:** For working B-frame MP4 workflows on this Thor, use the separately verified `nvh264enc` path. For the V4L2/NVMM path use `num-B-Frames=0` until input PTS and actual POC are correctly reconciled and independent Dataset decode/seek tests pass. The V4L2 B=2 correctness regression is available behind `MPDS_TEST_JETSON_BFRAMES=ON` and intentionally **not included in default green hardware CTest**; it should not be marked supported without a real fix. Do not hardcode a device-wide ban into Dataset or generic codec APIs.

## Preliminary native Dataset benchmarks

**Method:** memory-backed MP4 Dataset; same resolutions, frames, and random request sequences for software and V4L2 decoder comparisons; GPU device frames are downloaded/converted to **CPU I420**, not zero-copy. x264 and V4L2/NVENC settings and compression ratios are not quality-/bitrate-matched. Figures below are **single Release executions**, not statistically robust medians. All timings are milliseconds; lower is better.

### V4L2 decode versus CPU decode on the same x264 B=0 MP4

| Resolution / workload | Software `avdec_h264` | V4L2 direct | V4L2 queued |
| --- | ---: | ---: | ---: |
| 320×180, sequential frame | 0.140 | 0.907 | 0.850 |
| 320×180, random read | 2.411 | 18.022 | 96.374 |
| 1280×720, sequential frame | 0.688 | 1.625 | 5.671 |
| 1280×720, random read | 10.180 | 43.315 | 220.507 |
| 1920×1080, sequential frame | 0.967 | 3.668 | 10.066 |
| 1920×1080, random read | 12.526 | 78.170 | 241.756 |

V4L2 had large per-read overhead when the API requests CPU-resident I420 output and repeatedly seeks. These figures **do not mean** hardware-only decoding on Thor is universally slower: the GPU→CPU transfer, format conversion, seek/reset, and decoder restart are all included. Device-resident output and batched access need separate measurements.

### Encoding and CUDA H.264 B=2 path (720p)

| Operation | Software / fresh context | Hardware / shared context | Notes |
| --- | ---: | ---: | --- |
| x264 vs CUDA NVENC full encode | 2.234 ms/frame | 1.794 ms/frame | Different encoder bitrates and settings; single runs |
| CUDA NVENC session setup | 104.1 ms fresh | 21.9 ms shared | Includes GStreamer session setup; not steady-state frame latency |
| CUDA context creation | — | 146.8 ms once | Explicit sharing moves the cost into one initial creation |
| CUDA NVDEC direct setup, NVENC stream | 97.6 ms fresh | 4.0 ms shared | Explicitly shared context; same encoded stream |
| CUDA NVDEC direct random read, NVENC stream | 19.5 ms | 31.3 ms | Variation: **no speed claim** from one run |

This confirms CUDA context sharing works on Thor, but setup and per-frame performance must be evaluated with repeated, thermally controlled runs and matched stream settings before claims of reproducible speedups. On the desktop RTX 4060 the more extensive medians are in [the NVIDIA benchmark report](nvidia-hardware-benchmarks.md).

### Additional build/tooling limitation

The native **Release** library and hardware benchmark binaries built successfully, but the broader Release build encountered a **GCC 13.3 AArch64 internal compiler error** on coroutine-heavy `tests/dataset_test/dataset_test.cpp`. This is a compiler/toolchain issue, not a failing runtime assertion. The native Debug build is preferred for complete correctness testing; avoid suppressing tests or changing production code to work around compiler ICE without further evidence.

## Reproduction

On a Thor system with GStreamer/GPAC build dependencies:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_TESTING=ON -DMPDS_WITH_GSTREAMER=ON \
  -DMPDS_TEST_NVIDIA=ON -DMPDS_TEST_JETSON_V4L2=ON
cmake --build build -j4
G_DEBUG=fatal-criticals ctest --test-dir build -R 'mpds_(jetson_v4l2|nvidia_)' --output-on-failure

# CPU-backed I420 Dataset benchmark for V4L2 / NVMM (B=0):
MPDS_BENCH_JETSON_V4L2=1 G_DEBUG=fatal-criticals \
  ./build/mpds_nvidia_dataset_bench 1280 720 72 32 0

# CUDA/NVDEC benchmark, B=2, fresh versus explicitly shared CUDA contexts:
G_DEBUG=fatal-criticals ./build/mpds_nvidia_dataset_bench 1280 720 72 32 2
MPDS_BENCH_SHARE_CUDA_CONTEXT=1 G_DEBUG=fatal-criticals \
  ./build/mpds_nvidia_dataset_bench 1280 720 72 32 2
```

**Next:** Resolve the queued V4L2 segment-event warning, investigate or obtain a fix for the V4L2 B-frame timestamp bug (or use CUDA `nvh264enc` where B-frames are needed), and profile GPU-resident image ownership and batched seeks. Orin requires its own validation. Keep this work in the AV layer; typed data-codec registration remains a separate P1 design task.
