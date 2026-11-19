# Platform validation

**Current status (30 October 2026):** After the backend-owned VideoFrame
refactor, GCC 12 passes 15/15 native tests, x86-64 GStreamer/NVIDIA passes
21/21, and ASan/UBSan passes 18/18 (leak detection disabled). Updated WASM
fixtures build; real Chromium and Firefox each pass 19/20 tests, with HEVC
explicitly unsupported and skipped. The GPAC reader registry fix passes
40 consecutive concurrent stress runs. Jetson Thor now passes 25/25 tests,
including software H.264, NVIDIA/V4L2 B=0, and shared CUDA contexts. The
GStreamer 1.24.2 keyframe-request race was corrected by ordering force-key
events with their input buffers. MP4 AVC seek indexes now exclude open-GOP
non-IDR recovery pictures as independent restart points; NAL headers are
checked by bounded offset reads, not by loading whole keyframes. An opt-in
V4L2 B=2 run still reproduces the known invalid MP4 PTS/DTS reordering.
The missing Python metadata fixture was restored.
Historical performance figures below are not post-refactor measurements.
See [current migration evidence](reports/typed-video-codecs.md).

## Browser / WASM / WebCodecs

Browser and NVIDIA hardware are **equal-priority** platforms.
This milestone exercises **the C++ implementation only**: no JS/Python
Dataset bindings are built or tested. `src/codecs/av_webcodecs/webcodecs.mjs` is minimal
host transport for real browser codec APIs, not a public MPDS binding.
JavaScript/TypeScript Dataset bindings belong to the separate `mpds-js` project.

### Codec architecture

The public C++ API uses typed VideoDecoder/VideoEncoder, VideoFrame and
Packet. Callback output, errors and async flush share a serial
dispatcher. The Emscripten-only backend and minimal JS host transport live in
`src/codecs/av_webcodecs/`; no simulated native WebCodecs backend exists.
Browser frame layout and color conversion stay in the codec backend, producing
Images only on demand; color metadata is not exposed by Image.
Dataset/MP4 do not implement browser codec policies.

H.264 uses avcC with length-prefixed MP4 access units (adapted to
Annex B for WebCodecs). AV1 uses low-overhead OBU temporal units; HEVC
uses hvcC with length-prefixed access units. The codec backend is
responsible for these formats, not the container.

For WebCodecs H.264 **encoding**, there is no B-frame-count or
reordering switch. The browser chooses a valid pattern. Where the
WebCodecs backend emits one access unit per submitted frame in decode
order but no DTS, the codec-domain decode-rank clock infers DTS while
preserving exact PTS. This is backend-specific, **not a universal codec API
requirement**. Signed PTS are supported within WebCodecs'
safe microsecond range; distinct rational timestamps that collide at
microsecond precision are rejected.

### Tested functionality

The following historical results came from the former Node browser harness,
which has been removed to keep the core test setup minimal. The C++ WASM
fixtures remain buildable, but are no longer executed by CTest in browsers.
Those previous tests did not use mock codecs, JS Dataset semantics, Python
bindings, pthreads or `SharedArrayBuffer`.

| Feature | Verified scope |
| --- | --- |
| H.264 decode/encode | B=0 and B=2 decoding, browser-selected encoder reordering, independent pixel and timestamp identity |
| AV1 decoding | Real MP4 OBU streams and odd 65×49 I420 picture geometry |
| Typed Image | YUV420P/NV12 CPU inputs, owned output, 66×50 cropped H.264, C++ native color/layout conversion |
| Lifecycle | EOS, delayed B-frames, repeated reset, failure/recovery, pending destruction, 180/240-frame bursts |
| MP4/Dataset | Open-GOP random seeks, independent video/sparse JSON tracks |
| Timestamp | Signed PTS, rational identity and collision detection |
| Error paths | Duplicate timestamps, malformed H.264 access units and reset recovery |

**Most recent validation:** 22/22 native tests, plus 19 passes
and one HEVC **explicitly unsupported** skip in **each** of real
Chromium and Firefox. The HEVC test uses the exact C++-derived
codec string and the MP4 `hvcC` description. On Firefox 153 the
capability probe must receive `description` as `ArrayBuffer`,
not `Uint8Array`, to complete reliably. A probe error/timeout
**fails** the test rather than being interpreted as unsupported.
The HEVC decoder adapter remains **unverified on an HEVC-capable browser**.

Remaining: backend-originated asynchronous errors, more color/crop
variants, larger formats and resource pressure; AV1 encoding; HEVC
on a capable browser; Safari/mobile; advanced MP4 roll/preroll
metadata. Backpressure/memory bounding is **optimization work**, not
a codec-format blocker. Details and priorities: [R3 active work](dev-plan-r3.md).

### Build

Configure **C++ WASM fixtures**, using a working Emscripten SDK and the
standalone `tests/` CMake project:

```sh
source /path/to/emsdk/emsdk_env.sh
emcmake cmake -S tests -B build/web/mpds
cmake --build build/web/mpds \
  --target mpds_web_codec_fixture mpds_web_dataset_fixture
```

This verifies compilation/linkage, not browser execution. C++ WASM uses
`-fexceptions` for error propagation.

## NVIDIA / Jetson

**Last verified:** 19 November 2026 (Orin R36.5 follow-up). This is a **tested-configuration
matrix**, not a claim of compatibility with every NVIDIA GPU, JetPack
release, or GStreamer plugin version. Results distinguish a standalone
encoded bitstream from a native MPDS **Dataset write → MP4 → decode/seek**
round-trip. All entries below concern **H.264**.

### Encoder compatibility

| Device and software | GStreamer encoder | B=0 | B=1 / B=2 | MPDS recommendation |
| --- | --- | --- | --- | --- |
| **Jetson AGX Thor**, Jetson Linux R38.2.0, GStreamer 1.24.2 | `nvh264enc` (CUDA NVENC) | **Dataset validated** | **B=2 Dataset validated**; B=1 not independently tested | **Preferred on Thor**, especially when B-frames are needed |
| Thor R38.2.0 | `nvv4l2h264enc` (V4L2/NVMM) | **Dataset validated** with independent decode/seeking | B=1/B=2 elementary-stream EOS frame counts pass; **B=2 MP4 timestamps and Dataset seeking fail**; B=1 MP4 not independently validated | Use for **B=0 only** in validated MPDS workloads; use `nvh264enc` for B-frames |
| **Jetson Orin NX**, Jetson Linux R35.3.1, GStreamer 1.16.3 | `nvv4l2h264enc` (V4L2/NVMM) | **Standalone encode/frame count passed**; native Dataset not tested | **Known issues:** incomplete trailing B-frame groups are dropped at EOS; irregular input PTS can be associated with the wrong picture | Do **not** assume B-frame MPDS round-trip correctness; see conditions below |
| **Jetson AGX Orin**, Jetson Linux R36.5.0, GStreamer 1.28.9 SDK + NVIDIA V4L2 plugin | `nvv4l2h264enc` (V4L2/NVMM) | **Dataset CFR/VFR validated** | **B=2, 20 frames validated** with an available upstream timestamper; **18-frame EOS loses one frame**, VFR+B-frame DTS timescale still unresolved | **v1a0 P0: B=0**; see [R36.5 investigation](reports/jetson-orin-r36-timestamp-eos-2026-11-19.md) |
| Orin NX R35.3.1 | `nvh264enc` (CUDA NVENC) | **Not installed** | **Not installed** | No verified CUDA encoder alternative on this image |
| **GeForce RTX 4060**, driver 610.57.04, GStreamer 1.28.8 | `nvh264enc` (CUDA NVENC) | **Dataset validated** | **B=2 Dataset validated**; B=1 not independently tested | Recommended for tested RTX H.264 GPU workflows |

**What “Dataset validated” means:** MPDS writes an MP4, reads/decodes the
result, and checks the requested pictures/timestamps through independent
reference comparisons and repeated seeking on that **specific** configuration.

**19 November 2026 R36.5 update:** MPDS now uses GStreamer's compatible
codec timestamper selected by registered factory metadata and encoded caps,
before a parser when one is needed. On Orin, H.264 and H.265 B=2 timestamp
correction passes tested 20-frame round-trips; this does not make arbitrary
B-frame streams complete at EOS. An AV1 V4L2 encoder check preserved all 18
exact nonzero-origin VFR timestamps, and independent FFmpeg decoding recovered
all 18 pictures with matching ordered pixel markers. The AV1 test was an
encoder check, **not** Orin hardware AV1 Dataset decoding, and it required
no timestamper. These tests used an isolated mixed SDK/vendor-plugin setup,
not a verified production packaging configuration.
The Thor `nvv4l2h264enc` B=2 stream is **not validated** merely because its
elementary H.264 bitstream contains all input pictures.

**30 October 2026 supplementary Thor probe:** Independently generated
26-frame B=2 MP4 streams from both encoder elements on R38.2.0.
FFprobe decoded 26/26 pictures in both streams and identified B-pictures.
`nvh264enc` output had reordered PTS/DTS; `nvv4l2h264enc` again
reported PTS=DTS for the reordered pictures. This confirms the
upstream defect persists; it was a standalone GStreamer/FFprobe test,
not a fresh native MPDS Dataset validation. **Separately, a fresh
MPDS Core native build on Thor passed 7/7 low-level integration tests
with `G_DEBUG=fatal-criticals`**: CUDA NVENC/NVDEC queued/direct,
shared CUDA context, V4L2 B=0 queued/direct and MP4 container tests.
No V4L2 B=2 success is implied by those tests. Current-source
Thor 320×180 Debug benchmark smoke tests for CUDA B=2 and V4L2
B=0 also passed. Their CPU-output, reset-heavy random-seek times
are diagnostic only; do not compare these with Release figures
or call them GPU-resident decoding throughput.

**30 October 2026 native Image follow-up:** A refreshed Thor Debug
build passed **8/8** supported MP4, NVIDIA/V4L2 and native-image
GStreamer tests with fatal-critical checks. Native-image tests
exercise real I420/NV12 decoding and padded CPU encoder input,
not zero-copy CUDA/NVMM image ownership. NVIDIA B=2 V4L2 remains
excluded for its independently reproduced timestamp defect.

For **Thor B-frame encoding**, choose `nvh264enc` with its `bframes`
property (e.g. `bframes=2`), not `nvv4l2h264enc` with
`num-B-Frames=2`. The latter was observed emitting PTS=DTS in decode
order despite genuine picture reordering, which breaks MPDS sample
identity/seek semantics. Its default **Baseline** profile also stalls
with B-frames; selecting Main/High avoids the stall **but does not fix
the timestamp problem**. The two GStreamer encoders have different
properties and execution paths; they are **not interchangeable names**.

For **Orin NX R35.3.1**, the V4L2 encoder can silently omit the final
one or two pictures (depending on the B-frame group and input length).
An upstream frame-loss limitation is **warning-only** for MPDS *if*
the file contains only actually emitted samples and independently
passes structural validity, decoding, timestamp association, and
seeking checks. A writable MP4 alone is **not** sufficient: an
incorrect PTS-to-picture mapping means the file is not reliably
readable as a dataset. User-visible runtime frame-loss warnings are
**planned, not implemented**. On this Orin image, software
`x264enc` B=2 did pass standalone 90-frame and irregular-PTS
102-frame tests, but native Dataset integration was not tested.

### Hardware decoding and scope

| Device | Decoder path | MPDS validation |
| --- | --- | --- |
| Thor R38.2.0 | `nvh264dec ! cudadownload` | **B=0/B=2 Dataset decode and seeks passed**, including fresh/shared CUDA contexts |
| Thor R38.2.0 | `nvv4l2decoder ! nvvidconv` | **B=0 Dataset decode and seeks passed**; longer workloads can produce GStreamer segment-event warnings |
| RTX 4060 | `nvh264dec ! cudadownload` | **B=0/B=2 Dataset decode and seeks passed** |
| Orin NX R35.3.1 | V4L2 decode | **Native Dataset integration not verified**; standalone encoder tests do not establish decoder support |

The tested Dataset outputs are **CPU-resident frames**; GPU-resident
Dataset output and zero-copy transfer are not yet validated. Encoder
and decoder support should be evaluated independently.

### Backend selection policy

- Keep encoder/decoder selection **in AV runtime configuration**, not
  MPDS feature metadata. Advanced users may select GStreamer elements
  and their typed properties; MPDS does **not** silently substitute
  `nvh264enc` for `nvv4l2h264enc`, change B-frame counts, or manipulate
  encoded samples to conceal upstream defects.
- Prefer **`nvh264enc` on Thor** whenever B-frames are requested. For
  verified B=0 NVMM pipelines, `nvv4l2h264enc` remains an option.
- Treat this table as **version-specific**. Re-run the same standalone
  EOS, timestamp/identity, and Dataset seek tests on newer JetPack
  releases before changing any status.

### Evidence

- [Thor native hardware validation](reports/jetson-thor-hardware-validation.md)
- [Orin NX R35.3.1 B-frame investigation](reports/jetson-orin-nx-r35-bframes.md)
- [RTX 4060 NVIDIA Dataset tests and benchmarks](reports/nvidia-hardware-benchmarks.md)
