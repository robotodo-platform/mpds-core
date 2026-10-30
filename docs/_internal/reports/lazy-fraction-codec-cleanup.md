# Lazy Fraction and codec/build cleanup — 30 October 2026

## Change / Reason

- `utils::Fraction` has a `constexpr noexcept` storage-only constructor.
  Denominator validation moves to numeric use. Component access reduces
  on demand; equality compares rational values rather than raw fields.
  Arithmetic uses the raw components with wide intermediates and reduces
  its result. No mutable cache is shared by concurrent const readers.
  Parsing still rejects malformed external fractions immediately.
- Removed the public `PassthroughSession`. Dataset transports opaque data
  samples directly through the container when no custom codec is supplied.
  Explicit custom codec factories retain precedence; missing video codecs
  still fail. Lifecycle test queues now live only in `tests/`.
- Native GPAC builds the static isomedia subset with unrelated device,
  audio and network packages disabled. CMake links its declared zlib,
  thread, math and dynamic-loader dependencies instead of probing a list
  of optional host multimedia libraries.
- Shared GStreamer CUDA contexts use official headers and the explicit
  `MPDS_WITH_GSTREAMER_CUDA` option, requiring the CUDA toolkit and
  `gstreamer-cuda-1.0` development package. Removed hand-written ABI
  declarations. Hardware plugins without shared contexts do not require
  this option.
- Removed MPDS's Emscripten include-order workaround. The GPAC submodule's
  `include/gpac/setup.h` now gives the SDK header C++ linkage, even when
  included from an enclosing C linkage block. This is an uncommitted
  submodule source change and must accompany the MPDS changes.

## Validation

- Native x86-64 Debug supported suite: **17/17 passed**, with
  `G_DEBUG=fatal-criticals`. Includes Fraction/metadata, opaque Dataset
  round-trips, sparse independent clocks/seeks, custom codec lifecycle,
  MP4 interoperability and real software GStreamer/Image tests.
- Fraction regressions cover constexpr construction with an invalid
  denominator, deferred rejection, unreduced equality/order, canonical
  components, zero, `INT64_MIN`, exact ticks, overflow and Dataset clocks.
- C++ WASM codec/Dataset fixtures rebuilt. Real Chromium and Firefox:
  **19 passed, zero failed, one explicitly unsupported HEVC skip each**.
  Coverage includes B-frames, signed clocks, resets, malformed packets,
  Image transport, mixed opaque/video Dataset seeks, AV1 and burst EOS.
- A standalone `#include <gpac/isomedia.h>` Emscripten C++20 syntax check
  fails with the original GPAC setup header (templates with C linkage)
  and passes with the corrected installed header.
- Changed MPDS C++ files pass clang-format; GPAC patch passes whitespace
  checking. No new sanitizer run was performed for this cleanup.

The initial native run included three NVIDIA checks that **failed**
(two codec tests and the Dataset benchmark) because `nvh264enc` is absent.
They were excluded from the supported 17-test rerun, not counted as passes
or unsupported skips. Shared CUDA context configuration also fails its
required package check because the local GStreamer CUDA pkg-config chain
requires an unavailable OpenGL `gl` development package. CUDA context,
Jetson and GPU ownership behavior are **not validated by this change**.
An initial native launch selected an incompatible `/opt/conda` C++ runtime;
selecting the build environment's zlib in the local CMake cache resolved
its RPATH ordering. No runtime path workaround was added to source.

## Performance

The full Release Dataset benchmark completed with checksum **13530035**.
The final run used x86-64 GNU 15.3, GPAC MemoryFile storage, CPU bytes,
GStreamer x264 encoding/software H.264 decoding, packed I420 at 64×64,
25 fps, GOP 12, B=0/B=2. Video operations use 96 pictures and 64 random
queries; opaque operations use 1024 rows and 8192 random queries.
Timings include Dataset/container/codec work; they do not measure GPU
throughput. The final run followed browser validation.

| Operation | Final run |
| --- | ---: |
| Opaque row write | 4.70 µs/row |
| Opaque sequential read | 5.02 µs/row |
| Opaque random read | 5.15 µs/request |
| B=2 Dataset video encode | 56.34 µs/frame |
| B=2 steady Dataset video decode | 27.45 µs/frame |
| B=2 Dataset random seek | 307.42 µs/request |
| Mixed H.264/opaque write | 70.71 µs/frame |
| Mixed H.264/opaque random seek | 334.82 µs/request |

[Raw final benchmark](lazy-fraction-dataset-benchmark.json) includes B=0,
batch, sparse/iteration and reference-video measurements. An earlier run
concurrent with browser/build work was noisier and is not used here.
These are single-run diagnostics, not a controlled speedup claim.

## Remaining / Next

Revalidate shared CUDA contexts with the complete development packages,
and native NVIDIA/Jetson paths on their actual hardware configurations.
Preserve the upstream linkage fix when updating the GPAC submodule.
The codec registry, typed data codecs, GPU-resident ownership and other
API gates remain in [R3](../dev-plan-r3.md). No commit was created.
