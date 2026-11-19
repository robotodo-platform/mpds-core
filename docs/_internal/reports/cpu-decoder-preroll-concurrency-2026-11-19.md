# CPU decoding: preroll filtering and multi-column concurrency

**19 November 2026.** Local x86-64 Release build, Intel i5-12400F,
GStreamer 1.28.9; matched PyPI `mpds==0.3.1a1` comparisons. This is
a CPU decoder validation, not a new Jetson hardware result.

## Changes

- Restore decoder output-threshold propagation to the GStreamer pipeline,
  removed inadvertently in `8b24efa`. A converter-input pad probe drops
  decoded preroll **before** `videoconvert`/`cudaconvert`. It compares
  the converter buffer's **segment-normalized stream time** with the
  shifted target; malformed/unavailable timestamps fail open. Reference
  pictures still reach the decoder. `drain_filtered()` retains exact
  rational PTS association and remains the final correctness check.
  On a new target, stale mappings for discarded frames are pruned.
- In `Dataset::read_impl()`, selected **independent video tracks** are
  read concurrently using bounded standard-library async workers (up
  to hardware concurrency minus the caller). One selected track remains
  on the caller; data tracks and single-column requests retain their
  existing path. `MP4Container` still protects the shared GPAC handle;
  each video track retains its own decoder contexts. All spawned
  workers are joined before returning, including on errors.
- No public API, decoder defaults, Python-specific threading, persistent
  decoder cache or Dataset-owned worker pool was introduced.

## Correctness

- Assertion-enabled native CPU run: **22/23** registered tests passed,
  including GStreamer codecs, Dataset adversarial mixed B-frame/open-GOP
  seeking, concurrent reads and AV1 VFR. The remaining
  `mpds_gstreamer_native_image_tests` fails on x264's exact nominal
  frame duration; the **unchanged pre-optimization native library fails
  identically** under this runtime. It is not treated as a passing gate.
- Python public API tests against the staged optimized core: **135/135**
  with the required test dependencies available.
- **72/72** H.264/AV1 decoded RGB frame comparisons across 12 ordered,
  repeated and backward seek timestamps per fixture were byte-identical
  between the pre-optimization and optimized builds. H.264 fixture has
  three streams and B-frames disabled; native tests separately cover
  H.264 B-frame/open-GOP behavior.

## CPU acceptance measurements

Same three-camera episode, same input MP4 bytes for each v0/candidate
comparison, fresh Dataset open at timestamp zero, fully materialized RGB.
The H.264 version was transcoded from the original AV1 episode with
the same sample timeline and three image dimensions. Five warmups
preceded each batch; three alternating Release runs used one decoder
thread per stream. Reported values are pooled medians of measured
iterations; process CPU time includes finalization and validation.

| Operation | v0 wall | Pre-fix candidate | Optimized candidate |
| --- | ---: | ---: | ---: |
| AV1, three-camera point | 4.54 ms | 5.33 ms | **2.62 ms** |
| H.264, three-camera point | 10.81 ms | 5.28 ms | **2.60 ms** |
| AV1, fully materialized episode | 204.6 ms | 202.9 ms | **193.2 ms** |
| H.264, fully materialized episode | 265.2 ms | 209.2 ms | **207.4 ms** |

The optimized three-camera reads consume about 5.9 ms AV1 or 5.7 ms
H.264 process CPU time at roughly **2.2 effective cores**. Full episode
iteration remains approximately one-core and did not regress. These
measurements distinguish total CPU work from wall latency; they do not
imply any global one-CPU restriction on decoders.

CPU single-frame encoding, other platform distributions, production
decoder-default comparisons and NVIDIA EOS B-frame loss are independent
release/follow-up checks.
