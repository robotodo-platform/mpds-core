# Python Dataset first-read latency (4 November 2026)

The `workspaces/python_dataset.ipynb` timing repeatedly opens an MP4 containing
two short video columns (`front` RGB24 and `rear` GRAY8, both 96x64), then
decodes timestamp zero. The notebook's `11.7 ms` measures **cold read of both
columns**, not steady-state decoding or MP4 open alone. It does not explicitly
close the reader in the timed cell, so destruction timing may also be affected
by Python lifetime/GC behavior.

Measured on the local x86 host against `build/pixi/mpds_core` with 35 trials,
using `benchmarks/python_dataset_latency.py` and the same `cameras.mp4` fixture:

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
