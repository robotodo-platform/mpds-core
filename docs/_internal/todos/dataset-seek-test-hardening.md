# Dataset seek test hardening

**Status:** Backlog. Not a blocker for the current delivery milestone.

The native Dataset round-trip gate in
`tests/dataset_test/dataset_adversarial_test.cpp` already exercises
two-track B-frame/open-GOP seeking, timestamp preservation, random access,
frame identity, batch/range reads and reopen behavior. Keep the current
test focused; do not delay delivery for additional test sophistication.

When the core delivery gates are complete, consider:

- Give every frame a spatially varying identity pattern that is unique across
  both tracks, then compare a larger pixel region (or the complete frame)
  instead of three sample positions.
- Assert the actual preroll/decode sequence and recovery behavior at
  open-GOP boundaries, not only that the container identifies a safe decode
  start for each target.

Keep this self-contained in the existing Dataset-generated in-memory fixture.
Do not add another checked-in fixture, runtime FFmpeg/FFprobe dependency, or
test-only production API for these improvements.

**Acceptance:** the strengthened test distinguishes every frame/track and
proves that reads immediately around open-GOP boundaries return the exact
requested pictures after the required preroll.
