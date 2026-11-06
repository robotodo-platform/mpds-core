# TODO: Multi-track MP4 sample interleaving correctness

**Status:** Root cause isolated to vendored GPAC's small-sample chunk-packing
optimization (6 November 2026). A one-line upstream-source correction is
verified locally but is not committed or integrated into the pinned submodule.
This is independent of concurrent access.

**Upstream report:** [gpac/gpac#4043](https://github.com/gpac/gpac/issues/4043)
(opened 6 November 2026).

## Reproduction

Create an MP4 with four `mett` data tracks (timescale 1000), append 16
two-byte samples to each track in timestamp-major order, finalize, reopen,
and compare each sample's payload with its original `{track, sample_index}`
bytes. A completely **sequential** writer reproduces the failure: track 0,
sample 1 returns `{1, 0}` rather than `{0, 1}`. Per-track sample counts and
timestamps remain correct. With four threads submitting to a synchronized
`MP4Container`, cross-track payload mismatches occur as well.

The experiment used `MemoryFile` and the existing GPAC-backed
`MP4Container::write_data_sample()` / `read_sample()` API. A second,
**independent direct-GPAC reproducer**, using GPAC's own file-backed
`gf_isom_open(GF_ISOM_OPEN_WRITE)`, produces the same corruption without
MPDS or its output callbacks.

| Writing pattern | Payload length | DTS step | Result, unpatched GPAC |
| --- | --- | --- | --- |
| Four tracks, timestamp-interleaved | 2–9 bytes | 1 tick | Corrupt sample payload lookup |
| Four tracks, timestamp-interleaved | 10+ bytes | 1 tick | Correct |
| Four tracks, timestamp-interleaved | 2 bytes | 2+ ticks | Correct |
| Four tracks, track-major | 2 bytes | 1 tick | Correct |
| One track | 2 bytes | 1 tick | Correct |

The media payload bytes are present in `mdat`, but GPAC's finalized
`stsc`/`stco` tables incorrectly treat interleaved bytes from distinct
tracks as contiguous source samples. `SetupWriters()` in GPAC's
`src/isomedia/isom_store.c` enables its constant-size/duration optimization
when the sample size is below 10 bytes and the duration is one tick.
`update_writer_constant_dur()` then attempts to group samples even when
`stsc_ent->samplesPerChunk == 1`, which cannot legally be bulk-read across
chunks. The sample-info fast path for unpacked entries also does not advance
the chunk-position cache used by that optimization.

## Validated GPAC correction

In `thirdparty/gpac/src/isomedia/isom_store.c`, `update_writer_constant_dur`:

```diff
-    if (!tkw->constant_dur) return;
+    if (!tkw->constant_dur || stsc_ent->samplesPerChunk <= 1) return;
```

This is a correctness guard in GPAC, not a special case in MPDS. It skips
bulk-processing only when the source chunk contains at most one sample.
Rebuilding GPAC and relinking MPDS eliminates all observed mismatches in
both independent reproducers. The new MPDS `mpds_isomedia_tests` regression
passes, as do **19/19 native configured tests** with the patched library.
The experimental reproducers are under ignored `build/perf-local/`.

**Integration caveat:** GPAC is a Git submodule. The correction is presently
an **uncommitted change inside the submodule**. A clean clone of the pinned
upstream revision will *not* contain it and will fail the new regression.
Properly carry the fix via an upstream GPAC release or a deliberately
maintained pinned fork/patch before declaring this issue resolved in CI.

## Pre-release dependency decision: MPDS-specific GPAC fork

**Status:** Evaluate before the first MPDS release; **not approved or
implemented**. Revisit alongside upstream [#4043](https://github.com/gpac/gpac/issues/4043).

An MPDS-maintained, pinned GPAC fork may be warranted if upstream has not
released a verified fix by release time, or if further GPAC correctness fixes
must be maintained. Keep the fork minimal: track upstream closely and carry
only explicitly documented, independently tested patches. Do not introduce
MPDS-specific changes to MP4 semantics or add alternative container paths.

Before release, compare (1) an official upstream revision containing the fix,
(2) a reproducible build-time patch against the pinned upstream submodule,
and (3) an MPDS-specific pinned fork. Prefer the least maintenance burden that
guarantees correctness across supported platforms. Whichever option is chosen
must be committed/pinned, reproducible in clean builds and CI, and verified
by the multi-track regression test. Do **not** silently ship the current
uncommitted submodule modification.

## Required before M4 concurrent writes

- Integrate the validated GPAC correction reproducibly (upstream or explicit
  pinned dependency strategy), without introducing a Dataset-layer workaround.
- Re-test timestamp/DTS ordering, samples and decoder configuration on
  multi-video-track writes before claiming concurrent-write correctness.
