# TODO: Empty Video Track Persistence

**Classification:** Enhancement — non-blocking; not P0 or an M1 correctness gate.
**Status:** Deferred — 3 November 2026; no implementation decision.

## Problem

A Dataset video column may have no written frames. No encoder output then
supplies a decoder configuration / MP4 sample description. The current MP4
finalization path requires a configured video track, so closing such a Dataset
can fail. Making every `ImageSpec` field optional does not solve this.

**9 November 2026 additional observation:** A container with two configured
`urim` data tracks but no media samples finalized without error, yet GPAC
rejected the result on reopen as truncated. This extends the empty-track
persistence question to configuration-only data tracks. Normal data-track
round-trips with samples, including four interleaved tracks, pass. No
workaround or implicit empty-track representation has been introduced.

## Ownership

This is a **codec/container persistence contract issue**, not an `ImageSpec`
or Dataset-layer issue. Investigate what an empty video track can validly
persist, including the minimum codec/sample-entry information required by MP4,
and whether a metadata-only empty column is representable. Decide the
low-level contract before changing behavior.

## Guardrails

- Defer resolution; do not block the optional-`ImageSpec` migration on it.
- Do not fabricate sample frames, dimensions, pixel formats, codec identities
  or decoder configurations at the Dataset layer.
- Do not add a Dataset-specific empty-column persistence path or other
  workaround, and do not silently drop declared columns.
- No nonstandard behavior or extra abstractions without an explicit
  architectural decision and review.

## Acceptance criteria (when resumed)

Specify valid empty-track persistence semantics at the codec/container level,
then test create/close/reopen with no frames, including columns with partially
or fully unspecified `ImageSpec` fields. Preserve existing nonempty video
behavior and eliminate any obsolete workaround once the contract is settled.
