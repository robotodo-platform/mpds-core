# Dataset schema inference and explicit open override

**Classification:** Enhancement — non-blocking; not P0 or an M1 correctness gate.
**Status:** Planned; not implemented (11 November 2026).

## Goal

`Dataset::open()` must read supported ordinary MP4 files without
`mpds_metadata`. Callers may optionally provide a complete `DatasetSpec` at
open time, including to override embedded metadata or inferred descriptors.

## Proposed contract

- Add `std::optional<DatasetSpec> spec` to `OpenOptions`.
- Resolve the logical schema in order: explicit `OpenOptions.spec`, valid V2
  `mpds_metadata`, inferred descriptors for supported native MP4 tracks.
- An explicit schema is a full override, not a per-field merge. Validate it
  against actual available tracks and decoder capabilities.
- If metadata is present but malformed or its version is unsupported, fail
  unless the caller provides an explicit override. Do not silently infer.
- Decide deterministic fallback names for untitled tracks and how to handle
  unsupported/ambiguous tracks before implementing inference.
- Keep physical track IDs and codec settings outside `DatasetSpec` and use
  the existing `Dataset` and `MP4Container` paths. No V1 compatibility,
  registry, extra reader hierarchy, or duplicate storage implementation.

## Acceptance

Test MP4 with valid metadata, without metadata, with invalid metadata, and
with an explicit override in each case. Verify exact sample identity,
timestamps, type/shape validation and errors for ambiguous or unsupported
tracks. Include an independently generated ordinary MP4 fixture.
