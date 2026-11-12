# Async MP4 sample I/O — enhancement

**Status:** Backlog (non-P0). No implementation in the executor cleanup.

## Goal

Allow MP4 sample payload reads, and eventually writes, to suspend on storage I/O without requiring a Dataset-owned worker thread. Memory-backed storage should complete inline; other storage providers decide how to implement asynchronous operations. Preserve direct GStreamer submission.

## Proposed read boundary

GPAC's `gf_isom_get_sample_info_ex()` returns sample timing, description and file offset without fetching sample data. Investigate using it with `gf_isom_get_sample_size()` to keep ISO BMFF metadata/index parsing in GPAC while obtaining payloads through awaitable offset-addressed `FileIO`. Do not maintain a second MP4 parser or duplicate sample-read implementations.

## Constraints and validation

- GPAC `gf_isom_*` and `GF_FileIO` callbacks are synchronous; opening files, building indexes and finalizing MP4 may still block. Do not describe a synchronous callback wrapped in an executor as native async I/O.
- Verify offsets, sizes, edit lists, sample descriptions, B-frame DTS/CTS, non-contiguous media storage, AVC open-GOP recovery, short reads and exception propagation against the current GPAC sample API.
- Define payload lifetime/ownership and cancellation before replacing the one canonical read path. Benchmark memory and disk random/sequential Dataset reads with codec time controlled.
- Writes are separate: GPAC output/patch callbacks are synchronous and may shift existing bytes. Evaluate async writes/finalization only after read-side correctness and complexity are established.
- Ensure WASM/browser and native FileIO consumers can implement the same awaitable storage contract without mandatory threads.
