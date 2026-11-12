# Fraction, datetime and timedelta indexes — proposal

**Status:** TODO, planning only. **Priority:** P1 API enhancement (non-P0). Requires breaking-change review.

## Goal

Support three explicit logical Dataset index types — `fraction`, `datetime`, `timedelta` — without building three container/codec timestamp paths. Keep GPAC/MP4 sample times and codec timestamps as exact rational seconds internally.

## Current state

- `DatasetSpec::index` is `DataType::Fraction` by default; schema parsing/validation rejects all other index types, and serialization hardcodes `"fraction"`.
- Public `mpds::Timestamp` aliases `utils::Fraction`; `Dataset::write/read/read_range/read_batch`, packets and track adapters currently use rational seconds.
- The Cython `mpds-python` PoC exports a custom `Fraction` wrapper and accepts only that wrapper. The native nanobind PoC also binds `utils::Fraction`.
- MP4 per-track timescales and exact tick conversion already exist. No change to the MP4 parser or codec representation is proposed.

## Proposed design (not yet approved)

1. Define a dedicated `IndexType { Fraction, Datetime, Timedelta }` for `DatasetSpec::index`, rather than advertising these as arbitrary scalar column `DataType` variants. Serialize the index as `{"type":"fraction"}`, `{"type":"datetime"}` or `{"type":"timedelta"}`.
2. Preserve one canonical internal type: exact rational seconds (`Fraction`). Convert at the Dataset boundary based on the declared index type; do not change MP4/codec operations or persist additional per-frame clock formats.
3. Use Python standard-library `fractions.Fraction`, timezone-aware `datetime.datetime` and `datetime.timedelta` at the public Python API. Do not require a custom Python timestamp wrapper. Tentative native C++ representations: `Fraction`, `std::chrono::sys_time<std::chrono::microseconds>` and `std::chrono::microseconds`, potentially accepted through a small tagged boundary type.
4. Specify `datetime` as absolute Unix-epoch-based UTC time and `timedelta` as a signed duration. Normalize offset-aware datetimes to UTC; reject naive datetimes, mixed index types and inexact/overflowing conversions. Define how timestamp values are surfaced by `read_range()` and equivalent Python iteration APIs.
5. Audit existing nonzero per-track origins and negative timestamps. Decide clock/epoch mapping and the valid range for GPAC timescales, WebCodecs microseconds and GStreamer nanoseconds before declaring datetime storage safe.

## Explicit decisions / breaking-change gate

- Approve `IndexType` versus extending `DataType` and decide whether the public C++ Dataset accepts a tagged timestamp value or explicit typed overloads. Avoid three duplicate read/write implementations.
- Decide what happens to the existing `mpds::Timestamp` alias, `utils::Fraction` location and existing Cython declarations. Coordinate with [public-header cleanup](public-header-cleanup.md); no automatic compatibility layer.
- Confirm supported datetime precision and range, including dates before 1970, timezone offsets, overflow, and MP4/GStreamer clock limits.
- Establish whether the three index types are distinct logical domains (recommended), rather than implicitly interchangeable values within one Dataset.

## Validation

- Round-trip schema parsing/serialization for all three types; reject unknown and mismatched index types.
- Exact fractional timestamp preservation, including frame times such as `1001/30000` and values not exactly representable in a target track timescale.
- Datetime: UTC, timezone offsets, pre-epoch values, microseconds, invalid naive inputs and overflow; timedelta: negative/positive, multi-day values and precision bounds.
- Independent multitrack seeking, row/write ordering, read modes, batch and range iteration, plus MP4 nonzero origins and timescale conversion.
- Cython/Python interoperability with standard-library types and typing; C++ native and WASM builds. Ensure one common conversion path; no floating-point seconds.

**Not in scope:** Async MP4 I/O, format inference, codec API redesign or automatic timestamp generation.
