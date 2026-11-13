# Fraction, datetime, timedelta and integer indexes — proposal

**Status:** Enhancement backlog (non-P0). **Priority:** P1. Design recorded; no implementation or public API expansion yet. Requires breaking-change review before implementation.

## Goal

Support four explicit logical Dataset index types — `fraction`, `datetime`, `timedelta`, `int` — without building four container/codec timestamp paths. Datetime and timedelta indexes declare an integer tick `precision`, which determines their default MP4 track timescale. An `int` index has the same seconds-based semantics as `fraction`, restricted to whole seconds. Keep exact rational seconds as the existing codec/container-facing representation.

## Current state

- `DatasetSpec::index` is `DataType::Fraction` by default (declared in `include/mpds/dataset.hpp`); schema parsing/validation in `src/dataset.cpp` rejects all other index types or additional index properties, and serialization hardcodes `"fraction"`.
- Public `mpds::Timestamp` aliases `utils::Fraction`; `Dataset::write/read/read_range/read_batch`, packets and track adapters currently use rational seconds.
- The separate Cython `mpds-python` PoC exports a custom `Fraction` wrapper and accepts only that wrapper; no native datetime/timedelta binding contract exists yet.
- MP4 per-track timescales and exact tick conversion already exist. The default is `1'000'000`, with an optional per-column `timescale` override. No change to the MP4 parser or codec representation is proposed.

## Contract timing decision

**Define the intended serialized schema shape in this TODO now; expose and accept it only when the enhancement is implemented.** The current `DatasetSpec`, Dataset timestamp methods, schema parser and writer remain fraction-only. Do not add speculative `IndexType` values, `precision` properties, C++ overloads or Python type annotations that claim runtime support without implementing the semantics. The existing `{"index":{"type":"fraction"}}` V2 schema stays valid; the future compatibility/version boundary is reviewed at implementation time.

The currently supported exact `Fraction` index plus optional per-column timescale already serves applications that need explicit timing, without pretending to support datetime/timedelta semantics.

## Proposed logical index contract (enhancement)

| Index | Serialized shape | Logical tick meaning | Default MP4 track timescale |
| --- | --- | --- | ---: |
| `fraction` | `{"type":"fraction"}` | Exact rational seconds | Existing `1,000,000` |
| `int` | `{"type":"int"}` | Signed 64-bit whole seconds, equivalent to `Fraction(value, 1)` | Existing `1,000,000` |
| `datetime` | `{"type":"datetime","precision":"s"}` | Signed ticks since Unix epoch (UTC) | `1` |
| `datetime` | `{"type":"datetime","precision":"ms"}` | Signed ticks since Unix epoch (UTC) | `1,000` |
| `datetime` | `{"type":"datetime","precision":"us"}` | Signed ticks since Unix epoch (UTC) | `1,000,000` |
| `datetime` | `{"type":"datetime","precision":"ns"}` | Signed ticks since Unix epoch (UTC) | `1,000,000,000` |
| `timedelta` | Same precision choices | Signed duration ticks | Same mapping |

Precision is a property of the `datetime` or `timedelta` Dataset index, **not each timestamp**; default track timescales follow from it, with existing explicit per-column overrides subject to exact representability. These timescales fit the MP4 32-bit track-timescale field. `int` uses the existing `fraction` default timescale and clock rules, but preserves an integer-only logical index API and returns integer index values. Logical datetime ticks are **absolute**: do not require a dataset-relative epoch in the public index model. Whether MP4 internally needs a media-timeline adjustment for interoperability must be established separately, without changing the logical values.

## Proposed design (not yet approved)

1. At implementation time, consider a dedicated `IndexType { Fraction, Datetime, Timedelta, Int }` for `DatasetSpec::index`, rather than advertising datetime/timedelta as arbitrary scalar column `DataType` variants. Do not add it prematurely.
2. Keep one codec/container-facing representation: exact rational seconds (`Fraction`). Convert `int` with `Fraction(value, 1)` and temporal index ticks with the precision-defined denominator at the Dataset boundary. Avoid duplicate codec/MP4 implementations or floating-point timestamps.
3. Use Python standard-library `int`, `fractions.Fraction`, timezone-aware `datetime.datetime` and `datetime.timedelta` for supported precision. For nanosecond resolution, investigate NumPy `datetime64`/`timedelta64` or another lossless representation; never silently truncate to Python's microsecond precision. Decide the corresponding C++ boundary contract only when implementing the feature.
4. Normalize offset-aware datetimes to UTC and reject naive datetimes, mixed index types and inexact/overflowing conversions. Define which logical timestamp types are returned from `read_range()` and Python iteration.
5. Audit large absolute Unix timestamps, negative timedelta values, mixed track timescales and the shared MP4 movie timescale; confirm which existing edit-list/origin logic preserves interoperability with ordinary video players. No unconditional relative-origin storage design is approved.

## Explicit decisions / breaking-change gate

- Approve `IndexType` versus extending `DataType` and decide whether the public C++ Dataset accepts a tagged index value or explicit typed overloads. Avoid four duplicate read/write implementations.
- `int` denotes whole seconds (not ordinal sample positions), using the same media clock as `fraction`; return signed integers for `int` indexes rather than changing their logical type to `Fraction`. Apply the existing representability and MP4 signed-time constraints, including negative-value limitations, pending future validation.
- Decide what happens to the existing `mpds::Timestamp` alias, `utils::Fraction` location and existing Cython declarations. Coordinate with [public-header cleanup](public-header-cleanup.md); no automatic compatibility layer.
- Confirm supported precision/range (`s`, `ms`, `us`, `ns`), pre-1970 timestamps, timezone offsets, large MP4 edit-list delays, movie timescale constraints, and GStreamer/WebCodecs clock limits.
- Establish whether the four index types are distinct logical domains (recommended), rather than implicitly interchangeable values within one Dataset.

## Validation

- Round-trip schema parsing/serialization for all four types; reject unknown and mismatched index types.
- Int: signed whole-second coordinates, including negative and large values, sparse/nonconsecutive values, duplicate handling, exact/previous reads and integer reconstruction after MP4 reopen; verify identical clock semantics to `Fraction(value, 1)` and existing negative-time restrictions.
- Exact fractional timestamp preservation, including frame times such as `1001/30000` and values not exactly representable in a target track timescale.
- Datetime: UTC, timezone offsets, pre-epoch values, all declared precisions, invalid naive inputs, direct absolute-tick preservation and overflow; timedelta: negative/positive, multi-day values and precision bounds.
- Check default track timescale for every precision, exact/invalid per-column overrides, large absolute timestamps and mixed track timescales against MP4 write, reopen, random read and external playback behavior.
- Independent multitrack seeking, row/write ordering, read modes, batch and range iteration, plus MP4 nonzero origins and timescale conversion.
- Cython/Python interoperability with standard-library types and typing; C++ native and WASM builds. Ensure one common conversion path; no floating-point seconds.

**Not in scope:** Async MP4 I/O, format inference, codec API redesign or automatic timestamp generation.
