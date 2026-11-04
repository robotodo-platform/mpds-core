# Numeric validation audit — 3 November 2026

**Scope:** Production C++ under `include/mpds/` and `src/`; review of
integer-limit checks, type conversions, and validation duplicated across
Dataset, datatype, codec, container and I/O layers. Read-only audit: **no
runtime code changed**.

## Decision principle

Use types appropriate to the owning contract. Public image geometry and
MP4 dimensions are unsigned 32-bit quantities; GStreamer video caps store
`gint` values; GPAC samples/timescales and browser C callbacks have their
own ABI limits. Do not convert all public dimensions to `int` only to
remove a GStreamer guard. Perform any necessary range check **once, before
the narrowing conversion**, at the boundary that owns it. Reject invalid
data or representation mismatch once, rather than reenforcing the same
condition in every layer.

## Confirmed unnecessary or misplaced checks

| Location | Finding | Recommendation |
| --- | --- | --- |
| `src/datatypes/image.cpp:13-14` | For planar formats, `shape[0] / 3 * 2 == 0` and `> UINT32_MAX` are both impossible after requiring nonzero, divisible-by-three `shape[0] <= UINT32_MAX`. | Remove both expressions; retain rank, width parity and byte-shape checks. |
| `src/codecs/av_gstreamer/codec.cpp:1200-1218` | Private custom-pipeline encoder casts `config.width/height` to `int` **before** checking `> INT_MAX`. This is an actual ordering defect, not a useful guard in its current position. | Check before the first cast; keep exactly one check at the `GStreamerCaps::integers` boundary. |
| `src/codecs/av_gstreamer/codec.cpp:1333-1343` | `std::optional<unsigned> device` is artificially narrowed to `int` because `append_property` takes `int`, although `GStreamerProperty` already supports `int64_t` and `configure_element()` validates against the real `GParamSpec`. | Pass a nonnegative `int64_t` property and rely on the existing GObject type/range check; remove this standalone `INT_MAX` test. Retain the unsigned device-id API. |
| `src/codecs/av_webcodecs/codec.cpp:430-434` | The decoded RGBA payload check compares `expected` to nonnegative signed `size`; this equality already entails `expected <= INT32_MAX`. The explicit `expected > INT32_MAX` term adds nothing. | Keep positivity and exact payload-size equality; remove the implied range check. |
| `src/codecs/av_webcodecs/codec.cpp:584-605` | Encoder dimensions are limited to 16,384 each; RGBA payload is then at most 1,073,741,824 bytes, below `INT32_MAX`. The later `length > INT32_MAX` guard is unreachable for validated configuration. | Remove after confirming all browser-encoder construction paths use the same validated config. |
| `src/dataset.cpp:35-60` | `require_image_spec()` rejects unknown `PixelFormat` enum values again, though create first calls `spec.serialize()` (which already rejects them) and open obtains fields through validated `DatasetSpec::parse()`. | Remove the redundant enum-membership check if all callers remain behind those entrypoints; retain checks that enforce declared shape constraints. |

## Related actual bug

`src/codecs/av_gstreamer/codec.cpp:1380-1389` computes kilobits/s by
`(*config.bitrate + 999) / 1000`. Because `bitrate` is `uint64_t`,
addition can overflow **before** the signed-property limit check. Prefer
`bitrate / 1000 + (bitrate % 1000 != 0)` and validate against the final
GObject property type. The current `append_property(int)` signature also
preemptively rejects values that a plugin's `G_TYPE_UINT` property could
otherwise represent. Do not change effective accepted ranges without tests.

## Keep: real representation and contract checks

- `src/codecs/av_gstreamer/codec.cpp:1353-1359`: converting shared
  `VideoEncoderConfig::width/height` (`uint32_t`) into GStreamer
  `GStreamerCaps::integers` (`int/gint`) needs a bound check. The check in
  the **private injected pipeline** is a separate construction path, not
  a duplicate executed by the standard factory.
- `src/codecs/av_gstreamer/codec.cpp:130-165`: GObject accepts signed,
  unsigned, enum, flags and 64-bit property types. The width checks within
  the existing `int64_t`-to-`GValue` conversion and
  `g_param_value_validate()` protect actual plugin semantics; preserve
  them rather than truncating or accepting clamped values.
- `src/codecs/av_webcodecs/codec.cpp:368,552,560,638`: the JS-safe integer
  timestamp bound and `size_t`-to-`int` argument conversions of arbitrary
  codec buffers are real JavaScript/C ABI limits. Keep boundary checks.
  `browser_config()`'s `uint64_t`-to-`uint32_t` bitrate conversion is also
  real.
- `src/container/mp4.cpp`: MP4/GPAC timescales, sample lengths,
  sample indices, signed composition offsets and origin arithmetic have
  fixed-width storage constraints. Do not erase those checks by choosing a
  narrower **public** type; they belong at MP4 serialization boundaries.
- `src/utils/io.cpp`: `FileIO` uses `uint64_t` offsets, while in-memory
  buffers use `size_t` and C++ stream operations use signed
  `streamoff/streamsize`. Their range guards support both 32- and 64-bit
  targets; some will be constant-false on the current 64-bit host but are
  not globally dead code.
- `src/datatypes/tensor.cpp`: element-count, stride, offset and dtype
  arithmetic checks guard actual buffer access and overflow. Retain.
- `src/dataset.cpp:280-320`: schema/frame checks and timestamp preflight
  protect all-column validation before any write-side effect. The codec and
  container checks beneath them enforce independent contracts, so not every
  repeated-looking comparison is redundant.

## Implementation scope and validation gate

The straightforward cleanup is a few local edits, with boundary tests for
integer maxima and one multi-column write preflight regression. No general
`checked_cast` helper, new validation framework, public signed-width
migration, or compatibility branch is justified.

For the GObject property change, test both signed and unsigned plugin
properties (including out-of-range requests) so backend acceptance remains
intentional. The browser payload changes additionally require an Emscripten
compile and real-browser check when available. Report changes affecting
accepted codec configuration values as potential breaking behavior first.
