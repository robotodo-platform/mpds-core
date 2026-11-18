# MPDS Format Specification (V2)

## 1. Overview

MPDS stores independently indexed, multimodal data columns in an MP4 file. This specification defines MPDS-specific conventions; standard MP4 behavior is not redefined here.

## 2. Container Layout

An MPDS file **MUST** contain a UTF-8 JSON schema under the file-level `mdta` key `mpds_metadata`. Each declared column **MUST** correspond to exactly one MP4 track, identified by `trak/udta/name` rather than its track position or ID. Additional undeclared tracks **MAY** exist.

The `name` payload consists of four zero bytes followed by the UTF-8 column name, without a terminating NUL. Names **MAY** be empty but **MUST NOT** contain NUL; missing or ambiguous names cannot identify a column. Track handlers identify video (`vide`) or data (`meta`); sample descriptions identify the encoding.

**Illustration — MP4 container structure:**

```mermaid
flowchart TD
    F["MP4 file"] --> M["moov/udta/meta: mpds_metadata schema"]
    F --> T["moov/trak: one track per column"]
    F --> D["mdat: encoded sample data"]
    T --> N["trak/udta/name: column identity"]
    T --> H["trak/mdia/hdlr: vide or meta"]
    T --> C["trak/mdia/minf/stbl/stsd: codec"]
    T --> S["trak/mdia/minf/stbl: sample indexing"]
```

## 3. Metadata

The `mpds_metadata` value **MUST** be a JSON object containing:

- `version`: a `major.minor.patch` string; this specification defines V2.
- `index`: the logical index declaration (Section 4).
- `columns`: an object mapping column names to datatype declarations.

Each column declaration **MUST** have a `type`:

| Type | Value | Additional options |
| --- | --- | --- |
| `bool` | Boolean | — |
| `int8`, `int16`, `int32`, `int64` | Signed integer | — |
| `uint8`, `uint16`, `uint32`, `uint64` | Unsigned integer | — |
| `float32`, `float64` | Floating-point number | — |
| `fraction` | Rational number | — |
| `string` | Text | — |
| `bytes` | Binary data | — |
| `object` | Structured data | — |
| `image` | Raster image | `shape`, `format` |
| `tensor` | Multidimensional array | `shape`, `dtype` |

For `image`, `shape` and `format` are independently optional. If `shape` is provided, height and width **MUST** be positive. When `format` is specified, the following shapes apply:

| `format` | `shape` | Constraints |
| --- | --- | --- |
| `gray` | `[height, width]` | Grayscale |
| `rgb24` | `[height, width, 3]` | Three RGB channels |
| `yuv420p` | `[height, width]` | Height and width **MUST** be even |
| `nv12` | `[height, width]` | Height and width **MUST** be even |

Without `format`, `shape` **MAY** be `[height, width]` or `[height, width, 3]`.

For `tensor`, `shape` is an optional array of nonnegative integer dimensions (`[]` specifies a rank-zero tensor). `dtype` is optional and declares the element type: `bool`, signed or unsigned integer, or floating-point type from the table above. Omitted constraints impose no restrictions.

The root, `index`, and column declarations **MAY** contain arbitrary JSON `user_data`. Codec and track options are separate from the logical schema.

**Example — metadata:**

```json
{
  "version": "2.0.0",
  "index": {"type": "fraction"},
  "columns": {
    "sample_image": {"type": "image", "shape": [480, 640, 3], "format": "rgb24"},
    "sample_tensor": {"type": "tensor", "dtype": "float32"},
    "sample_object": {"type": "object"}
  }
}
```

## 4. Indexing

`index.type` **MUST** be one of the following logical index types:

| Type | Meaning | Example declaration |
| --- | --- | --- |
| `fraction` | Exact rational seconds | `{"type":"fraction"}` |
| `int` | Integer-valued seconds | `{"type":"int"}` |
| `datetime` | Absolute UTC time | `{"type":"datetime","precision":"ms"}` |
| `timedelta` | Signed duration | `{"type":"timedelta","precision":"us"}` |

For `datetime` and `timedelta`, `precision` **MUST** be `s`, `ms`, `us`, or `ns`. The index declaration specifies the logical coordinate type, not sample ordinals or a list of timestamps.

Each column has its own timestamped samples. Columns **MAY** differ in frequency, start time, and sample count. Missing samples **MUST NOT** be synthesized.

**Illustration — sparse columns (logical view):**

| Index (`fraction`) | `sample_image` | `sample_tensor` | `sample_object` |
| --- | --- | --- | --- |
| `0` | Frame A | `[0.1, 0.2]` | `{"ready":true}` |
| `1/25` | Frame B | — | — |
| `2/25` | Frame C | `[0.3, 0.4]` | — |

At `1/25`, exact lookup finds only Frame B; previous-sample lookup also returns the preceding `sample_tensor` and `sample_object` values.

## 5. Encoding

Video tracks use standard MP4 video sample descriptions. Data tracks use a `urim` sample entry with a `uri ` box containing a NUL-terminated absolute codec URI and optional `uriI` initialization data.

For example, `urn:ietf:rfc:8259` identifies JSON; a `sample_object` sample could contain `{"ready":true}`.

## 6. File Extension

The recommended filename extension is **`.mpds.mp4`**. Other extensions do not affect format conformance.

## 7. Compatibility

V1 uses legacy metadata and track-index bindings. V2 uses the schema and track-name bindings specified here.

Implementations **SHOULD** support reading earlier MPDS versions, but backward compatibility is **not required**. Unsupported versions **MUST NOT** be silently interpreted as another version.
