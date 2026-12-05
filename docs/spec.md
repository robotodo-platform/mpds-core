# MPDS Format Specification (V2)

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **MAY**, and **OPTIONAL** in this document are to be interpreted as described in [RFC 2119](https://www.ietf.org/rfc/rfc2119.txt).

## 1. Overview

MPDS stores independently indexed, multimodal data columns in an MP4 file. This specification defines MPDS-specific conventions; standard MP4 behavior is not redefined here.
This specification is intended for developers implementing conformant MPDS readers, writers, and related tooling.

## 2. Container Layout

An MPDS file **MUST** contain a UTF-8 JSON schema under the file-level `mdta` key `mpds_metadata`. 
Each declared column **MUST** correspond to exactly one MP4 track and **MUST** be identified by `trak/udta/name`. 

The `name` payload consists of four zero bytes followed by the UTF-8 column name, without a terminating NUL. Names **MAY** be empty but **MUST NOT** contain NUL; missing or ambiguous names cannot identify a column.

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

The `mpds_metadata` value **MUST** be a JSON object containing `version`, `index`, and `columns`. The schema contains only structural declarations; application metadata is separate.

### 3.1. Version

`version` **MUST** be a `major.minor.patch` string. 
In this specification, `major` **MUST** be `2`.

### 3.2. Index

`index` declares the logical index type.

`index.type` **MUST** be one of the following:

| Type | Meaning | Example declaration |
| --- | --- | --- |
| `fraction` | Exact rational seconds | `{"type":"fraction"}` |
| `int` | Integer-valued seconds | `{"type":"int"}` |
| `datetime` | Absolute UTC time | `{"type":"datetime","precision":"ms"}` |
| `timedelta` | Signed duration | `{"type":"timedelta","precision":"us"}` |

For `datetime` and `timedelta`, `precision` **MUST** be `s`, `ms`, `us`, or `ns`.

### 3.3. Columns

`columns` **MUST** be an object mapping column names to datatype declarations. Each declaration **MUST** have a `type`:

| Type | Value | Additional options |
| --- | --- | --- |
| `bool` | Boolean | — |
| `int8`, `int16`, `int32`, `int64` | Signed integer | — |
| `uint8`, `uint16`, `uint32`, `uint64` | Unsigned integer | — |
| `float32`, `float64` | Floating-point number | — |
| `fraction` | Rational number | — |
| `string` | Text | — |
| `bytes` | Binary data | — |
| `object` | Any JSON value | — |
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

For `tensor`, `shape` is an optional array of nonnegative integer dimensions (`[]` specifies a rank-zero tensor). `dtype` is optional and declares the element type: `bool`, signed or unsigned integer, floating-point, `fraction`, `string`, or `bytes`. `object`, `image`, and `tensor` are not element types. Omitted constraints impose no restrictions. The logical tensor schema does not mandate a particular storage or interchange interface.

Codec and track options are separate from the logical schema.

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

## 4. User Metadata

A file **MAY** additionally contain a UTF-8 JSON value under the file-level `mdta` key `mpds_userdata`. Its contents are opaque to MPDS.

## 5. Indexing

Conformant implementations **MUST** produce complete and accurate MP4 sample indexing tables (`stbl`) for every track they write.

Samples are indexed by their presentation timestamps, not decode timestamps or sample ordinals. Each column has its own timestamped samples. Columns **MAY** differ in frequency, start time, and sample count. Missing samples **MUST NOT** be synthesized.

**Illustration — sparse columns (logical view):**

| Index (`fraction`) | `sample_image` | `sample_tensor` | `sample_object` |
| --- | --- | --- | --- |
| `0` | Frame A | `[0.1, 0.2]` | `{"sample_field":true}` |
| `1/25` | Frame B | — | — |
| `2/25` | Frame C | `[0.3, 0.4]` | — |

## 6. Encoding

Each track **MUST** identify its encoding in the MP4 sample description (`stsd`). Samples **MUST** reference the description required to decode them, including any codec configuration changes.

The MP4 handler (`trak/mdia/hdlr`) identifies the track kind:

- **`vide` (video):** **MUST** use a standard MP4 sample entry for the codec, with any required decoder configuration. MPDS does not mandate a particular video codec.
- **`meta` (data):** **MUST** use a `urim` sample entry containing exactly one `uri ` FullBox with a nonempty, NUL-terminated absolute codec URI. The URI **MUST NOT** contain embedded NUL bytes. The entry **MAY** contain one `uriI` FullBox with codec initialization bytes.

**Example — data encoding:** `urn:ietf:rfc:8259` identifies JSON; a `sample_object` sample could contain `{"sample_field":true}`.

## 7. File Extension

The **RECOMMENDED** filename extension is `.mpds.mp4`. Other extensions do not affect format conformance.

## 8. Compatibility

Backward compatibility with MPDS V1 is **RECOMMENDED**, but not required for conformance.
