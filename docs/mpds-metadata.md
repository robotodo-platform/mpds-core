# MPDS metadata (V2)

MPDS stores its logical Dataset schema as a UTF-8 JSON value under the MP4
file-level metadata key `mpds_metadata` (`mdta` namespace).

```json
{
  "version": "2.0.0",
  "index": {"type": "fraction"},
  "columns": {
    "some_camera": {
      "type": "image",
      "shape": [480, 640, 3],
      "pixel_format": "rgb24"
    },
    "some_state": {"type": "object"}
  }
}
```

`version`, `index`, and `columns` are required. Only the `fraction` index and
version `2.0.0` are accepted. Column names are object keys and must be nonempty
and unique. JSON object key order is not part of the format contract.

Each column has a string `type`: a scalar type (`bool`, integer, float,
`fraction`, `string`, `bytes`, or `object`), `image`, or `array`.
Images may additionally specify `shape` and/or `pixel_format` (`gray`,
`rgb24`, `yuv420p`, `nv12`). Arrays require `shape` and a primitive scalar
`dtype`. Shapes contain positive integer dimensions.

The schema describes logical data only. Track identity, timescales, codec
configuration, and device choices are not stored here. `Dataset::open()`
currently requires this metadata, and actual Dataset I/O supports image and
object columns; the remaining types can be represented in the schema but do
not yet have Dataset I/O support. Unknown fields and duplicate JSON keys are
rejected. The previous nested `type.name` and array-of-columns encoding is
not supported.
