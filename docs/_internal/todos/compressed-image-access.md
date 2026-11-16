# Enhancement Proposal: Compressed Image Access

**Status:** Deferred — 3 November 2026

## Decision

Keep `Image` limited to `pixel_format()`, `width()`, `height()` and
`tensor()`. Use a single `PixelFormat` enum (`GRAY8`, `RGB24`, `YUV420P`, `NV12`)
with user-friendly `RGB` and `L` aliases. Do not add `ImageMode` or a separate
format/plane-access hierarchy. Backend implementations own CPU or device
storage; advanced DLPack/CUDA interoperability is a separate P1.5 enhancement,
not part of this proposal or the M1 parity gate.

## Deferred question

If compressed still-image passthrough becomes a real requirement (e.g. JPEG
bytes can be written or forwarded without decoding), evaluate whether
`Image` should expose `codec()` and `buffer()` **together**. Define the
contract first: codec identity, encoded vs decoded bytes, lifetime/ownership,
and behavior for uncompressed images. Do not introduce a generic `buffer()`
whose meaning varies silently by backend.

## Guardrails

- JPEG/PNG are compression formats, not pixel formats.
- Do not force hardware-native surfaces into CPU memory unless pixels are
  explicitly materialized or the selected codec backend requires a transfer.
- Validate native decoder/encoder paths and their performance before claiming
  zero-copy hardware support.
- No compatibility API, speculative JPEG implementation, or new abstraction
  until an actual compressed-image workflow justifies it.
