# Public-header audit — 30 October 2026

## Change / Reason

`include/mpds` contains supported public APIs only. All 16 current headers
were reviewed for live callers, compiler-required hooks, ownership contracts,
implementation leakage and obsolete compatibility entry points. The typed
video redesign supersedes the former polling session contract; no installed
alias or forwarding header preserves it.

| Header | Disposition |
| --- | --- |
| `codecs/av_codec.hpp` | Separate VideoDecoder/VideoEncoder, configuration, typed async-pull output, state, frames/chunks and async flush. No backend declarations or mixed buffer. |
| `codecs/bitstream.hpp` | Supported public MP4/codec representation conversions, CodecParameters and framing. Implementation lives with MP4. |
| `codecs/gstreamer.hpp` | Backend-selected plugins, advanced properties/device/CUDA context and typed factories; pipeline/caps/elements are private. No backend implementation class or image-output toggle. |
| `codecs/webcodecs.hpp` | Emscripten typed factories and supported encoder policy options. No host callback implementation or native mock. |
| `codecs/utils.hpp` | Explicit CPU I420 layout conversion for owning Images. Implementation lives with Image. No hidden transfers or colorspace conversion. |
| `container/mp4.hpp` | Supported samples/tracks, clocks, indexing, seeks, forked readers and metadata. GPAC handles, callback ABI, IOContext and backend state moved directly into mp4.cpp. |
| `dataset.hpp` | Public create/open, typed runtime codec factories, Image video/Bytes opaque rows, iteration/batch/metadata reads and close. No container constructor, test friendship, track hooks or metadata setters. |
| `metadata.hpp` | Structured schema, parsing, exact feature clocks and serialization. Parser ownership is necessary for DOM lifetime; JSON engines are existing explicit dependencies. |
| `datatypes/buffer.hpp` | Shared owning CPU/device memory, wrapping and views. Used by actual Tensor/Image/backend paths. |
| `datatypes/tensor.hpp` | Shape, dtype, signed strides, selection, transpose, explicit clone and equality support real image layouts and datatype users. |
| `datatypes/image.hpp` | Owning planes, geometry, pixel format, color and device are the raw-frame contract. No duplicate RawVideoInput. |
| `datatypes/value.hpp` | Dataset video uses Image; data uses Bytes. Tensor remains a real public datatype; typed data serialization is deferred. |
| `utils/fraction.hpp` | Storage-only constructor, validation on numeric use, exact parsing/conversion, canonical components, arithmetic and clocks. No mutable cache. |
| `utils/io.hpp` | Supported FileIO, MemoryFile and DiskFile ownership plus offset-based operations required by the container. |
| `utils/executor.hpp` | Native serial dispatcher, including Dataset's default executor. No backend/device policy. |
| `utils/task.hpp` | Public coroutine operations and template-required cancellation machinery. AsyncEvent moved to src/utils; it is not a public utility contract. |

Unused-in-this-tree accessors were not automatically treated as dead: public
external use and compiler-invoked coroutine hooks also matter. No GPAC SDK
include is required to parse any public header.

## Reference API rationale

[WebCodecs](https://www.w3.org/TR/webcodecs/#videodecoder-interface) separates
VideoDecoder and VideoEncoder, configuration from frames/chunks, and async
output from submission. MPDS adopts those boundaries and names, retaining
Fraction seconds and an optional native/container DTS extension.
[FFmpeg's send/receive API](https://ffmpeg.org/doxygen/8.0/group__lavc__encdec.html)
also separates compressed packets and uncompressed owning frames. These
references do not imply a new libavcodec backend.

## Validation / Performance

All 16 public headers pass individual C++20 compilation without GPAC SDK
include paths. Native targets and both C++ WASM fixtures build and link.
Seven short focused unit checks pass. The user then authorized extended native
and browser testing: all 17 native software tests pass, with 19 supported
checks passing per browser and unsupported HEVC skipped. The
[typed API report](typed-video-codecs.md) distinguishes full runs from targeted
fixture reruns. Hardware, sanitizers and benchmarks were not run for this
redesign. No performance improvement is claimed.

## Remaining / Next

This is a breaking source/API change. Rebuild and migrate consumers to typed
`try_receive()`/`wait_for_output()`, VideoFrame/Packet and Dataset Image values. Deferred
binding drafts are not maintained as compatibility layers. Validate actual
native/browser/hardware resource transitions and timestamp/picture identity
before claiming platform parity. No commit was created; the pre-existing GPAC
submodule edit is preserved.
