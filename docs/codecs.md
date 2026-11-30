# Encoders and decoders

Choose an encoder with `encoder` when creating a column, or a decoder with `decoder` when opening one. Configure them with `encoder_options` and `decoder_options`, respectively. Available video codecs depend on your platform and installed GStreamer plugins or browser support.

## Support levels

These levels describe **test coverage, not guaranteed codec availability or support**. Unavailable codecs may be skipped; functional regressions must fail.

| Level | Coverage policy |
| --- | --- |
| **Baseline** | Required round-trip coverage where available. |
| **Best effort** | Test on compatible hardware. |
| **Additional** | Optional coverage. |

## Encoders

| Name (`encoder`) | Support level | Options (`encoder_options`) | Description | Known issues |
| --- | --- | --- | --- | --- |
| `json` | Baseline | None | Encodes JSON objects. | — |
| `arraycodec` | Baseline | None | CPU tensor encoding. | — |
| `h264` | Baseline | None | H.264 video encoding using an available encoder. | — |
| `h265` | Baseline | None | H.265/HEVC video encoding using an available encoder. | — |
| `av1` | Baseline | None | AV1 video encoding using an available encoder. | — |
| `jpeg` | Additional | None | JPEG image encoding. | — |
| `gstreamer:` | Additional | GStreamer options[^gst-options] | Selects an encoder from installed GStreamer plugins. | — |
| `gstreamer:x264enc` | Baseline | [x264enc options](https://gstreamer.freedesktop.org/documentation/x264/index.html) | Software H.264 encoder. | — |
| `gstreamer:x265enc` | Baseline | [x265enc options](https://gstreamer.freedesktop.org/documentation/x265/index.html) | Software H.265 encoder. | — |
| `gstreamer:svtav1enc` | Baseline | [svtav1enc options](https://gstreamer.freedesktop.org/documentation/svtav1/index.html) | Software AV1 encoder. | — |
| `gstreamer:nvh264enc` | Best effort | [nvh264enc options](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264enc.html) | NVIDIA GPU H.264 encoder. | — |
| `gstreamer:nvv4l2h264enc` | Best effort | [Jetson encoder options](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html) | NVIDIA Jetson H.264 encoder. | — |
| `webcodecs:` | Additional | `key_frame_interval` (default: `30`) | Browser WebCodecs H.264 encoding; no explicit device selection. | — |

## Decoders

| Name (`decoder`) | Support level | Options (`decoder_options`) | Description | Known issues |
| --- | --- | --- | --- | --- |
| `json` | Baseline | None | Decodes JSON objects. | — |
| `arraycodec` | Baseline | None | CPU tensor decoding. | — |
| `h264` | Baseline | None | H.264 video decoding. | — |
| `h265` | Baseline | None | H.265/HEVC video decoding. | — |
| `av1` | Baseline | None | AV1 video decoding. | — |
| `jpeg` | Additional | None | JPEG image decoding. | — |
| `gstreamer:` | Additional | GStreamer options[^gst-options] | Selects a decoder from installed GStreamer plugins. | — |
| `gstreamer:avdec_h264` | Baseline | [avdec_h264 options](https://gstreamer.freedesktop.org/documentation/libav/avdec_h264.html) | Software H.264 decoder. | — |
| `gstreamer:avdec_h265` | Baseline | [avdec_h265 options](https://gstreamer.freedesktop.org/documentation/libav/avdec_h265.html) | Software H.265 decoder. | — |
| `gstreamer:dav1ddec` | Baseline | [dav1ddec options](https://gstreamer.freedesktop.org/documentation/dav1d/index.html) | Software AV1 decoder. | — |
| `gstreamer:avdec_mjpeg` | Additional | [avdec_mjpeg options](https://gstreamer.freedesktop.org/documentation/libav/avdec_mjpeg.html) | Software MJPEG decoder. | — |
| `gstreamer:nvh264dec` | Best effort | [nvh264dec options](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264dec.html) | NVIDIA GPU H.264 decoder. | — |
| `gstreamer:nvv4l2decoder` | Best effort | [Jetson decoder options](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html) | NVIDIA Jetson video decoder. | — |
| `webcodecs:` | Additional | None | Browser WebCodecs H.264, H.265, or AV1 decoding; no explicit device selection. | — |

[^gst-options]: GStreamer accepts properties supported by the selected plugin. See the [plugin reference](https://gstreamer.freedesktop.org/documentation/) or run `gst-inspect-1.0 <element-name>`. For encoders, MPDS also accepts `pixel_format` and `framerate` (e.g. `30000/1001`); availability varies by codec.
