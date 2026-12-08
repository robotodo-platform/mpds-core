# Encoders and decoders

Choose an encoder with `encoder` when creating a column, or a decoder with `decoder` when opening one. Configure them with `encoder_options` and `decoder_options`, respectively. Available video codecs depend on your platform and installed GStreamer plugins or browser support.

## Object (`object`)

### Encoders

| Name (`encoder`) | Options (`encoder_options`) | Description | Known issues |
| --- | --- | --- | --- |
| `json` | None | Encodes JSON objects. | — |

### Decoders

| Name (`decoder`) | Options (`decoder_options`) | Description | Known issues |
| --- | --- | --- | --- |
| `json` | None | Decodes JSON objects. | — |

## Tensor (`tensor`)

### Encoders

| Name (`encoder`) | Options (`encoder_options`) | Description | Known issues |
| --- | --- | --- | --- |
| `arraycodec` | None | CPU tensor encoding. | — |

### Decoders

| Name (`decoder`) | Options (`decoder_options`) | Description | Known issues |
| --- | --- | --- | --- |
| `arraycodec` | None | CPU tensor decoding. | — |

## Image (`image`)

### Encoders

| Name (`encoder`) | Options (`encoder_options`) | Description | Known issues |
| --- | --- | --- | --- |
| `h264` | None | H.264 video encoding using an available encoder. | — |
| `gstreamer:x264enc` | [x264enc options](https://gstreamer.freedesktop.org/documentation/x264/index.html) | Software H.264 encoder. | — |
| `gstreamer:nvh264enc` | [nvh264enc options](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264enc.html) | NVIDIA GPU H.264 encoder. | — |
| `gstreamer:nvv4l2h264enc` | [Jetson encoder options](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html) | NVIDIA Jetson H.264 encoder. | — |
| `webcodecs:` | `key_frame_interval` (default: `30`) | Browser WebCodecs H.264 encoding; no explicit device selection. | — |
| `h265` | None | H.265/HEVC video encoding using an available encoder. | — |
| `gstreamer:x265enc` | [x265enc options](https://gstreamer.freedesktop.org/documentation/x265/index.html) | Software H.265 encoder. | — |
| `av1` | None | AV1 video encoding using an available encoder. | — |
| `gstreamer:rav1enc` | [rav1enc options](https://gstreamer.freedesktop.org/documentation/rav1e/index.html) | Preferred software AV1 encoder. | — |
| `gstreamer:svtav1enc` | [svtav1enc options](https://gstreamer.freedesktop.org/documentation/svtav1/index.html) | Software AV1 encoder (explicit selection only). | [VFR timestamp defect](https://github.com/robotodo-platform/mpds-core/issues/6) |
| `jpeg` | None | JPEG image encoding. | — |
| `gstreamer:` | GStreamer options[^gst-options] | Selects an encoder from installed GStreamer plugins. | — |

### Decoders

| Name (`decoder`) | Options (`decoder_options`) | Description | Known issues |
| --- | --- | --- | --- |
| `h264` | None | H.264 video decoding. | — |
| `gstreamer:avdec_h264` | [avdec_h264 options](https://gstreamer.freedesktop.org/documentation/libav/avdec_h264.html) | Software H.264 decoder. | — |
| `gstreamer:nvh264dec` | [nvh264dec options](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264dec.html) | NVIDIA GPU H.264 decoder. | — |
| `h265` | None | H.265/HEVC video decoding. | — |
| `gstreamer:avdec_h265` | [avdec_h265 options](https://gstreamer.freedesktop.org/documentation/libav/avdec_h265.html) | Software H.265 decoder. | — |
| `av1` | None | AV1 video decoding. | — |
| `gstreamer:dav1ddec` | [dav1ddec options](https://gstreamer.freedesktop.org/documentation/dav1d/index.html) | Software AV1 decoder. | — |
| `jpeg` | None | JPEG image decoding. | — |
| `gstreamer:avdec_mjpeg` | [avdec_mjpeg options](https://gstreamer.freedesktop.org/documentation/libav/avdec_mjpeg.html) | Software MJPEG decoder. | — |
| `gstreamer:` | GStreamer options[^gst-options] | Selects a decoder from installed GStreamer plugins. | — |
| `gstreamer:nvv4l2decoder` | [Jetson decoder options](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html) | NVIDIA Jetson video decoder. | — |
| `webcodecs:` | None | Browser WebCodecs H.264, H.265, or AV1 decoding; no explicit device selection. | — |

[^gst-options]: GStreamer accepts properties supported by the selected plugin. See the [plugin reference](https://gstreamer.freedesktop.org/documentation/) or run `gst-inspect-1.0 <element-name>`.
