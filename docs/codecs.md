# Encoders and decoders

Choose an encoder with `encoder` when creating a column, or a decoder with `decoder` when opening one. Configure them with `encoder_options` and `decoder_options`, respectively. Available video codecs depend on your platform and installed GStreamer plugins or browser support.

## Encoders

| Name (`encoder`) | Options (`encoder_options`) | Description | Known issues |
| --- | --- | --- | --- |
| `json` | None | Encodes JSON objects. | — |
| `arraycodec` | None | Encodes tensors. | CPU only. |
| `h264` | [GStreamer options](#gstreamer-options) | H.264 video encoding using an available encoder. | Encoder availability varies by platform. |
| `h265` | [GStreamer options](#gstreamer-options) | H.265/HEVC video encoding using an available encoder. | Not supported for encoding with WebCodecs. |
| `av1` | [GStreamer options](#gstreamer-options) | AV1 video encoding using an available encoder. | Not supported for encoding with WebCodecs. |
| `jpeg` | [GStreamer options](#gstreamer-options) | JPEG image encoding. | Requires a GStreamer JPEG encoder; not available with WebCodecs. |
| `gstreamer:` | [GStreamer options](#gstreamer-options) | Automatically chooses an available GStreamer video encoder. | The selected video format depends on installed plugins. |
| `gstreamer:x264enc` | [x264enc options](https://gstreamer.freedesktop.org/documentation/x264/index.html) | Software H.264 encoder. | Requires the x264 GStreamer plugin; CPU only. |
| `gstreamer:nvh264enc` | [nvh264enc options](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264enc.html) | Hardware-accelerated H.264 encoding on NVIDIA GPUs. | Requires compatible NVIDIA hardware, drivers, and plugins. |
| `gstreamer:nvv4l2h264enc` | [Jetson encoder options](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html) | Hardware-accelerated H.264 encoding on NVIDIA Jetson. | Jetson only. |
| `webcodecs:` | `key_frame_interval` (default: `30`) | H.264 video encoding in supported browsers. | Browser support varies; device selection is unavailable. |

## Decoders

| Name (`decoder`) | Options (`decoder_options`) | Description | Known issues |
| --- | --- | --- | --- |
| `json` | None | Decodes JSON objects. | — |
| `arraycodec` | None | Decodes tensors. | CPU only. |
| `h264` | [GStreamer options](#gstreamer-options) | H.264 video decoding. | Requires a compatible decoder. |
| `h265` | [GStreamer options](#gstreamer-options) | H.265/HEVC video decoding. | Platform and browser support varies. |
| `av1` | [GStreamer options](#gstreamer-options) | AV1 video decoding. | Platform and browser support varies. |
| `jpeg` | [GStreamer options](#gstreamer-options) | JPEG image decoding. | Not available with WebCodecs. |
| `gstreamer:` | [GStreamer options](#gstreamer-options) | Automatically chooses an available GStreamer video decoder. | Requires a compatible installed decoder. |
| `gstreamer:avdec_h264` | [avdec_h264 options](https://gstreamer.freedesktop.org/documentation/libav/avdec_h264.html) | Software H.264 decoder. | Requires GStreamer libav; CPU only. |
| `gstreamer:jpegdec` | [jpegdec options](https://gstreamer.freedesktop.org/documentation/jpeg/jpegdec.html) | Software JPEG decoder. | Requires the GStreamer jpeg plugin. |
| `gstreamer:avdec_mjpeg` | [avdec_mjpeg options](https://gstreamer.freedesktop.org/documentation/libav/avdec_mjpeg.html) | Software MJPEG decoder. | Requires GStreamer libav. |
| `gstreamer:nvh264dec` | [nvh264dec options](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264dec.html) | Hardware-accelerated H.264 decoding on NVIDIA GPUs. | Requires compatible NVIDIA hardware, drivers, and plugins. |
| `gstreamer:nvv4l2decoder` | [Jetson decoder options](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html) | Hardware-accelerated video decoding on NVIDIA Jetson. | Jetson only. |
| `webcodecs:` | None | H.264, H.265/HEVC, or AV1 decoding in supported browsers. | Browser codec support varies; device selection is unavailable. |

## GStreamer options

GStreamer accepts the properties supported by the selected encoder or decoder. See the [GStreamer plugin reference](https://gstreamer.freedesktop.org/documentation/) or run `gst-inspect-1.0 <element-name>` to see options for your installed plugin.

For encoders, MPDS also accepts `pixel_format` and `framerate` (for example, `30000/1001`) in `encoder_options`. Not every option is supported by every codec.
