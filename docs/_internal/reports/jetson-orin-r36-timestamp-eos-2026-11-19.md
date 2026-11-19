# Jetson AGX Orin R36.5: timestamp reconstruction and encoder EOS

**Tested:** 19 November 2026, `wr1-pc-0j`, Jetson AGX Orin,
Jetson Linux R36.5.0. System GStreamer is 1.20.3; the isolated MPDS build
uses GStreamer 1.28.9 and the installed NVIDIA `nvvideo4linux2` plugin
(reported version 1.14.0). These are **not** Orin NX R35.3.1 results;
see the [earlier investigation](jetson-orin-nx-r35-bframes.md).

Tests used the current uncommitted `mpds-core` timestamp cleanup and an
isolated remote build. No NVIDIA system files, firmware or production MPDS
checkouts were modified. A Pixi GStreamer runtime with explicitly exposed
NVIDIA plugins was used for MPDS integration; this is not a packaged
system-GStreamer deployment test.

## Confirmed behavior

| Check | Result |
| --- | --- |
| H.264 V4L2, B=0, CFR/VFR | MPDS Dataset MP4 write/read and frame/timestamp checks pass |
| H.264 V4L2, B=2, 20 CFR frames | MPDS MP4 round-trip passes with `h264timestamper` before `h264parse` |
| H.264 V4L2, B=2, 18 CFR frames | 17/18 encoded; MPDS correctly reports the shortfall |
| H.264 V4L2, B=2 with VFR | Unresolved: reordered DTS is nanosecond-rounded and not exactly representable at the MP4 track timescale |
| H.265 V4L2, B=2, 20 CFR frames | 20 exact input PTS, reordered DTS, decoded frame sequence and timestamps pass with `h265timestamper` |
| H.265 with `h265timestamper` disabled | Strict encoder PTS association fails |
| AV1 V4L2, 18 nonzero-origin VFR frames | MPDS encoder preserves 18 exact rational PTS; independent FFmpeg decodes 18/18 pictures with expected ordered pixel markers |
| Local x86 CPU AV1 VFR fixture | Core Dataset test passes with bundled `dav1ddec`: six exact timestamps, independent decoder sessions |

AV1 has **no compatible GStreamer timestamper in the tested runtime**;
the generic factory selection leaves its codec-provided timestamps alone.
The Orin AV1 test verifies the encoder and independent FFmpeg decoding, not
an Orin GStreamer AV1 decoder or a hardware AV1 Dataset read path.

## Timestamp defect and verified solution

An independent 18-frame `videotestsrc ! nvvidconv ! nvv4l2h264enc`
test with Main profile, B=2, two reference frames and GOP=8 showed:

| Observation | Encoder output | After `h264parse` |
| --- | ---: | ---: |
| Output packets | 17 | 17 |
| Distinct PTS | 17 | 13 |

`h264parse` changes PTS when output DTS is later than PTS. With
`h264timestamper` **before** `h264parse`, all 17 emitted pictures retain
distinct PTS, and the timestamper reconstructs DTS. Its output SEGMENT
records the large internal clock offset; the MPDS GStreamer backend
restores stream time using `gst_segment_to_stream_time_full()`.
Placing the timestamper after the parser does not recover the PTS.

The production change discovers timestampers using encoded caps and
GStreamer's ranked element factories (with compatibility handling for
GStreamer before 1.24). It is **not restricted to NVIDIA or H.264**.
Orin H.265 B=2 additionally passed a direct native codec round-trip;
disabling its timestamper reproduced the PTS-association failure. A
compatible timestamper must be installed for these results to apply.

The old first-output timestamp shift, fuzzy ±2 ns association and DTS
snapping were removed. Exact rational PTS are retained through the
nanosecond transport boundary. The separate VFR+B-frame DTS timescale
case is **not** fixed by timestamp reconstruction.

## Missing trailing B-frames: still open

The frame loss originates before the parser, timestamper and MP4 muxer.
Independent `gst-launch-1.0` elementary streams counted by FFprobe:

| Input length | NVIDIA B=0 | NVIDIA B=2, GOP=8 | Software x264 B=2 |
| ---: | ---: | ---: | ---: |
| 18 | 18 | **17** | 18 |
| 20 | 20 | 20 | 20 |

The NVIDIA GStreamer encoder logs `Handling frame 17` but never a matching
`gst_video_encoder_finish_frame` for the last picture in the 18-frame
case. It reports completed draining after
`V4L2_ENC_CMD_STOP` with `STOP_AT_GOP_END`. A debugger-only experiment
changed its STOP flags to zero; output was still 17/18. Forcing IDR,
changing max-performance or reference-frame settings also did not recover
the missing picture. GOP changes can affect which short streams are
complete, but are not a valid generic workaround.

This is an **upstream NVIDIA encoder/drain-path limitation**, not a missing
MPDS timestamp mapping. These tests do not isolate the precise NVIDIA
plugin, driver or firmware component responsible. Do not invent padding
frames or count incomplete output as a successful round-trip.

## Outstanding checks

- Resolve missing B-frame output at EOS independently of MPDS; test
  arbitrary lengths and incomplete GOPs, including H.265.
- Decide and validate a codec/container timebase policy for DTS with VFR
  and B-frame reordering. Never silently round exact MPDS sample timestamps.
- Validate factory discovery and relevant plugins in a consistent, deployable
  Jetson GStreamer installation. The system image lacks the tested
  `h264parse`, `h265parse` and codec timestamper elements.
- Recheck Thor R38.2.0 separately: Orin success does not establish the
  same timestamp fix on Thor's differently behaving V4L2 encoder.

**v1a0 gate:** Orin H.264 NVENC B=0 CFR/VFR remains the confirmed P0 path.
B-frame EOS and VFR+B-frame DTS are explicitly unresolved; HEVC/AV1 are
additional validated cases, not reasons to broaden P0.
