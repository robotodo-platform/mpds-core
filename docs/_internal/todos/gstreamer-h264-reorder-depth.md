# TODO: GStreamer H.264 startup reorder depth and compliance mode

**Priority:** P0 — M2 performance parity, blocked by decoding correctness.
**Status:** Upstream investigation/report needed; no MPDS workaround approved.
**Owner:** GStreamer `gst-libav` (`avdec_h264`); verify upstream fix in MPDS.

## Problem

GStreamer's non-live `avdec_h264` defaults to `std-compliance=auto`, which
selects FFmpeg `strict` mode. On the measured B=0 H.264 fixture this delays
the first output until six input packets despite no B-frames. Switching to
`normal` reduces first output to one packet and improves CPU random-read
latency, but loses one frame on the B=2 fixture (127/128 output).

The native control isolates the failure to initial decoder reorder depth:
direct FFmpeg 9 with MP4-provided `video_delay=2` initializes
`has_b_frames=2` and returns 128/128 frames under `normal`; forcing
`has_b_frames=0` reproduces the 127/128 loss. GStreamer's decoder starts
without that reorder information. Changing thread count/mode, removing
`h264parse`, or restoring packet timestamps does not fix the loss.

See [full reproducer and evidence](../reports/torchcodec-parity-2026-11-07.md).

## Follow-up

- [ ] Submit a concise GStreamer `gst-libav` upstream bug report with the
  128-frame B=2 MP4 and standalone GStreamer/FFmpeg reproducers. File at
  https://gitlab.freedesktop.org/gstreamer/gstreamer/-/issues/new ; record
  the resulting issue URL here.
- [ ] Track whether upstream can initialize/infer the correct H.264 reorder
  depth before releasing the first frame, without conservative extra delay.
- [ ] Validate any upstream change on B=0 and B=2, multiple GOP structures,
  frame identity, exact PTS, sequential/random seeks, EOS and flush, and
  affected hardware/software decoder configurations.
- [ ] Rebenchmark warmed open + one random `co_await` read, warm random,
  sequential and concurrent CPU throughput against the existing baseline
  and TorchCodec before considering a default change.

**Constraint:** Keep production defaults unchanged until the correctness
gate passes. Do not add SPS/profile sniffing, private libav context access,
parallel decoder paths, or per-stream special cases as an MPDS workaround.
