# Jetson Orin NX R35.3.1 B-frame investigation

**Newer, separate platform result:** [Jetson AGX Orin R36.5.0, 19 November
2026](jetson-orin-r36-timestamp-eos-2026-11-19.md). That system passes H.264
and H.265 B-frame timestamp recovery using compatible upstream GStreamer
timestampers, but still loses trailing B-frames for some input lengths. It
does not retrospectively validate or fix the R35.3.1 irregular-picture
association issue documented below.

For platform/backend recommendations and the distinction between tested
standalone encoding and native Dataset validation, see the
[hardware compatibility table](../platforms.md#nvidia--jetson).

**Tested:** 29 October 2026. **Remote host:** `wr1-robo-7g`, accessed as
`unitree@fde1:d1e5:5656:8:3842:b892:71cd:5665`.
Device-tree model: **NVIDIA Orin NX Developer Kit** (`tegra234`).
Jetson Linux **R35.3.1**, kernel `5.10.104-tegra`, AArch64,
GStreamer **1.16.3**, NVIDIA `nvvideo4linux2` plugin **1.14.0**.

These are **standalone encoder, parser, muxer, and decoder tests**; they are
not native MPDS Dataset integration tests. Temporary probe scripts, the
compiled NVIDIA reference encoder, and generated media are on the device
under `/tmp/mpds_*` and `/tmp/mpds-*`. No system packages were installed
or modified, and no MPDS source or API was changed for this investigation.
The separate Thor R38.2.0 diagnosis is in
[Jetson Thor validation](jetson-thor-hardware-validation.md). Do not
conflate these different driver/plugin behaviors.

## Encoder availability

- `nvv4l2h264enc` is present and supports `num-B-Frames=0,1,2`.
- `nvh264enc` is **not installed** on this device.
- FFmpeg's `h264_omx` failed to initialize, and `h264_v4l2m2m` reported
  no valid encoding device in their tested configurations.
- Software `x264enc`/`libx264` is available as a correctness reference.
  A same-device `x264enc bframes=2 key-int-max=30` control test encoded
  and decoded **all 90/90 constant-rate** and **102/102 irregularly timed**
  pictures. The 102-picture MP4 had **zero decoded PTS mismatches** against
  the B=0 reference and **zero duplicated timestamps**. It is a verified
  **B-frame correctness fallback for these inputs**, not evidence of
  hardware throughput or a fix for the V4L2 backend.
- The tests use H.264 **High profile** (`profile=4`) and two reference
  frames. B-frame behavior is not evaluated under the default Baseline
  profile, which is not an appropriate B-frame configuration.

## Issue 1: incomplete trailing B-frame group is not drained

Synthetic `videotestsrc pattern=ball`, 640×480 I420 at 30 fps, converted
to NVMM NV12, `iframeinterval=30`, `num-Ref-Frames=2`, encoded with
`nvv4l2h264enc`, `h264parse`, and `qtmux`:

| Input pictures | B=0 decoded | B=1 decoded | B=2 decoded |
| ---: | ---: | ---: | ---: |
| 30 | 30 | 29 | 28 |
| 90 | 90 | 89 | 88 |
| 91 | 91 | 91 | 91 |
| 92 | 92 | 91 | 91 |
| 93 | 93 | 93 | 91 |

All pipelines exited successfully. Repeating the B=1/B=2 cases with
**raw H.264**, **Matroska**, and MP4 produced the **same frame counts**.
Changing the I-frame interval changes which input lengths are complete;
the missing pictures follow the final GOP's incomplete reference group.
Therefore the MP4 muxer is **not** responsible for this frame loss.

To test below GStreamer, NVIDIA's installed
`/usr/src/jetson_multimedia_api/samples/01_video_encode` sample was
built **in a temporary directory** and fed 90, 91, and 92 raw I420 frames
with `-p high -nbf 1|2 -nrf 2 -ifi 30`. Its ordinary end-of-input path
reproduced **exactly the same output counts**, even though it uses
`NvVideoEncoder` directly.

The sample's optional `--enc-cmd` path invoking
`V4L2_ENC_CMD_STOP` failed with a capture-plane **broken pipe** and a
segmentation fault. Trying both flag 1 (original sample) and flag 0
(in the temporary copy) failed. Neither is a validated drain strategy
on this stack. In **nonblocking mode**, ordinary EOS again produced
88/90 pictures at B=2. The nonblocking `--enc-cmd` experiment timed
out after 15 seconds and left only 80 readable pictures, so changing
the scheduling mode does not recover the missing tail.

The reference encoder also exposes
`NvVideoEncoder::setFramesToEncode()`, backed by
`V4L2_CID_MPEG_VIDEOENC_FRAMES_TO_ENCODE`. A second direct-hardware
comparison supplied the precise expected count using `-sf 0 -ef (N-1)`
and compared it against the native sample's unspecified-count mode.
Both modes produced **identical output counts** at N=90,91,92 for B=1/2:

| Input | B=1, unknown / declared count | B=2, unknown / declared count |
| ---: | ---: | ---: |
| 90 | 89 / 89 | 88 / 88 |
| 91 | 91 / 91 | 91 / 91 |
| 92 | 91 / 91 | 91 / 91 |

The driver therefore **does not drain the missing tail merely because
the caller declares the exact input length**. NVIDIA's
[R35.3.1 V4L2 encoder API documentation](https://docs.nvidia.com/jetson/archives/r35.3.1/ApiReference/group__V4L2Enc.html)
requires queueing a zero-`bytesused` output buffer and consuming
capture buffers until the zero-`bytesused` capture sentinel. The
native reference sample follows this sequence and receives the terminal
capture sentinel **after already dropping frames**. This supports a
lower-level driver/firmware drain defect on R35.3.1, rather than a
GStreamer EOS-forwarding or MP4-writing defect.

The encoder's `force-IDR` action was also tested near the last input
picture. Some B=1 runs became complete, but B=2 remained incomplete,
and some action timings stalled or produced an unfinished MP4. This
action is **not** a reliable fix.

**MPDS policy:** The R35.3.1 encoder's arbitrary-length B-frame EOS frame
loss is an **upstream data-completeness limitation**, not automatically
container corruption. MPDS must signal EOS and drain GStreamer normally,
then write **only the encoded packets actually returned**. It must never
invent samples or advertise omitted pictures as present. If the resulting
MPDS/MP4 file is structurally valid, independently decodable, and its
remaining sample timestamps and seeks are correct, a **clear user warning
about missing frames** is sufficient; this condition need not block
writing/reading the valid portion of the dataset.

Conversely, a successful EOS, writable MP4, or matching packet count is
**not** evidence that the output is semantically readable. The separate
irregular-PTS picture-association defect can make sample lookup or seeking
wrong; such an output does **not** qualify for warning-only treatment.
An observed packet shortfall should be reported with actual submitted
and emitted counts. A runtime warning is not yet implemented and must not
be claimed without a checked codec-layer reporting mechanism.

Picking a GOP interval that happens to place the last picture on a
reference boundary can make one *known-length* test complete, but is not
a general streaming or Dataset solution.

### Newer stack comparison (not an Orin upgrade test)

To check whether this behavior is universal to NVIDIA's V4L2 encoder
interface, the same **standalone** 320×240 I420, 30-fps, NVMM NV12,
`num-Ref-Frames=2`, GOP 30 reproduction was run
on the separately accessible **Jetson AGX Thor R38.2.0** device.
Both platforms use NVIDIA's `nvvideo4linux2` plugin version **1.14.0**,
but their underlying Jetson Linux branches and GPUs differ.

| Input pictures | Orin NX R35.3.1 B=1 | Orin NX R35.3.1 B=2 | Thor R38.2.0 B=1 | Thor R38.2.0 B=2 |
| ---: | ---: | ---: | ---: | ---: |
| 90 | 89 | 88 | **90** | **90** |
| 91 | 91 | 91 | **91** | **91** |
| 92 | 91 | 91 | **92** | **92** |

The Thor encoder **actually emitted B-coded pictures** (for N=90,
42 B pictures with B=1 and 55 with B=2), and independent local FFmpeg
decoding counted the full requested number of pictures in all tests.
These raw elementary-stream results exclude container timing effects.
The 90- and 92-frame tests were repeated with both
`profile=2` (**Main**) and `profile=4` (**High**) on **both** devices:
all eight Orin tests retained the same losses, and all eight Thor tests
retained all pictures, including genuine B-coded pictures. The
cross-platform result is **not** caused by using different H.264
profiles.

This is evidence of improved EOS behavior in a *different hardware +
software combination*, **not proof of an Orin NX firmware fix**.
Thor R38.2.0 has a separate, already documented **incorrect B-frame
presentation timestamp** problem. A frame-count pass is not sufficient
for MPDS.

As of 29 October 2026, NVIDIA lists both
[Jetson Linux 36.5.2 (JetPack 6.2.3)](https://developer.nvidia.com/embedded/jetpack-archive)
and [39.2.1 (JetPack 7.2.1)](https://developer.nvidia.com/embedded/jetpack/downloads)
as supporting Orin NX. A follow-up should test this exact matrix on
an **Orin NX actually booted under an updated BSP**, starting with a
separate/test deployment image, and then check irregular PTS, MP4
round-trips and independent Dataset seeking. These upgraded Orin
configurations have **not yet been tested**, and the currently running
Unitree R35.3.1 image was not modified or reflashed.

For deployment planning, NVIDIA's
[JetPack 6.2.3 announcement](https://forums.developer.nvidia.com/t/jetpack-6-2-3-jetson-linux-36-5-2-is-now-live/379872)
identifies R36.5.2 as a production release for the Orin family.
Testing that branch first is less disruptive to the software stack than
immediately moving to JetPack 7.2.1, but either branch requires an
actual compatible booted BSP/driver/firmware image for a meaningful
NVENC comparison; changing only the userspace plugin cannot establish
which layer fixed EOS.

A [2022 NVIDIA forum report](https://forums.developer.nvidia.com/t/occasionally-nvv4l2h265enc-drops-the-last-frame/224029)
describes a related but intermittent NVIDIA encoder last-frame loss,
with an NVIDIA response in April 2024 saying that it was fixed in
the latest version. The reporter's discrete GPU/DeepStream environment
is **not the same** as this deterministic Orin NX B-group issue.

## Issue 2: original timestamps can be assigned to the wrong picture

A separate test generated **102 irregularly timed pictures** by dropping
every seventh source picture and transcoding with the declared 30 fps
caps. Against a B=0 reference:

| Original-input encoding | B=1 | B=2 |
| --- | ---: | ---: |
| Submitted pictures | 102 | 102 |
| Decoded pictures | 102 | 100 |
| Decoded PTS mismatches vs B=0 (surviving positions) | 17 | 17 |
| Duplicate decoded PTS values | 2 | 1 |
| Surviving decoded picture-order mismatches | 0 | 0 |

Direct GStreamer pad probes **before and after** `nvv4l2h264enc`, and
after `h264parse`, showed the expected *set* of PTS values for surviving
frames. However the encoded packet PTS can be associated with a
**different decoded picture** across input gaps. Merely comparing sorted
timestamps misses this error. The packet-position/picture comparison
and independently decoded content exposed the mismatch.

This is consistent with the GStreamer V4L2 encoder's frame-matching
limitations discussed in the
[NVIDIA nearest-PTS investigation](https://forums.developer.nvidia.com/t/nvv4l2h264enc-returns-frames-in-wrong-order-when-pts-doesnt-align-with-framerate/257363).
The newer plugin's `copy-timestamp` control is **absent** from this
R35.3.1 encoder; improvements on other JetPack/DeepStream versions
must not be assumed available here.

## Experimental codec-boundary PTS/DTS reconstruction

An ephemeral **Python/GStreamer pad-probe** prototype was tested, **not
integrated into MPDS**:

1. Retain each original input picture PTS by its presentation index.
2. Supply a regular, monotonically increasing **synthetic PTS** to the
   V4L2 encoder, at the negotiated frame interval.
3. Map each encoded buffer's synthetic PTS back to the corresponding
   original picture's PTS.
4. Reconstruct **DTS independently** using the original input timestamp
   sequence in encoded **decode order**. Do not set DTS equal to PTS or
   overwrite it with a fixed-step sequence.

This explicitly keeps picture identification and decoding time separate.
**Restoring only PTS did not work**: `qtmux` produced MP4 edit-list
metadata that caused FFmpeg to flag 14 of the 102 samples for discard,
even though the extracted H.264 elementary stream was bit-for-bit
identical and decoded all 102 frames. Restoring DTS from the original
decode-order timestamp grid eliminated this discard behavior in the
tested files.

With the reconstruction and controlled complete final GOPs:

| Validated property | B=1, GOP 31 | B=2, GOP 34 |
| --- | ---: | ---: |
| Submitted / encoded / decoded pictures | 102 / 102 / 102 | 102 / 102 / 102 |
| MP4 discard-flagged samples | 0 | 0 |
| Decoded PTS mismatches against reference | 0 | 0 |
| Picture-identity/order mismatches against reference | 0 | 0 |
| Random MP4 seek-picture mismatches (13 targets) | 0 | 0 |

The seek tests included irregular gaps and near-end pictures, using
independent FFmpeg seeks and decoded pixel comparisons. Exact PTS equality
was checked at FFprobe's printed precision, not at arbitrary rational
time-base precision.

**This is evidence of a possible AV-layer timestamp solution, not an
approved production workaround.** Input PTS/DTS reconstruction needs
adversarial tests for offsets, different time bases, unknown frame counts,
separate GOPs, independent tracks, streaming, and native
`MPDataset`/GPAC exact sample seeking. In particular, B=2 GOP 34 was
chosen to make this **102-picture** example end on a complete reference
group; it does **not** repair arbitrary EOS. A syntactically writable MP4
is not enough to declare MPDS correctness.

## Reproduce the original EOS failure

```sh
for b in 0 1 2; do
  gst-launch-1.0 -e -q videotestsrc num-buffers=90 pattern=ball ! \
    'video/x-raw,width=640,height=480,framerate=30/1,format=I420' ! \
    nvvidconv ! 'video/x-raw(memory:NVMM),format=NV12' ! \
    nvv4l2h264enc profile=4 num-B-Frames=$b num-Ref-Frames=2 \
      iframeinterval=30 insert-sps-pps=true ! \
    h264parse ! qtmux ! filesink location=/tmp/orin-b$b.mp4
  ffprobe -v error -select_streams v:0 \
    -show_entries stream=nb_frames,has_b_frames -of compact /tmp/orin-b$b.mp4
done
```

### Lower-level NVIDIA reference sample (without GStreamer encoding)

Build the matching Jetson Multimedia API `samples/01_video_encode` reference
application for the booted BSP. The commands below use GStreamer **only to
generate raw input data**; encoding is performed by `NvVideoEncoder`
through the sample executable, not `nvv4l2h264enc`:

```sh
ENC=/path/to/jetson_multimedia_api/samples/01_video_encode/video_encode
mkdir -p /tmp/orin-eos-repro
for n in 90 91 92; do
  gst-launch-1.0 -e -q videotestsrc num-buffers=$n pattern=ball ! \
    'video/x-raw,width=320,height=240,framerate=30/1,format=I420' ! \
    filesink location=/tmp/orin-eos-repro/in$n.yuv
  for b in 1 2; do
    "$ENC" /tmp/orin-eos-repro/in$n.yuv 320 240 H264 \
      /tmp/orin-eos-repro/n${n}b${b}.h264 \
      -p high -nbf "$b" -nrf 2 -ifi 30
    ffprobe -v error -select_streams v:0 -count_frames \
      -show_entries stream=nb_read_frames -of csv=p=0 \
      /tmp/orin-eos-repro/n${n}b${b}.h264
  done
done
```

On the tested R35.3.1 Orin NX, this produced **89/88**, **91/91**,
and **91/91** decoded frames for the respective 90, 91, and 92 inputs
(B=1/B=2). All processes reported successful completion. Supplying
`-sf 0 -ef $((n-1))` did not change the results. A corrected upstream
encoder must produce **N/N** without inserting extra pictures or hiding
output samples.

## Next gates

1. Test **actual updated Orin NX BSP/firmware** (R36.5.2 and/or R39.2.1)
   on a separate test deployment. Retain the original no-padding
   90/91/92-picture B=1/B=2 matrix; check the driver EOS sentinel and
   independently decode all emitted pictures. If still failing, report
   the native `NvVideoEncoder` reproduction upstream to NVIDIA.
   Do not depend on GOP alignment, synthetic invisible reference
   pictures, MP4 edit-list hiding, or unreliable force-IDR calls.
   This is upstream follow-up, **not a prerequisite** for accepting
   an otherwise independently validated, readable file with an explicit
   missing-frame warning.
2. If pursuing codec-boundary reconstruction, implement it **only in the
   AV backend after reviewing the codec API**, with independent per-picture
   timestamp identity and seek tests; do not leak it into Dataset or MP4
   container or use an MP4-only timestamp patch.
3. Verify native Orin `MPDataset`/GPAC behavior and multi-track seeking
   after both blockers are resolved. The current tests establish standalone
   encoder behavior, **not** full Orin Dataset acceleration support.

No performance benchmark was run: this investigation was exclusively
about correctness. No repository source changes or commits were made as
part of the hardware experiments.
