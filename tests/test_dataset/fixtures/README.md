# Golden MPDS datasets

These are committed integration fixtures, not protocol-test fixtures.
Both contain only **`sample_video`** (24 irregularly timed H.264 frames,
random RGB noise with frame markers; the v1 stream contains B-frame reordering) and
**`sample_data`** (11 sparse, nested Unicode JSON values). All timestamps
and logical source values come from `dataset_expected.json`.

| File | Writer | Generation project |
| --- | --- | --- |
| `dataset_v1.mpds.mp4` | Pinned original mpds-python v0 | `v1/` (Pixi) |
| `dataset_v2.mpds.mp4` | Current mpds-core `Dataset::create` | `v2/` (CMake) |

The Python v0 writer is loaded from an exact Git revision; `v1/pixi.lock`
pins its historical Python/PyAV dependencies. The v2 generator reuses the
current mpds-core CMake target and dependency environment, without a separate
lockfile. Each generator and all its generation specifications are contained
in its own subdirectory.

Regenerate explicitly, **never in normal build or CI**. The external manifest
is the oracle: video is lossy, so the test compares decoded frame markers
within tolerances and data/timestamps exactly. Binary H.264/MP4 hashes are
not required to be stable across different encoder executions.

`mpds-python` source-tree tests consume these same files directly; do not copy
the binaries or manifest into the Python repository. Core owns exhaustive
golden verification, while Python checks only that the binding opens both
versions and returns representative Python values. The shared multi-codec
MP4 used by codec/container tests lives under `tests/test_container/fixtures/`.
ArrayCodec has a standalone encode/decode roundtrip test without fixtures.

`dataset_av1_vfr.mpds.mp4` is a synthetic AV1 timing regression fixture with
six 160×128 `testsrc2` frames. Its timestamps are 0, 3/40, 1/10, 7/40, 1/5,
and 11/40 seconds. The alternating 75 ms and 25 ms intervals exercise variable
frame rate, including a seek to a noninitial sample. The source contains no
camera recordings.

Regenerate with stock FFmpeg:

```sh
ffmpeg -f lavfi -i testsrc2=size=160x128:rate=20 -frames:v 6 \
  -c:v libaom-av1 -cpu-used 8 -threads 1 -g 2 -lag-in-frames 0 \
  -video_track_timescale 10240 /tmp/av1-cfr.mp4
ffmpeg -i /tmp/av1-cfr.mp4 -c copy \
  -bsf:v 'setts=pts=N*512+mod(N\,2)*256:dts=N*512+mod(N\,2)*256' \
  -movflags use_metadata_tags \
  -metadata 'mpds_metadata={"version":"1.1.0","features":{"camera":{"type":"video/av1","index":0,"image.mode":"RGB"}}}' \
  dataset_av1_vfr.mpds.mp4
```
