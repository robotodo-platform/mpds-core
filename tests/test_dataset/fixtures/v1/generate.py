# SPDX-License-Identifier: Apache-2.0
"""Regenerate the historical V1 golden file using the pinned mpds-python v0 writer.

Run through the environment defined by pixi.toml; never use current mpds-python.
"""

import json
import io
import os
import subprocess
import sys
import tempfile
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import av

GOLDEN = Path(__file__).resolve().parent.parent
MANIFEST = GOLDEN / "dataset_expected.json"
OUTPUT = GOLDEN / "dataset_v1.mpds.mp4"
V0_COMMIT = "b822c3bc85b86bdb1b8fad120084d5cae7e5b73c"


def historical_writer():
    """Import the exact original writer from Git, never from installed mpds."""
    repository = Path(os.environ.get(
        "MPDS_V0_REPO", Path(__file__).resolve().parents[4].parent / "mpds-python"
    ))
    archive = subprocess.check_output([
        "git", "-C", str(repository), "archive", "--format=zip",
        V0_COMMIT, "packages/mpds",
    ])
    temporary = tempfile.TemporaryDirectory(prefix="mpds-v0-golden-")
    with zipfile.ZipFile(io.BytesIO(archive)) as zipfile_archive:
        zipfile_archive.extractall(temporary.name)
    sys.path.insert(0, str(Path(temporary.name) / "packages"))
    from mpds.dataset.stdv1 import MPDataset
    return MPDataset, temporary


def video_frames(manifest):
    shape = manifest["sample_video"]["shape"]
    assert shape == [64, 96, 3]
    state = manifest["seed"]
    for entry in manifest["sample_video"]["samples"]:
        data = bytearray(np.prod(shape))
        for i in range(len(data)):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            data[i] = state >> 24
        image = np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()
        image[12:28, 12:28, :] = entry["marker"]
        yield Fraction(entry["time"]), image


def main():
    MPDataset, original_source = historical_writer()
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))
    video = source["sample_video"]
    data = source["sample_data"]
    metadata = {
        "version": "1.1.0",
        "features": {
            "sample_data": {
                "type": "application/json",
                "time_base": data["time_base"],
                "lossless": True,
            },
            "sample_video": {
                "type": "video/h264",
                "time_base": video["time_base"],
                "image.mode": "RGB",
                "lossless": False,
                "ffmpeg.encoder_options": {
                    "g": "8",
                    "bf": "2",
                    "preset": "medium",
                    "crf": "25",
                    "x264-params":
                        "b-adapt=0:bframes=2:keyint=8:min-keyint=8:scenecut=0:open-gop=1",
                },
            },
        },
        "fixture": "golden-v1",
        "unicode_metadata": "帧 / π / 😀",
    }
    samples = [
        (Fraction(item["time"]), "sample_data", item["json"])
        for item in data["samples"]
    ]
    samples.extend((timestamp, "sample_video", image)
                   for timestamp, image in video_frames(source))
    samples.sort(key=lambda sample: (sample[0], sample[1]))
    with MPDataset.create(OUTPUT, metadata=metadata) as writer:
        for timestamp, column, value in samples:
            writer.append(data={column: value}, time=timestamp)

    # Verify stored packet counts via the independent PyAV demuxer. The
    # historical MPDataset.traverse() has a final-video-frame omission and
    # must not become the oracle for the new reader.
    actual = {}
    for column, kind in (("sample_video", "video"), ("sample_data", "data")):
        with av.open(OUTPUT) as mp4:
            stream = getattr(mp4.streams, kind)[0]
            actual[column] = sum(packet.size > 0 for packet in mp4.demux(stream))
    expected = {
        column: len(source[column]["samples"])
        for column in ("sample_video", "sample_data")
    }
    assert actual == expected, (actual, expected)
    print(f"Wrote {OUTPUT}: {OUTPUT.stat().st_size} bytes")
    original_source.cleanup()


if __name__ == "__main__":
    main()
