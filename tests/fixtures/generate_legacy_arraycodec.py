"""Generate a V1 MPDS fixture using mpds-python's *main-branch* MPDataset.

Run with the main-branch package first on PYTHONPATH, for example:

    mkdir -p /tmp/mpds-v1-main
    git -C ../../../mpds-python archive main packages/mpds | tar -x -C /tmp/mpds-v1-main
    PYTHONPATH=/tmp/mpds-v1-main/packages python generate_legacy_arraycodec.py

The checked-in MP4 is read by the core tests; those tests do not need Python.
Mirror the resulting .mpds.mp4 and .json files into
mpds-python/packages/mpds/_tests/fixtures/ for Python binding parity tests.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from mpds.dataset.stdv1 import MPDataset


SEED = 0x4D504453
DIRECTORY = Path(__file__).resolve().parent


def checksum(value: np.ndarray) -> str:
    # FNV-1a, over native-endian C-contiguous bytes to match the C++ Tensor.
    native = np.asarray(value).astype(value.dtype.newbyteorder("="), copy=False)
    digest = 0xCBF29CE484222325
    for byte in native.tobytes(order="C"):
        digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{digest:016x}"


def main() -> None:
    rng = np.random.default_rng(SEED)
    metadata = {
        "version": "1.1.0",
        "features": {
            # Deliberately neither alphabetical nor sorted by first timestamp.
            "signed_be": {
                "type": "application/vnd.mpds.arraycodec",
                "time_base": "1/1500",
                "lossless": True,
            },
            "camera": {
                "type": "video/h264",
                "time_base": "1/120",
                "ffmpeg.encoder_options": {
                    "g": "5",
                    "bf": "2",
                    "preset": "medium",
                    "crf": "21",
                    "x264-params": "b-adapt=0:bframes=2:keyint=5:min-keyint=5:scenecut=0",
                },
                "lossless": False,
            },
            "annotations": {
                "type": "application/json",
                "time_base": "1/300",
                "lossless": True,
            },
            "bytes": {
                "type": "application/vnd.mpds.arraycodec",
                "time_base": "1/600",
                "lossless": True,
            },
            "floats": {
                "type": "application/vnd.mpds.arraycodec",
                "time_base": "1/1000",
                "lossless": True,
            },
            "mask": {
                "type": "application/vnd.mpds.arraycodec",
                "time_base": "1/750",
                "lossless": True,
            },
        },
        "fixture": "deterministic-random-noise / interleaved-v1-arraycodec",
        "utf8_metadata": "帧 / π / 😀",
    }

    frames: list[tuple[Fraction, str, object]] = []
    for index in range(7):
        # F order + explicitly big-endian elements.
        signed = rng.integers(-31000, 31000, size=(5, 7), dtype=np.int16).astype(">i2").T
        frames.append((Fraction(13 + 29 * index, 1500), "signed_be", signed))

        # Sliced view with gaps between rows.
        pixels = rng.integers(0, 256, size=(10, 9), dtype=np.uint8)[::2, ::2]
        frames.append((Fraction(15 + 17 * index, 600), "bytes", pixels))

        # Negative stride; values must be encoded in C order.
        floats = rng.standard_normal((4, 9)).astype("<f4")[:, ::-1]
        frames.append((Fraction(7 + 43 * index, 1000), "floats", floats))

        bits = (rng.integers(0, 2, size=(11, 7), dtype=np.uint8) != 0)[::-2]
        frames.append((Fraction(9 + 31 * index, 750), "mask", bits))

    for index in range(5):
        frames.append((
            Fraction(3 + 19 * index, 300),
            "annotations",
            {
                "index": index,
                "label": f"噪声-{index} / 🧪",
                "samples": rng.integers(0, 1_000_000, size=5).tolist(),
                "nested": {"valid": index % 2 == 0, "offset": -index},
            },
        ))

    for index in range(8):
        picture = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        picture[8:24, 8:24, :] = 15 + 22 * index
        frames.append((Fraction(3 + 9 * index, 120), "camera", picture))

    # Cross-track order is mixed. Each individual feature remains monotonic.
    frames.sort(key=lambda entry: (entry[0], entry[1]))

    manifest: dict = {
        "source": "mpds-python/main:packages/mpds/dataset/stdv1.py",
        "seed": SEED,
        "features": metadata["features"],
        "samples": {name: [] for name in metadata["features"]},
    }
    path = DIRECTORY / "legacy_arraycodec.mpds.mp4"
    with MPDataset.create(path, metadata=metadata) as writer:
        for time, name, value in frames:
            entry: dict = {"time": f"{time.numerator}/{time.denominator}"}
            if isinstance(value, np.ndarray):
                entry.update(
                    shape=list(value.shape),
                    dtype=value.dtype.str,
                    fnv64=checksum(value),
                )
            else:
                entry["json"] = value
            manifest["samples"][name].append(entry)
            writer.append(data={name: value}, time=time)

    (DIRECTORY / "legacy_arraycodec.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Validate the fixture with its independent V1 reader as well, so a
    # regenerated fixture cannot silently lose tracks or reorder samples.
    replayed = {name: 0 for name in metadata["features"]}
    with MPDataset.open(path) as reader:
        for timestamp, name, value in reader.traverse():
            index = replayed[name]
            expected = manifest["samples"][name][index]
            assert timestamp == Fraction(expected["time"]), (name, index, timestamp)
            if isinstance(value, np.ndarray):
                assert checksum(value) == expected["fnv64"], (name, index)
            elif name == "annotations":
                assert value == expected["json"], (name, index)
            replayed[name] += 1
    assert replayed == {name: len(items) for name, items in manifest["samples"].items()}
    print(f"Wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
