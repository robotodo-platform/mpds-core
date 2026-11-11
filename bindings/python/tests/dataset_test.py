"""Python Dataset binding integration test."""

import sys
from pathlib import Path

import numpy as np

from mpds_core import (
    ColumnCreateOptions,
    ColumnOpenOptions,
    Dataset,
    DatasetSpec,
    Fraction,
    TensorImage,
    ImageSpec,
    PixelFormat,
)


def main(path: Path) -> None:
    encoder_options = ColumnCreateOptions(
        "gstreamer:x264enc", encoder_options={"bframes": "0"}
    )
    decoder_options = ColumnOpenOptions(
        "gstreamer:avdec_h264", decoder_options={"max-threads": "4"}
    )
    assert encoder_options.encoder_options == {"bframes": "0"}
    assert decoder_options.decoder_options == {"max-threads": "4"}

    assert PixelFormat.RGB == PixelFormat.RGB24
    assert PixelFormat.L == PixelFormat.GRAY8
    assert not hasattr(PixelFormat, "I420")
    assert not hasattr(PixelFormat, "Gray8")
    width = height = 64
    spec = DatasetSpec([("video", ImageSpec())])

    writer = Dataset.create(str(path), spec)
    for i in range(8):
        luma = 32 + 20 * i
        pixels = np.full((height, width, 3), luma, dtype=np.uint8)
        writer.write(Fraction(i, 25), {
            "video": TensorImage(pixels, PixelFormat.RGB)
        })

    try:
        writer.write(Fraction(8, 25), {
            "missing": TensorImage(pixels, PixelFormat.RGB)
        })
    except IndexError:
        pass
    else:
        raise AssertionError("unknown column accepted")
    writer.close()

    reader = Dataset.open(str(path))
    first = None
    for i in range(8):
        frame = reader.read(Fraction(i, 25))["video"]
        assert frame.width == width and frame.height == height
        assert frame.pixel_format == PixelFormat.RGB
        if i == 0:
            first = frame

    assert reader.read(Fraction(8, 25)) == {}
    reader.close()
    assert first is not None and first.width == width and first.height == height
    try:
        reader.read(Fraction(0))
    except RuntimeError:
        pass
    else:
        raise AssertionError("read after close accepted")

    print("Python Dataset/Image round-trip succeeded (8 video frames)")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "python-dataset-demo.mp4"))
