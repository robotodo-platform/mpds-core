"""Native Python dict/list <-> C++ JSON object Dataset integration."""

import sys

import numpy as np

from mpds_core import DataType, Dataset, DatasetSpec, Fraction, ImageSpec, PixelFormat, TensorImage


def annotation():
    return {
        "label": "car",
        "confidence": 0.98,
        "tags": ["street", "vehicle"],
        "nested": {"visible": True, "occluded": False, "comment": None},
        "count": 42,
    }


def main(path):
    spec = DatasetSpec([
        ("camera", ImageSpec(shape=[8, 8], pixel_format=PixelFormat.GRAY8)),
        ("annotations", DataType.Object),
    ])
    writer = Dataset.create(path, spec)
    image = TensorImage(np.full((8, 8), 84, dtype=np.uint8), PixelFormat.GRAY8)
    writer.write(Fraction(0, 25), {"camera": image, "annotations": annotation()})
    writer.write(Fraction(2, 25), {"annotations": {"label": "bike", "objects": []}})
    writer.close()

    reader = Dataset.open(path)
    row = reader.read(Fraction(0, 25))
    assert row["annotations"] == annotation()
    assert int(np.asarray(row["camera"].tensor())[0, 0]) == 84
    assert reader.read(Fraction(1, 25)) == {}
    assert reader.read(Fraction(2, 25))["annotations"] == {"label": "bike", "objects": []}
    reader.close()


if __name__ == "__main__":
    main(sys.argv[1])
