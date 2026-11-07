"""Optional CUDA DLPack integration test (requires CuPy and an NVIDIA GPU)."""

import gc
import sys

import numpy as np
try:
    import cupy as cp
except ImportError:
    print("CuPy is not installed; skipping optional CUDA Python test")
    sys.exit(77)

from mpds_core import (
    ColumnCreateOptions,
    ColumnOpenOptions,
    Dataset,
    DatasetSpec,
    Device,
    DeviceType,
    Fraction,
    ImageSpec,
    PixelFormat,
    TensorImage,
)

class RecordingDLPack:
    """Verify the framework interchange actually receives a stream."""

    def __init__(self, value):
        self.value = value
        self.streams = []

    def __dlpack_device__(self):
        return self.value.__dlpack_device__()

    def __dlpack__(self, **kwargs):
        self.streams.append(kwargs.get("stream"))
        return self.value.__dlpack__(**kwargs)


def main(path):
    gpu = Device(DeviceType.CUDA, 0)
    spec = DatasetSpec([("video", ImageSpec([180, 320, 3], PixelFormat.RGB24))])
    writer = Dataset.create(
        path, spec, {"video": ColumnCreateOptions("gstreamer:nvh264enc", gpu)}
    )
    last_input = None
    input_pointer = None
    streams = []
    for frame in range(6):
        brightness = 40 + frame * 20
        if frame % 2:
            stream = cp.cuda.Stream(non_blocking=True)
            streams.append(stream)
            with stream:
                pixels = cp.full((180, 320, 3), brightness, dtype=cp.uint8)
        else:
            pixels = np.full((180, 320, 3), brightness, dtype=np.uint8)
        producer = RecordingDLPack(pixels) if frame % 2 else pixels
        image = TensorImage(producer, PixelFormat.RGB24)
        if frame % 2:
            assert producer.streams and producer.streams[0] > 2
            last_input = image
            input_pointer = pixels.data.ptr
        del pixels
        gc.collect()
        writer.write(Fraction(frame, 25), {"video": image})
    writer.close()

    reader = Dataset.open(path, {"video": ColumnOpenOptions("gstreamer:nvh264dec", gpu)})
    output = reader.read(Fraction(1, 25))["video"].tensor()
    assert output.__dlpack_device__() == (2, 0)
    exported = RecordingDLPack(output)
    cuda_pixels = cp.from_dlpack(exported)
    assert exported.streams and exported.streams[0] is not None
    for explicit_stream in (-1, 1, 2):
        capsule = output.__dlpack__(stream=explicit_stream, max_version=(1, 0))
        del capsule  # An unconsumed capsule must release its DLPack owner.
    try:
        output.__dlpack__(stream=0)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid CUDA DLPack stream 0 was accepted")
    for unsupported in ({"copy": True}, {"dl_device": (2, 1)}):
        try:
            output.__dlpack__(max_version=(1, 0), **unsupported)
        except BufferError:
            pass
        else:
            raise AssertionError(f"unsupported DLPack request accepted: {unsupported}")
    assert cuda_pixels.shape == (180, 320, 3)
    assert abs(int(cuda_pixels[0, 0, 0]) - 60) < 28
    last = cp.from_dlpack(reader.read(Fraction(5, 25))["video"].tensor())
    reader.close()
    del output
    gc.collect()
    assert abs(int(cuda_pixels[0, 0, 0]) - 60) < 28
    assert abs(int(last[0, 0, 0]) - 140) < 28
    assert last_input.tensor().__dlpack_device__() == (2, 0)
    assert cp.from_dlpack(last_input.tensor()).data.ptr == input_pointer
    nested = TensorImage(last_input.tensor(), PixelFormat.RGB24)
    assert cp.from_dlpack(nested.tensor()).data.ptr == input_pointer
    print("Python CUDA input/output DLPack round-trip succeeded")


if __name__ == "__main__":
    main(sys.argv[1])
