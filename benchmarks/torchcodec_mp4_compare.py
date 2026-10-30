"""TorchCodec CPU RGB benchmark on the shared MPDS / PyAV H.264 source.

This is deliberately separate from the I420 MPDS/PyAV runner: TorchCodec
outputs RGB24 uint8, so RGB conversion/byte size are not identical.
Checks exact presentation times and, when provided, PyAV RGB CRC32 values.
"""

import argparse
import json
import statistics
import time
import zlib
from pathlib import Path

import torch
import torchcodec
from torchcodec.decoders import VideoDecoder


def decoder(path):
    return VideoDecoder(str(path), device="cpu", seek_mode="exact",
                        dimension_order="NHWC", num_ffmpeg_threads=1)


def check(frame, index, shape, crc=None):
    if tuple(frame.data.shape) != shape:
        raise RuntimeError(f"wrong RGB frame shape: {tuple(frame.data.shape)}")
    if abs(frame.pts_seconds - index / 25) > 0.0001:
        raise RuntimeError(f"wrong TorchCodec frame PTS for {index}: {frame.pts_seconds}")
    if crc is not None and zlib.crc32(frame.data.numpy().tobytes()) != crc:
        raise RuntimeError(f"TorchCodec RGB checksum mismatch for picture {index}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("--rgb-crc", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    requests = [int(line) for line in args.requests.read_text().splitlines() if line.strip()]
    expected = (json.loads(args.rgb_crc.read_text())
                if args.rgb_crc else None)
    trials = []
    for attempt in range(args.repeats):
        sequential = decoder(args.video)
        count = len(sequential)
        first = sequential.get_frame_at(0)
        shape = tuple(first.data.shape)
        if shape[-1] != 3:
            raise RuntimeError("TorchCodec CPU output was not RGB")
        if expected is not None and len(expected) != count:
            raise RuntimeError("reference frame count differs")
        begin = time.perf_counter_ns()
        for i in range(count):
            check(sequential.get_frame_at(i), i, shape,
                  expected[i] if expected is not None else None)
        seq_us = (time.perf_counter_ns() - begin) / (count * 1000)

        random_decoder = decoder(args.video)
        begin = time.perf_counter_ns()
        for i in requests:
            check(random_decoder.get_frame_at(i), i, shape,
                  expected[i] if expected is not None else None)
        random_us = (time.perf_counter_ns() - begin) / (len(requests) * 1000)
        trials.append({"sequential_rgb_us_per_frame": seq_us,
                       "random_exact_rgb_us_per_request": random_us})
    medians = {key: statistics.median(t[key] for t in trials)
               for key in trials[0]}
    data = {"backend": "TorchCodec", "version": torchcodec.__version__,
            "torch": torch.__version__, "frames": count,
            "requests": len(requests), "rgb_shape": shape,
            "thread_count": 1, "reference_rgb_crc_matched": expected is not None,
            "medians_us": medians, "trials": trials}
    result = json.dumps(data, indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
