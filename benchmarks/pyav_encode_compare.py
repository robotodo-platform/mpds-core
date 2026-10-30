"""PyAV/libx264 side of the packed-I420-to-MP4 encoding comparison."""

import argparse
import json
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


def run(raw_path, output_path, width, height, count, bframes):
    frame_size = width * height * 3 // 2
    source = Path(raw_path).read_bytes()
    if len(source) != count * frame_size:
        raise ValueError("raw input does not match specified frame count")

    container = av.open(output_path, "w", format="mp4")
    stream = container.add_stream("libx264", rate=25)
    stream.width, stream.height = width, height
    stream.pix_fmt = "yuv420p"
    stream.time_base = Fraction(1, 25)
    stream.codec_context.thread_count = 1
    stream.options = {
        "preset": "veryfast",
        "crf": "23",
        "x264-params": (
            f"bframes={bframes}:keyint=12:min-keyint=12:scenecut=0:open-gop=0"
        ),
    }
    packets = 0
    start = time.perf_counter_ns()
    try:
        for index in range(count):
            image = np.frombuffer(
                source, dtype=np.uint8,
                count=frame_size, offset=index * frame_size
            ).reshape((height * 3 // 2, width))
            frame = av.VideoFrame.from_ndarray(image, format="yuv420p")
            frame.pts = index
            frame.time_base = Fraction(1, 25)
            for packet in stream.encode(frame):
                container.mux(packet)
                packets += 1
        for packet in stream.encode():
            container.mux(packet)
            packets += 1
    finally:
        container.close()
    elapsed_us = (time.perf_counter_ns() - start) / 1000

    with av.open(output_path) as check:
        decoded = sum(len(packet.decode()) for packet in check.demux(check.streams.video[0]))
    if decoded != count or packets != count:
        raise RuntimeError("PyAV encoded wrong sample count")

    return {
        "backend": "PyAV/libx264",
        "version": av.__version__,
        "frames": count,
        "bframes": bframes,
        "encode_us_per_frame": elapsed_us / count,
        "output_bytes": Path(output_path).stat().st_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw")
    parser.add_argument("output")
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("frames", type=int)
    parser.add_argument("bframes", type=int, choices=(0, 2))
    args = parser.parse_args()
    print(json.dumps(run(args.raw, args.output, args.width, args.height,
                         args.frames, args.bframes), separators=(",", ":")))
