"""Run matched software H.264 encoding trials for MPDS and PyAV.

Input is the *same* preloaded planar I420 stream. Both paths write an MP4,
use x264 veryfast, one encoder thread, CRF/quality 23, keyint 12 and B=0/2.
Startup and raw-file loading are outside the timed encode+flush+commit region.
Encoder versions and container overhead differ; outputs need not be bit-identical.
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


def execute(argv):
    result = subprocess.run(argv, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def validate(path, frames, width, height, source):
    count, picture_error = 0, 0
    frame_bytes = width * height * 3 // 2
    with av.open(path) as container:
        for frame in container.decode(video=0):
            index = Fraction(frame.pts) * Fraction(frame.time_base) * 25
            if index.denominator != 1 or index != count:
                raise RuntimeError(f"invalid encode presentation timestamp {index}")
            image = frame.to_ndarray(format="yuv420p")
            if image.nbytes != frame_bytes:
                raise RuntimeError("incorrect decoded geometry")
            expected = np.frombuffer(
                source, dtype=np.uint8,
                count=width * height, offset=count * frame_bytes
            )
            actual = image.reshape(-1)[: width * height]
            picture_error += float(np.abs(
                actual.astype(np.int16) - expected.astype(np.int16)
            ).mean())
            count += 1
    if count != frames or picture_error / frames > 40:
        raise RuntimeError("encoded MP4 lost frames or severely degraded them")
    return picture_error / frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpds-binary", required=True)
    parser.add_argument("--input", required=True, help="Pre-generated planar I420")
    parser.add_argument("--workdir", default="build/pyav-encode")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--bframes", type=int, choices=(0, 2), default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output")
    args = parser.parse_args()
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    source = Path(args.input).read_bytes()
    frame_size = args.width * args.height * 3 // 2
    if len(source) != frame_size * args.frames:
        raise RuntimeError("invalid shared I420 source length")

    script = Path(__file__).with_name("pyav_encode_compare.py").resolve()
    results = {"MPDS": [], "PyAV": []}
    image_errors = {}
    for index in range(args.repeats):
        order = ("MPDS", "PyAV") if index % 2 == 0 else ("PyAV", "MPDS")
        for backend in order:
            output_path = workdir / f"{backend.lower()}-{index}.mp4"
            core_args = [
                str(args.input), str(output_path), str(args.width),
                str(args.height), str(args.frames), str(args.bframes),
            ]
            command = ([args.mpds_binary] if backend == "MPDS"
                       else [sys.executable, str(script)]) + core_args
            measured = json.loads(execute(command))
            if measured["frames"] != args.frames:
                raise RuntimeError("writer reported wrong picture count")
            image_errors[backend] = validate(
                output_path, args.frames, args.width, args.height, source
            )
            results[backend].append(measured)

    medians = {
        backend: {
            key: statistics.median(item[key] for item in items)
            for key in ("encode_us_per_frame", "output_bytes")
        }
        for backend, items in results.items()
    }
    report = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pyav": av.__version__,
        "ffmpeg": {key: list(value) for key, value in av.library_versions.items()},
        "width": args.width,
        "height": args.height,
        "frames": args.frames,
        "bframes": args.bframes,
        "repeats": args.repeats,
        "input": str(Path(args.input).resolve()),
        "medians": medians,
        "pyav_over_mpds_speed_ratio": (
            medians["PyAV"]["encode_us_per_frame"] /
            medians["MPDS"]["encode_us_per_frame"]
        ),
        "mean_luma_absolute_error": image_errors,
        "trials": results,
    }
    text = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
