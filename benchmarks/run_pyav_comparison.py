"""Repeat matched MPDS / PyAV low-level H.264 benchmarks.

Requires FFmpeg and a PyAV+NumPy Python interpreter. No Python bindings to
MPDS are used. Call this with the interpreter where PyAV is installed.
"""

import argparse
import json
import platform
import random
import statistics
import subprocess
import sys
from pathlib import Path
import av

METRICS = (
    "demux_us_per_packet",
    "sequential_i420_us_per_frame",
    "random_exact_i420_us_per_request",
)


def run(command):
    completed = subprocess.run(command, text=True, capture_output=True, check=True)
    return completed.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpds-binary", required=True)
    parser.add_argument("--video", help="Use an existing, 25-fps, single-track H.264 MP4")
    parser.add_argument("--workdir", default="build/pyav-compare")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--bframes", type=int, choices=(0, 2), default=2)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.frames < 20 or args.queries < 1 or args.repeats < 1:
        parser.error("frames >= 20 and positive query/repeat counts required")
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    if args.video:
        video = Path(args.video).resolve()
    else:
        video = workdir / f"h264-{args.width}x{args.height}-b{args.bframes}.mp4"
        if not video.exists():
            run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i",
                f"testsrc2=size={args.width}x{args.height}:rate=25",
                "-frames:v", str(args.frames), "-c:v", "libx264",
                "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-x264-params",
                f"bframes={args.bframes}:keyint=12:min-keyint=12:scenecut=0:open-gop=0",
                "-video_track_timescale", "25000", "-movflags", "+faststart",
                str(video),
            ])

    # PyAV can inspect a supplied MP4 even on an embedded device without
    # the FFmpeg command-line executables installed.
    with av.open(video) as probe:
        if len(probe.streams.video) != 1:
            raise RuntimeError("expected a single H.264 video stream")
        v = probe.streams.video[0]
        stream = {
            "nb_frames": v.frames,
            "width": v.width,
            "height": v.height,
            "codec_name": v.codec_context.name,
            "time_base": str(v.time_base),
        }
    count = int(stream["nb_frames"])
    if stream["codec_name"] != "h264" or stream["time_base"] != "1/25000":
        raise RuntimeError("benchmark requires H.264 with 1/25000 MP4 time base")

    requests = workdir / "requests.txt"
    draw = random.Random(0x53454544)
    requests.write_text(
        "".join(f"{draw.randrange(count)}\n" for _ in range(args.queries)),
        encoding="utf-8",
    )

    python_script = Path(__file__).with_name("pyav_compare.py").resolve()
    commands = {
        "MPDS": [args.mpds_binary, str(video), str(requests)],
        "PyAV": [sys.executable, str(python_script), str(video), str(requests)],
    }
    results = {"MPDS": [], "PyAV": []}

    # Alternate process order to reduce page-cache and CPU-frequency bias.
    # Each binary opens the same file, creates a fresh decoder per phase,
    # and times only the operation loops, not process or decoder startup.
    for trial in range(args.repeats):
        order = ("MPDS", "PyAV") if trial % 2 == 0 else ("PyAV", "MPDS")
        outputs = {backend: json.loads(run(commands[backend])) for backend in order}
        left, right = outputs["MPDS"], outputs["PyAV"]
        for field in ("frames", "requests", "width", "height", "packet_crc", "picture_crc"):
            if left[field] != right[field]:
                raise RuntimeError(f"{field} mismatch in trial {trial + 1}")
        for backend in order:
            results[backend].append(outputs[backend])

    medians = {
        backend: {
            key: statistics.median(r["metrics"][key] for r in runs)
            for key in METRICS
        }
        for backend, runs in results.items()
    }
    ratios = {key: medians["PyAV"][key] / medians["MPDS"][key] for key in METRICS}
    report = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pyav": results["PyAV"][0]["version"],
        "pyav_ffmpeg": results["PyAV"][0]["ffmpeg"],
        "video": str(video),
        "stream": stream,
        "queries": args.queries,
        "repeats": args.repeats,
        "seed": 0x53454544,
        "all_packet_and_picture_crc_match": True,
        "medians_us": medians,
        "speed_ratio_pyav_over_mpds": ratios,
        "trials": {
            backend: [r["metrics"] for r in runs]
            for backend, runs in results.items()
        },
    }
    result = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
