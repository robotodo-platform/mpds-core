"""Compare Dataset and TorchCodec CPU decoding on identical H.264 MP4s.

Usage: build/torchcodec-venv/bin/python benchmarks/torchcodec_compare.py build/bench/mpds_dataset_bench
Requires torch and torchcodec. Encode, mixed metadata, and JSON/Tensor workloads
have no directly comparable TorchCodec VideoDecoder operation.
"""

import argparse
import json
import os
import re
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from torchcodec.decoders import VideoDecoder


def timed(decoder, indices, profile=None):
    start = time.perf_counter_ns()
    for index in indices:
        if profile is not None:
            usage_before = resource.getrusage(resource.RUSAGE_SELF)
            cpu_before = time.process_time_ns()
            wall_before = time.perf_counter_ns()
        frame = decoder.get_frame_at(index)
        if profile is not None:
            wall_ns = time.perf_counter_ns() - wall_before
            cpu_ns = time.process_time_ns() - cpu_before
            usage_after = resource.getrusage(resource.RUSAGE_SELF)
            profile.append((wall_ns, cpu_ns,
                            usage_after.ru_nvcsw - usage_before.ru_nvcsw,
                            usage_after.ru_nivcsw - usage_before.ru_nivcsw))
        if tuple(frame.data.shape) not in ((3, 64, 64), (64, 64, 3)):
            raise ValueError(f"unexpected decoded image shape: {frame.data.shape}")
        if abs(frame.pts_seconds - index / 25) > 0.001:
            raise ValueError(f"frame {index} has unexpected PTS {frame.pts_seconds}")
    return (time.perf_counter_ns() - start) / len(indices)


def timed_batch(decoder, indices):
    start = time.perf_counter_ns()
    frames = decoder.get_frames_at(indices)
    elapsed = time.perf_counter_ns() - start
    if len(frames.data) != len(indices) or tuple(frames.data.shape[1:]) != (64, 64, 3):
        raise ValueError("TorchCodec batch returned unexpected image dimensions")
    for pts, index in zip(frames.pts_seconds.tolist(), indices):
        if abs(pts - index / 25) > 0.001:
            raise ValueError("TorchCodec batch returned frames out of order")
    return elapsed / len(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="Release mpds_dataset_bench executable")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1,
                        help="TorchCodec FFmpeg worker threads (default 1; 0=auto)")
    parser.add_argument("--mpds-threads", type=int, default=4,
                        help="MPDS avdec_h264 workers (default 4; 0=auto)")
    parser.add_argument("--profile", action="store_true",
                        help="Measure individual request CPU/wall time and context switches")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.threads < 0 or args.mpds_threads < 0:
        parser.error("decoder thread counts must be nonnegative")
    executable = args.benchmark.resolve()
    results = {b: {"dataset_seq": [], "dataset_first": [], "dataset_steady": [],
                   "dataset_random": [], "dataset_batch": [],
                   "torchcodec_seq": [], "torchcodec_first": [], "torchcodec_steady": [],
                   "torchcodec_random": [], "torchcodec_batch": []}
               for b in (0, 2)}
    samples = {b: {"MPDS": [], "TorchCodec": []} for b in (0, 2)}
    with tempfile.TemporaryDirectory(prefix="mpds-torchcodec-") as tmp:
        env = {**os.environ, "MPDS_BENCH_EXPORT_DIR": tmp,
               "MPDS_BENCH_DECODER_THREADS": str(args.mpds_threads)}
        if args.profile:
            env["MPDS_PROFILE_RANDOM"] = "1"
        for _ in range(args.runs):
            # Export the exact MP4s and query indices used in timed Dataset reads.
            completed = subprocess.run([str(executable)], env=env, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            dataset = json.loads(completed.stdout)
            if args.profile:
                for match in re.finditer(
                    r"MPDS_REQUEST b=(\d+) index=\d+ wall_ns=(\d+) cpu_ns=(\d+) voluntary=(\d+) involuntary=(\d+)",
                    completed.stderr,
                ):
                    b, wall, cpu, voluntary, involuntary = map(int, match.groups())
                    samples[b]["MPDS"].append((wall, cpu, voluntary, involuntary))
            if dataset["setup"]["build_type"] != "Release":
                raise ValueError("comparison requires a Release Dataset benchmark")
            for b in (0, 2):
                path = Path(tmp) / f"h264_b{b}.mp4"
                encoded = path.read_bytes()  # Both decoders use in-memory MP4 data.
                indices = json.loads((Path(tmp) / f"h264_b{b}_indices.json").read_text())
                if len(indices) != 64 or max(indices) >= 96 or min(indices) < 0:
                    raise ValueError("Dataset exported invalid random frame indices")
                prefix = f"video_read_"
                results[b]["dataset_seq"].append(
                    dataset["metrics"][f"{prefix}decode_encoded_bframes{b}"]["ns_per_op"])
                results[b]["dataset_first"].append(
                    dataset["metrics"][f"{prefix}first_encoded_bframes{b}"]["ns_per_op"])
                results[b]["dataset_steady"].append(
                    dataset["metrics"][f"{prefix}steady_encoded_bframes{b}"]["ns_per_op"])
                results[b]["dataset_random"].append(
                    dataset["metrics"][f"{prefix}seek_encoded_bframes{b}"]["ns_per_op"])
                results[b]["dataset_batch"].append(
                    dataset["metrics"][f"{prefix}batch_encoded_bframes{b}"]["ns_per_op"])
                def decoder():
                    return VideoDecoder(encoded, device="cpu", seek_mode="exact",
                                        dimension_order="NHWC", num_ffmpeg_threads=args.threads)
                sequential = decoder()
                first_ns = timed(sequential, range(1))
                steady_ns = timed(sequential, range(1, 96))
                results[b]["torchcodec_first"].append(first_ns)
                results[b]["torchcodec_steady"].append(steady_ns)
                results[b]["torchcodec_seq"].append((first_ns + steady_ns * 95) / 96)
                results[b]["torchcodec_random"].append(
                    timed(decoder(), indices, samples[b]["TorchCodec"] if args.profile else None))
                results[b]["torchcodec_batch"].append(timed_batch(decoder(), indices))

    import torch
    import torchcodec
    print(f"Release, same H.264 MP4s/indices, {args.runs} runs; torch={torch.__version__}, "
          f"torchcodec={torchcodec.__version__}; FFmpeg threads: "
          f"MPDS={args.mpds_threads}, TorchCodec={args.threads}")
    print("Dataset: I420 bytes; TorchCodec: RGB uint8 tensor (output conversion differs).")
    print("All values are median microseconds per frame, decoder construction excluded.")
    print("B-frames   Workload               Dataset       TorchCodec      Dataset/TorchCodec")
    for b in (0, 2):
        for name, a, c in (("sequential", "dataset_seq", "torchcodec_seq"),
                           ("first frame", "dataset_first", "torchcodec_first"),
                           ("steady sequential", "dataset_steady", "torchcodec_steady"),
                           ("random", "dataset_random", "torchcodec_random"),
                           ("random batch", "dataset_batch", "torchcodec_batch")):
            d = statistics.median(results[b][a]) / 1_000
            t = statistics.median(results[b][c]) / 1_000
            print(f"B={b:<2}       {name:<19} {d:>9.1f} us   {t:>9.1f} us       {d/t:>7.2f}x")
    if args.profile:
        print("\nPer-request profile (wall/CPU exclude PTS and frame validation; CPU is process-wide)")
        print("Config       Library      n      wall p50    wall p95    CPU p50   voluntary ctx/read")
        for b in (0, 2):
            for library in ("MPDS", "TorchCodec"):
                rows = samples[b][library]
                if len(rows) != args.runs * 64:
                    raise RuntimeError(f"missing profile samples for B={b} {library}: {len(rows)}")
                wall = sorted(x[0] for x in rows)
                print(f"B={b:<2}         {library:<11} {len(rows):<5}  "
                      f"{statistics.median(wall)/1e3:>8.1f}us   {wall[int(.95*(len(wall)-1))]/1e3:>8.1f}us  "
                      f"{statistics.median(x[1] for x in rows)/1e3:>8.1f}us "
                      f"{statistics.mean(x[2] for x in rows):>12.1f}")


if __name__ == "__main__":
    main()
