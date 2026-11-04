"""Measure cold and warm Dataset reads without mixing their costs.

Usage: python benchmarks/python_dataset_latency.py workspaces/cameras.mp4
Run with the same mpds_core extension and loader environment as the notebook.
"""

import argparse
import statistics
import time

from mpds_core import Dataset, Fraction


def measure(path, iterations):
    timings = {name: [] for name in ("open", "first_read", "next_read", "cached_read", "close")}
    for _ in range(iterations):
        start = time.perf_counter_ns()
        reader = Dataset.open(path)
        timings["open"].append(time.perf_counter_ns() - start)

        start = time.perf_counter_ns()
        first = reader.read(Fraction(0))
        timings["first_read"].append(time.perf_counter_ns() - start)

        start = time.perf_counter_ns()
        following = reader.read(Fraction(1, 25))
        timings["next_read"].append(time.perf_counter_ns() - start)

        start = time.perf_counter_ns()
        repeated = reader.read(Fraction(1, 25))
        timings["cached_read"].append(time.perf_counter_ns() - start)

        if not first or not following or set(following) != set(repeated):
            raise RuntimeError("fixture must contain frames at 0 and 1/25 for every column")
        start = time.perf_counter_ns()
        reader.close()
        timings["close"].append(time.perf_counter_ns() - start)

    for name, samples in timings.items():
        print(f"{name:12} median={statistics.median(samples) / 1e6:8.3f} ms "
              f"min={min(samples) / 1e6:8.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="MPDS MP4 path (minimum two frames at 0 and 1/25)")
    parser.add_argument("--iterations", type=int, default=35)
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    measure(args.path, args.iterations)
