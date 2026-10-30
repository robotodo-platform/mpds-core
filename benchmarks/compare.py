#!/usr/bin/env python3
"""Compare two machine-readable MPDS benchmark runs (baseline then candidate)."""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("baseline", type=Path)
parser.add_argument("candidate", type=Path)
parser.add_argument("--threshold", type=float, default=0.20,
                    help="Maximum allowed relative slowdown (default: 20%%)")
args = parser.parse_args()
if args.threshold < 0:
    parser.error("threshold must be nonnegative")

base = json.loads(args.baseline.read_text())
new = json.loads(args.candidate.read_text())
if base["suite"] != new["suite"] or base["mode"] != new["mode"]:
    parser.error("baseline and candidate must use the same suite and mode")
if base["samples"] != new["samples"]:
    parser.error("sample counts differ")
if "setup" not in base or "setup" not in new:
    parser.error("benchmark setup metadata missing; regenerate both runs")
if base["setup"] != new["setup"]:
    differences = sorted(
        key for key in base["setup"].keys() | new["setup"].keys()
        if base["setup"].get(key) != new["setup"].get(key)
    )
    parser.error(f"benchmark setups differ ({', '.join(differences)})")
if base["bytes"] != new["bytes"]:
    parser.error("MP4 byte sizes differ")
if base["checksum"] != new["checksum"]:
    parser.error("correctness checksums differ")

setup = base["setup"]
video_desc = (
    "video=not applicable"
    if setup["video_width"] is None and setup["video_height"] is None
    else f"video={setup['video_width']}x{setup['video_height']} "
         f"pixel_format={setup['pixel_format']}"
)
print(
    f"Setup: {setup['build_type']} / {setup['compiler']}; {setup['storage']}; "
    f"{setup['codec']}; {video_desc}; {base['samples']} samples/feature, "
    f"{setup['random_queries']} queries; timebase={setup['time_base']}"
)
print(f"Features: {json.dumps(setup['features'], sort_keys=True)}")

regressed = []
for key, old in base["metrics"].items():
    if key not in new["metrics"]:
        parser.error(f"missing candidate metric: {key}")
    candidate = new["metrics"][key]
    if old["operations"] != candidate["operations"]:
        parser.error(f"different operation counts for {key}")
    ratio = candidate["ns_per_op"] / old["ns_per_op"]
    print(f"{key:26} {old['ns_per_op']:>12.2f} -> {candidate['ns_per_op']:>12.2f} ns/op  {ratio:>6.2f}x")
    if ratio > 1 + args.threshold:
        regressed.append(key)
if regressed:
    print(f"Regressions above {args.threshold:.0%}: {', '.join(regressed)}", file=sys.stderr)
    sys.exit(1)
