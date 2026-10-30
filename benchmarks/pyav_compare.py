"""Compare PyAV to the MPDS low-level MP4/GStreamer benchmark.

Both programs read the same H.264 MP4 and request list, convert each
decoded frame to packed CPU I420, and verify CRC32 picture identity.
Opening/initialization is excluded; demux, sequential decode and exact
keyframe-based random seek each have their own timed region.
"""

import argparse
import json
import time
import zlib
from fractions import Fraction

import av


def elapsed_per_operation(fn, count):
    start = time.perf_counter_ns()
    result = fn()
    return (time.perf_counter_ns() - start) / (count * 1000), result


def get_stream(container):
    if len(container.streams.video) != 1:
        raise ValueError("expected exactly one video stream")
    stream = container.streams.video[0]
    if stream.codec_context.name != "h264" or Fraction(stream.average_rate) != 25:
        raise ValueError("expected 25 fps H.264")
    stream.codec_context.thread_count = 1
    stream.codec_context.thread_type = "SLICE"
    return stream


def picture_index(frame):
    index = Fraction(frame.pts) * Fraction(frame.time_base) * 25
    if index.denominator != 1:
        raise ValueError(f"off-grid frame PTS {index}")
    return int(index)


def picture_crc(frame, w, h):
    if (frame.width, frame.height) != (w, h):
        raise ValueError("decoded picture dimensions changed")
    pixels = frame.to_ndarray(format="yuv420p").tobytes()
    if len(pixels) != w * h * 3 // 2:
        raise ValueError("wrong packed I420 output size")
    return zlib.crc32(pixels)


def benchmark(video, requests):
    with av.open(video) as demuxer:
        stream = get_stream(demuxer)
        width, height = stream.codec_context.width, stream.codec_context.height
        def demux():
            count, checksum = 0, 0
            for packet in demuxer.demux(stream):
                payload = bytes(packet)
                if payload:
                    count += 1
                    checksum ^= zlib.crc32(payload)
            return count, checksum
        demux_us_total_start = time.perf_counter_ns()
        packet_count, packet_crc = demux()
        demux_us = (time.perf_counter_ns() - demux_us_total_start) / (1000 * packet_count)

    with av.open(video) as source:
        stream = get_stream(source)
        def sequential():
            found = {}
            for packet in source.demux(stream):
                for frame in packet.decode():
                    index = picture_index(frame)
                    if index in found:
                        raise ValueError("duplicate presentation timestamp")
                    found[index] = picture_crc(frame, width, height)
            return found
        sequential_us_start = time.perf_counter_ns()
        reference = sequential()
        count = len(reference)
        sequential_us = (time.perf_counter_ns() - sequential_us_start) / (1000 * count)
        if count != packet_count or sorted(reference) != list(range(count)):
            raise ValueError("missing/noncontiguous frames")
        if not requests or any(index not in reference for index in requests):
            raise ValueError("invalid requests file")

    with av.open(video) as source:
        stream = get_stream(source)
        seek_counts = {"packets": 0, "frames": 0, "first_decode_ns": 0,
                       "other_decode_ns": 0, "seek_ns": 0}
        def seek_all():
            for target in requests:
                offset = Fraction(target, 25) / Fraction(stream.time_base)
                if offset.denominator != 1:
                    raise ValueError("timestamp not on MP4 time grid")
                begin = time.perf_counter_ns()
                source.seek(int(offset), stream=stream, backward=True, any_frame=False)
                seek_counts["seek_ns"] += time.perf_counter_ns() - begin
                matched = False
                first_packet = True
                for packet in source.demux(stream):
                    if packet.size:
                        seek_counts["packets"] += 1
                    begin = time.perf_counter_ns()
                    decoded = packet.decode()
                    duration = time.perf_counter_ns() - begin
                    if first_packet:
                        seek_counts["first_decode_ns"] += duration
                        first_packet = False
                    else:
                        seek_counts["other_decode_ns"] += duration
                    for frame in decoded:
                        seek_counts["frames"] += 1
                        index = picture_index(frame)
                        if index == target:
                            if picture_crc(frame, width, height) != reference[target]:
                                raise ValueError("PyAV wrong-frame seek")
                            matched = True
                            break
                        if index > target:
                            raise ValueError("PyAV skipped target during seek")
                    if matched:
                        break
                if not matched:
                    raise ValueError(f"PyAV seek did not decode {target}")
        random_us, _ = elapsed_per_operation(seek_all, len(requests))

    return {
        "backend": "PyAV",
        "version": av.__version__,
        "ffmpeg": {key: list(value) for key, value in av.library_versions.items()},
        "frames": count,
        "requests": len(requests),
        "width": width,
        "height": height,
        "packet_crc": packet_crc,
        "picture_crc": [reference[i] for i in range(count)],
        "metrics": {
            "demux_us_per_packet": demux_us,
            "sequential_i420_us_per_frame": sequential_us,
            "random_exact_i420_us_per_request": random_us,
        },
        "seek_workload": {
            "packets_per_request": seek_counts["packets"] / len(requests),
            "decoded_frames_per_request": seek_counts["frames"] / len(requests),
            "first_decode_us_per_request": seek_counts["first_decode_ns"] / (1000 * len(requests)),
            "other_decode_us_per_request": seek_counts["other_decode_ns"] / (1000 * len(requests)),
            "seek_us_per_request": seek_counts["seek_ns"] / (1000 * len(requests)),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("requests")
    arguments = parser.parse_args()
    with open(arguments.requests, encoding="utf-8") as file:
        requested = [int(line) for line in file if line.strip()]
    print(json.dumps(benchmark(arguments.video, requested), separators=(",", ":")))
