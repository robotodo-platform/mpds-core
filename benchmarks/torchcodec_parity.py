"""Matched TorchCodec peer of torchcodec_parity.cpp (same MP4s and indexes).

Usage: python benchmarks/torchcodec_parity.py <MPDS file> cpu|cuda
Requires a CUDA-enabled TorchCodec wheel for the cuda mode. This is a
latency benchmark: GPU frame completion is synchronized before stop-time.
"""

import os
import statistics
import sys
import time

import torch
import torchcodec
from torchcodec.decoders import VideoDecoder


def median(values):
    return statistics.median(values)


def main(path, device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU TorchCodec requested, but torch CUDA is unavailable")
    if device == "cuda":
        from torchcodec.decoders import set_cuda_backend

    def new_decoder():
        if device == "cuda":
            with set_cuda_backend(os.environ.get("TORCHCODEC_CUDA_BACKEND", "beta")):
                decoder = VideoDecoder(
                    path, device=device, seek_mode="exact", dimension_order="NHWC",
                    num_ffmpeg_threads=1,
                )
        else:
            decoder = VideoDecoder(
                path, device=device, seek_mode="exact", dimension_order="NHWC",
                num_ffmpeg_threads=1,
            )
        return decoder

    def read(decoder, index):
        try:
            frame = decoder.get_frame_at(index)
        except RuntimeError as error:
            raise RuntimeError(f"TorchCodec {device} failed at frame {index}: {error}") from error
        if tuple(frame.data.shape) != (720, 1280, 3):
            raise ValueError(f"unexpected tensor layout {frame.data.shape}")
        if frame.data.device.type != device:
            raise RuntimeError(f"unexpected tensor device {frame.data.device}")
        if abs(frame.pts_seconds - index / 25) > 1e-4:
            raise RuntimeError(f"unexpected frame timestamp {frame.pts_seconds} != {index / 25}")
        if device == "cuda":
            torch.cuda.synchronize()
        return frame

    # Exactly match std::mt19937/uniform_int_distribution output by loading
    # the JSON indices emitted by the C++ benchmark fixture.
    import json
    from pathlib import Path

    indices = json.loads((Path(path).parent / "random_indices.json").read_text())
    decoder = new_decoder()
    first = read(decoder, 0)
    if device == "cuda" and getattr(decoder, "cpu_fallback", None) is not None:
        fallback = str(decoder.cpu_fallback)
        print("FALLBACK", fallback, flush=True)
        if "No fallback" not in fallback:
            raise RuntimeError(f"TorchCodec GPU decoder fell back: {fallback}")

    start = time.perf_counter_ns()
    for index in range(1, 128):
        read(decoder, index)
    print(f"METRIC steady_sequential_us={(time.perf_counter_ns() - start) / 127000:.3f}")
    del decoder, first

    if os.environ.get("TORCHCODEC_SKIP_RANDOM") != "1":
        decoder = new_decoder()
        read(decoder, 0)
        start = time.perf_counter_ns()
        for index in indices:
            read(decoder, index)
        print(f"METRIC warm_random_us={(time.perf_counter_ns() - start) / (len(indices)*1000):.3f}")
        del decoder

    opens, reads, open_reads, closes = [], [], [], []
    for i, index in enumerate(indices[:33]):
        start = time.perf_counter_ns()
        decoder = new_decoder()
        opened = time.perf_counter_ns()
        read(decoder, index)
        decoded = time.perf_counter_ns()
        del decoder
        closed = time.perf_counter_ns()
        if i:
            opens.append((opened - start) / 1000)
            reads.append((decoded - opened) / 1000)
            open_reads.append((decoded - start) / 1000)
            closes.append((closed - decoded) / 1000)

    print(f"METRIC fresh_open_us={median(opens):.3f} "
          f"fresh_first_read_us={median(reads):.3f} "
          f"fresh_open_read_us={median(open_reads):.3f} "
          f"fresh_close_us={median(closes):.3f}")
    print(f"VERSIONS torch={torch.__version__} torchcodec={torchcodec.__version__} "
          f"device={device}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
