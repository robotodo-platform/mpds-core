# Shared MP4 codec/container fixture

multi_codec.mp4 is a deliberately heterogeneous five-track MP4:

| Track | Format | Samples | Purpose |
| --- | --- | ---: | --- |
| 0 | MJPEG | 13 | Alternate video sample entry |
| 1 | H.264 / AVC | 13 | AVC sample-entry parsing and reordered timestamps |
| 2 | HEVC | 15 | HEVC sample-entry parsing and remux coverage |
| 3 | AV1 | 16 | AV1 sample-entry parsing and remux coverage |
| 4 | Timed metadata (mett) | 3 | Data-track/container handling |

The MP4 container and concurrent-reader tests share this track layout and
packet data.

generate.sh recreates it using FFmpeg (MJPEG, libx264, libx265, libaom-av1)
and GPAC's MP4Box. Regeneration is explicit; normal tests use the committed
file and do not require all four encoders to be installed.
