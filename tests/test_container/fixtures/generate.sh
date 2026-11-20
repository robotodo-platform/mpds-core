#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d .fixture-work.XXXXXX)
trap 'rm -rf "$work"' EXIT
for codec in mjpeg h264 hevc av1; do
  case "$codec" in
    mjpeg) timescale=12000; drop=3;;
    h264) timescale=15000; drop=3;;
    hevc) timescale=24000; drop=4;;
    av1) timescale=30000; drop=5;;
  esac
  case "$codec" in
    mjpeg) encoder=mjpeg; opts=(-q:v 4);;
    h264) encoder=libx264; opts=(-preset veryfast -g 12 -bf 3 -x264-params open-gop=1:keyint=12:min-keyint=12:scenecut=0);;
    hevc) encoder=libx265; opts=(-preset ultrafast -x265-params log-level=error:keyint=12:min-keyint=12:bframes=2:open-gop=1);;
    av1) encoder=libaom-av1; opts=(-cpu-used 8 -row-mt 1 -crf 38 -b:v 0 -g 12);;
  esac
  ffmpeg -nostdin -hide_banner -loglevel error -threads 2 -f lavfi -i "testsrc2=size=96x64:rate=10:duration=2" -vf "select=not(eq(mod(n\,${drop})\,1))" -fps_mode vfr -an -c:v "$encoder" "${opts[@]}" -video_track_timescale "$timescale" -y "$work/$codec.mp4"
done
ffmpeg -nostdin -hide_banner -loglevel error \
  -i "$work/mjpeg.mp4" -i "$work/h264.mp4" -i "$work/hevc.mp4" -i "$work/av1.mp4" \
  -map 0:v -map 1:v -map 2:v -map 3:v -c copy -movflags +use_metadata_tags \
  -y "$work/video.mp4"
cat > "$work/data.nhml" <<'NHML'
<?xml version="1.0" encoding="UTF-8"?>
<NHNTStream mediaType="meta" mediaSubType="mett" timeScale="11000" DTS_increment="2000">
  <NHNTSample DTS="0" duration="2000" isRAP="yes"><BS text="{&quot;value&quot;:1}"/></NHNTSample>
  <NHNTSample DTS="2000" duration="3000" isRAP="yes"><BS text="{&quot;value&quot;:2}"/></NHNTSample>
  <NHNTSample DTS="5000" duration="2000" isRAP="yes"><BS text="{&quot;value&quot;:3}"/></NHNTSample>
</NHNTStream>
NHML
MP4Box -add "$work/video.mp4" -add "$work/data.nhml" -new multi_codec.mp4 \
  -name 1=mjpeg -name 2=h264 -name 3=hevc -name 4=av1 -name 5=data \
  -itags QT/sample_todo=samplevalue >/dev/null
