"""Verify MP4Container's movie-timeline edits with an independent MP4 demuxer."""
import json
import subprocess
import sys

probe = json.loads(subprocess.check_output([
    sys.argv[1], '-v', 'error', '-show_streams', '-show_packets', '-show_format',
    '-of', 'json', sys.argv[2],
]))
streams = probe['streams']
assert len(streams) == 2, streams
assert [s['time_base'] for s in streams] == ['1/1000', '1/2000'], streams
assert [s['start_time'] for s in streams] == ['0.100000', '0.150000'], streams
packets = [[(int(p['pts']), int(p['dts'])) for p in probe['packets']
            if p['stream_index'] == i] for i in range(2)]
assert packets == [[(100, 100), (140, 140)], [(300, 300), (380, 380)]], packets
assert [s['duration'] for s in streams] == ['0.080000', '0.080000'], streams

# Verify signed decode origins independently of our own MP4 reader. The first
# presentation time is zero even though the first decode time is negative.
negative = json.loads(subprocess.check_output([
    sys.argv[1], '-v', 'error', '-show_streams', '-show_packets', '-of', 'json',
    sys.argv[3],
]))
assert len(negative['streams']) == 1, negative['streams']
assert negative['streams'][0]['codec_type'] == 'video', negative['streams']
assert negative['streams'][0]['time_base'] == '1/15000', negative['streams']
negative_packets = [(int(p['pts']), int(p['dts'])) for p in negative['packets']]
assert negative_packets[:4] == [(0, -4500), (9000, -1500), (4500, 0), (3000, 3000)], negative_packets
