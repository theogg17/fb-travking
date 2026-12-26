"""Build a local 25 Hz editor without annotations for the frozen 117092 pilot."""
import argparse
import base64
import json
import subprocess
from pathlib import Path

import numpy as np

from scripts.check117092 import VIDEO_HASH
from scripts.detect import digest
from scripts.pitch import Field, load

BASE = '2134fc5ca2f5927d07531f441786c588f0738ae782bbacbd02f78cbc2a716f71'


def proxy(video, out):
    if digest(video) != VIDEO_HASH:
        raise ValueError('Wrong video')
    subprocess.run(['ffmpeg', '-nostdin', '-n', '-loglevel', 'error', '-threads', '4',
                    '-i', str(video), '-an', '-vf', 'crop=3840:1230:0:330,scale=1536:492,eq=gamma=1.5',
                    '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast', '-crf', '24',
                    '-g', '25', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)], check=True)


def build(source, video, out, guided=False):
    if digest(source) != BASE:
        raise ValueError('Expected double / balanced 117092')
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
                                               '-of', 'json', str(video)]))['streams'][0]
    if (info['width'], info['height'], info['nb_frames'], info['avg_frame_rate'],
            float(info['duration'])) != (1536, 492, '6000', '25/1', 240.):
        raise ValueError('Expected 25 Hz proxy')
    field = Field(load()[0])
    frames, feet = [], []
    with source.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if i != row['frame']:
                raise ValueError('Frame gap')
            frames.append([])
            for d in row['detections']:
                x, y, u, v = d['xyxy_px']
                feet.append(((x+u)/2, v))
                frames[-1].append([d['track_id'], d['segment_id'], d['kit'],
                                   round(x*.4), round((y-330)*.4), round(u*.4), round((v-330)*.4)])
    xy = iter(np.vstack([field(chunk) for chunk in np.array_split(feet, 50)]))
    for frame in frames:
        for box in frame:
            box.extend(np.round(next(xy), 2).tolist())
    extra = {}
    if guided:
        from scripts.m25_plan import blocks, read
        extra['tasks'] = blocks(read(source),'gap')
    payload = json.dumps(dict(base=BASE, frames=frames, **extra), separators=(',', ':'), allow_nan=False)
    html = Path('templates/m24.html').read_text().replace('__ENGINE__', Path('scripts/m24.js').read_text())
    if guided:
        html = html.replace('M2.4','M2.5').replace('fb24-', 'fb25-').replace(
            '117092-revision-', '117092-m25-').replace('<div class="grid">',Path(
            'templates/m25_panel.html').read_text()+'<div class="grid">',1)
    html = html.replace('__DATA__', payload.replace('<', r'\u003c'))
    with out.open('x') as f:
        f.write(html.replace('__VIDEO__', base64.b64encode(video.read_bytes()).decode()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['source', 'video', 'out']:
        p.add_argument(name, type=Path)
    p.add_argument('--original', type=Path, help='Create a new proxy from the original')
    p.add_argument('--guided', action='store_true')
    args = p.parse_args()
    if args.original:
        proxy(args.original, args.video)
    build(args.source, args.video, args.out, args.guided)
