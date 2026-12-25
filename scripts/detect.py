"""Offline RF-DETR person baseline. Boxes use native pixel coordinates."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import av
import cv2
import numpy as np


def digest(path):
    with open(path, 'rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def tiles(w, h, grid):
    if grid == 1:
        return [(0, 0, w, h)]
    dx, dy = int(w * .56), int(h * .56)
    return [(x, y, x+dx, y+dy) for y in [0, h-dy] for x in [0, w-dx]]


def merge(boxes):
    if not boxes:
        return []
    xywh = [[x, y, r-x, b-y] for x, y, r, b, _ in boxes]
    keep = cv2.dnn.NMSBoxes(xywh, [b[4] for b in boxes], 0., .5)
    return [boxes[i] for i in np.asarray(keep).reshape(-1)]


def detect(model, rgb, grid, threshold):
    h, w = rgb.shape[:2]
    boxes = []
    for x, y, r, b in tiles(w, h, grid):
        d = model.predict(np.ascontiguousarray(rgb[y:b, x:r]), threshold=threshold)
        for rect, score, label in zip(d.xyxy, d.confidence, d.class_id):
            if label != 1:  # COCO person
                continue
            left, top, right, bottom = map(float, rect)
            if right > left and bottom > top:
                boxes.append([x+left, y+top, x+right, y+bottom, float(score)])
    return merge(boxes)


def frames(path, step=1, limit=None):
    if step < 1 or (limit is not None and limit < 1):
        raise ValueError('step and limit must be positive')
    with av.open(str(path)) as video:
        last = start = None
        for i, frame in enumerate(video.decode(video=0)):
            if limit is not None and i >= limit:
                return
            if frame.pts is None or frame.time_base is None:
                raise ValueError('Missing presentation time')
            t = frame.pts * frame.time_base
            if last is not None and t <= last:
                raise ValueError('Non-increasing PTS')
            if i == 0:
                start = t
                size = (frame.width, frame.height)
            if size != (frame.width, frame.height):
                raise ValueError('Resolution changed, split the video')
            last = t
            if i % step == 0:
                yield i, frame.pts, str(frame.time_base), float((t-start)*1000), frame.to_ndarray(format='rgb24')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--size', choices=['small', 'medium'], default='small')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--grids', nargs='+', choices=[1, 2], type=int, default=[1])
    parser.add_argument('--threshold', type=float, default=.3)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error('threshold must lie in (0,1)')
    import torch
    from rfdetr import RFDETRSmall, RFDETRMedium
    torch.set_num_threads(4)
    model = (RFDETRSmall if args.size == 'small' else RFDETRMedium)(device=args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(vars(args), video=args.video.name, out=args.out.name,
                sha256=digest(args.video), format='native xyxy score; COCO person')
    temp = args.out/'frames.partial'
    count = 0
    with temp.open('w') as f:
        for i, pts, base, ms, rgb in frames(args.video, args.step, args.limit):
            if count == 0:
                meta['wh'] = list(rgb.shape[1::-1])
            row = dict(frame=i, pts=pts, time_base=base, ms=ms, results={})
            for grid in dict.fromkeys(args.grids):
                tic = time.perf_counter()
                boxes = detect(model, rgb, grid, args.threshold)
                row['results'][grid] = dict(boxes=boxes, seconds=time.perf_counter()-tic)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            count += 1
    if not count:
        raise ValueError('No frames')
    meta['sampled'] = count
    (args.out/'meta.json').write_text(json.dumps(meta, indent=2))
    temp.rename(args.out/'frames.jsonl')


if __name__ == '__main__':
    main()
