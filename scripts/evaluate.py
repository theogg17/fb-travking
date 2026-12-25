"""Evaluate frozen predictions, then export a single calibrated view."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.detect import digest, frames
from scripts.geometry import calibrate, project


def matches(gt, pred):
    a = np.asarray(gt, float).reshape(-1, 4)
    b = np.asarray([p[:4] for p in pred], float).reshape(-1, 4)
    for boxes in (a, b):
        if not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
            raise ValueError('Invalid boxes')
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:], b[:, 2:])
    intersection = np.prod(np.maximum(0, hi-lo), axis=2)
    area = lambda x: np.prod(x[:, 2:]-x[:, :2], axis=1)
    iou = intersection / (area(a)[:, None]+area(b)-intersection)
    # Maximize valid matches first and total valid IoU second.
    weights = np.where(iou >= .5, 1 + min(len(a), len(b)) + iou, 0)
    i, j = linear_sum_assignment(weights, maximize=True)
    valid = weights[i, j] > 0
    return i[valid], j[valid]


def score(gt, pred):
    tp = len(matches(gt, pred)[0])
    return np.array([tp, len(pred)-tp, len(gt)-tp])


def mot(path, base):
    labels = {}
    with path.open() as f:
        for values in csv.reader(f):
            if not values:
                continue
            frame = int(values[0])-base
            x, y, w, h = map(float, values[2:6])
            if frame < 0 or (len(values) > 6 and float(values[6]) != 1):
                raise ValueError('Check frame base or filter ignored annotations first')
            labels.setdefault(frame, []).append([x, y, x+w, y+h])
    return labels


def evaluate(folder, labels, meta):
    totals = {}
    times = {}
    seen = set()
    with (folder/'frames.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            idx = row['frame']
            if idx in seen or set(row['results']) != set(map(str, meta['grids'])):
                raise ValueError('Duplicate frame or inconsistent grids')
            seen.add(idx)
            for key, run in row['results'].items():
                times.setdefault(key, []).append(run['seconds'])
                if idx in labels:
                    totals.setdefault(key, np.zeros(3, dtype=int))
                    totals[key] += score(labels[idx], run['boxes'])
    if not totals or len(seen) != meta['sampled'] or not labels.keys() <= seen:
        raise ValueError('Missing annotated frames or incomplete run')
    report = {}
    for key, counts in totals.items():
        tp, fp, fn = map(int, counts)
        report[key] = dict(tp=tp, fp=fp, fn=fn, labeled_frames=len(labels),
                           precision=tp/(tp+fp) if tp+fp else None,
                           recall=tp/(tp+fn) if tp+fn else None,
                           median_seconds=float(np.median(times[key])))
    return report


def render(folder, meta, cfg, video, grid):
    if digest(video) != meta['sha256']:
        raise ValueError('Video mismatch')
    target = cfg['frame']
    h, quality = calibrate(cfg, meta['wh'])
    with (folder/'frames.jsonl').open() as f:
        row = next((json.loads(line) for line in f if json.loads(line)['frame'] == target), None)
    if row is None or grid not in row['results']:
        raise ValueError('Requested view not inferred')
    rgb = next(v[-1] for v in frames(video, limit=target+1) if v[0] == target)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    length, width = cfg['pitch']
    if min(length, width) <= 0:
        raise ValueError('Invalid field')
    panel = np.full((760, 1130, 3), (54, 100, 31), np.uint8)
    def pt(x, y):
        return round(565+1050*x/length), round(380+680*y/width)
    white = (215, 240, 215)
    cv2.rectangle(panel, (40,40), (1090,720), white, 2)
    cv2.line(panel, (565,40), (565,720), white, 2)
    cv2.ellipse(panel, pt(0,0), (round(9607.5/length), round(6222/width)), 0, 0, 360, white, 2)
    for sign in (-1, 1):
        for dx, dy in [(16.5,20.16), (5.5,9.16)]:
            cv2.rectangle(panel, pt(sign*length/2,-dy), pt(sign*(length/2-dx),dy), white, 2)
    prefix = folder/f'view-{target}-{grid}'
    with prefix.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame','ms','detection','u','v','x_m','y_m','score','inside'])
        for k, (x,y,r,b,s) in enumerate(row['results'][grid]['boxes'], 1):
            u = (x+r)/2
            px, py = project(h, [[u,b]])[0]
            inside = abs(px) <= length/2 and abs(py) <= width/2
            writer.writerow([target,row['ms'],k,u,b,px,py,s,int(inside)])
            color = (240,224,74) if inside else (80,140,245)
            cv2.rectangle(image, (int(x),int(y)), (int(r),int(b)), color, 2)
            cv2.putText(image,str(k),(int(x),int(y)-3),0,.55,color,2)
            if inside:
                p = pt(px,py)
                cv2.circle(panel,p,10,color,-1)
                cv2.putText(panel,str(k),(p[0]-8,p[1]+4),0,.4,(15,30,15),1)
    if not cv2.imwrite(str(prefix)+'.jpg',image) or not cv2.imwrite(str(prefix)+'-map.png', panel):
        raise OSError('Cannot write preview')
    return quality


def main():
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--config', type=Path)
    group.add_argument('--mot', type=Path)
    p.add_argument('--base', type=int, choices=[0,1])
    p.add_argument('--video', type=Path)
    p.add_argument('--grid', default='1')
    args = p.parse_args()
    meta = json.loads((args.folder/'meta.json').read_text())
    report = {}
    if args.config:
        cfg = json.loads(args.config.read_text())
        if cfg['sha256'] != meta['sha256']:
            raise ValueError('Reference mismatch')
        scale = np.array(meta['wh'])/cfg['wh']
        if not np.isclose(scale[0],scale[1]):
            raise ValueError('Reference aspect ratio mismatch')
        labels = {int(i): np.array(boxes).reshape(-1,4)*np.tile(scale,2)
                  for i,boxes in cfg.get('boxes',{}).items()}
        if args.video:
            report['geometry'] = render(args.folder, meta, cfg, args.video, args.grid)
    else:
        if args.base is None or args.video:
            p.error('MOT requires --base and no --video')
        labels = mot(args.mot, args.base)
        if not labels:
            p.error('Empty MOT')
    if labels:
        report['scores'] = evaluate(args.folder, labels, meta)
    if not report:
        p.error('Add boxes or --video')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
