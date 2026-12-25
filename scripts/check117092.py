"""Audit only the published SoccerTrack training clip 117092."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.detect import digest
from scripts.evaluate import evaluate, matches

VIDEO_HASH = 'a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44'
WH = [3840, 1906]
LABEL_HASH = 'f83db75914cd6f0ba275425dcc8e152a25ddb2228f5105d200dee5a9682145d5'


# Manual approximation on frame 0, in quarter-resolution pixels.
FIELD = np.array([(52,286),(131,234),(220,192),(320,158),(400,143),
                  (490,137),(595,141),(685,153),(790,186),(910,254),
                  (816,292),(710,329),(600,354),(490,366),(380,364),
                  (270,349),(160,326)], np.float32) * 4


def inside(box):
    x, _, r, y = box[:4]
    return cv2.pointPolygonTest(FIELD, ((x+r)/2, y), True) >= -8


def parse(rows, n=6000):
    if rows.shape != (22*n,10) or not np.isfinite(rows).all():
        raise ValueError('Malformed MOT array')
    rows = rows[np.lexsort((rows[:,1], rows[:,0]))]
    if not (np.array_equal(rows[:,0], np.repeat(np.arange(n),22))
            and np.array_equal(rows[:,1], np.tile(np.arange(1,23),n))
            and (rows[:,6:] == -1).all() and (rows[:,4:6] > 0).all()):
        raise ValueError('Invalid frame, ID, size or sentinel')
    boxes = rows[:,2:6].copy()
    boxes[:,2:] += boxes[:,:2]
    return boxes.reshape(n,22,4)


def diagnostic(folder, boxes, sample, video=None):
    rows = [json.loads(line) for line in (folder/'frames.jsonl').read_text().splitlines()]
    if [row['frame'] for row in rows] != sample:
        raise ValueError('Unexpected frame sequence')
    metrics = {}
    filtered = {}
    if video and digest(video) != VIDEO_HASH:
        raise ValueError('Wrong preview source')
    capture = writer = None
    try:
        if video:
            capture = cv2.VideoCapture(str(video))
            writer = cv2.VideoWriter(str(folder/'audit.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                     1, (1920, 954))
            if not writer.isOpened():
                raise OSError('Video encoder unavailable')
        for row in rows:
            i = row['frame']
            if abs(row['ms'] - 40*i) > .01:
                raise ValueError('Unexpected presentation time')
            gt = boxes[i]
            if video:
                capture.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, image = capture.read()
                if not ok or capture.get(cv2.CAP_PROP_POS_FRAMES) != i+1:
                    raise ValueError('Cannot seek to source frame')
            for grid, result in row['results'].items():
                pred = result['boxes']
                kept = [box for box in pred if inside(box)]
                hits = len(matches(gt, kept)[0])
                filtered.setdefault(grid, np.zeros(3, dtype=int))
                filtered[grid] += [hits, len(kept)-hits, len(gt)-hits]
                a, b = matches(gt, pred)
                small = gt[:,3] - gt[:,1] < 50
                stats = metrics.setdefault(grid, dict(below50=[0,0], atLeast50=[0,0], errors=[]))
                for name, mask in [('below50', small), ('atLeast50', ~small)]:
                    stats[name][0] += int(mask[a].sum())
                    stats[name][1] += int(mask.sum())
                stats['errors'].append([i, len(gt)-len(a), len(pred)-len(b)])
                if video and grid == '2':
                    for j, box in enumerate(gt):
                        x,y,r,d = np.rint(box).astype(int)
                        color = (60,220,90) if j in a else (50,50,255)
                        cv2.rectangle(image,(x,y),(r,d),color,4)
                    for j, box in enumerate(pred):
                        if j not in b:
                            x,y,r,d = np.rint(box[:4]).astype(int)
                            cv2.rectangle(image,(x,y),(r,d),(0,200,255),3)
            if video:
                cv2.putText(image, f"{folder.name}  grid 2   frame {i}   green TP / red FN / amber FP",
                            (60,120), 0, 2, (255,255,255), 4)
                writer.write(cv2.resize(image,(1920,954)))
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
    for grid, (tp, fp, fn) in filtered.items():
        metrics[grid]['manual_field'] = dict(tp=int(tp), fp=int(fp), fn=int(fn),
            precision=float(tp/(tp+fp)) if tp+fp else None, recall=float(tp/(tp+fn)))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('labels',type=Path)
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--video', type=Path, help='Write local grid 2 audit reels')
    args = parser.parse_args()
    if digest(args.labels) != LABEL_HASH:
        raise ValueError('Wrong annotations')
    boxes = parse(np.loadtxt(args.labels,delimiter=','))
    report = dict(rows=boxes.shape[0]*22, label_sha256=LABEL_HASH, models={})
    for folder in args.runs:
        meta = json.loads((folder/'meta.json').read_text())
        if meta['sha256'] != VIDEO_HASH or meta['wh'] != WH:
            raise ValueError('Wrong clip')
        if (boxes < 0).any() or (boxes[:,:,2:] > WH).any():
            raise ValueError('Out of image bounds')
        sample = list(range(0,min(meta['limit'] or 6000,6000),meta['step']))
        if report.setdefault('frames',sample) != sample or meta['sampled'] != len(sample):
            raise ValueError('Unpaired sampling')
        if meta['size'] in report['models']:
            raise ValueError('Duplicate model')
        if meta['grids'] != [1,2] or meta['threshold'] != .3 or meta['step'] < 1:
            raise ValueError('Expected grids 1 2 and threshold 0.30')
        scores = evaluate(folder,{i:boxes[i] for i in sample},meta)
        for grid, stats in diagnostic(folder, boxes, sample, args.video).items():
            scores[grid].update(stats)
        report['models'][meta['size']] = scores
    report.update(video_sha256=VIDEO_HASH,wh=WH)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
