"""Diagnostic only. Consecutive local matches with the same predicted identity."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.m21_eval import reference
from scripts.m21_long import MODES, digest
from scripts.m2_track import iou, assignments


def streaks(matches, people=22):
    current = [None]*people
    lengths = [0]*people
    peaks = [0]*people
    covered = []
    for row in matches:
        for i in range(people):
            k = row.get(i)
            if k is None or current[i]!=k:
                if lengths[i]:
                    covered.append(lengths[i])
                lengths[i] = 0
            current[i] = k
            if k is not None:
                lengths[i] += 1
                peaks[i] = max(peaks[i],lengths[i])
    covered.extend(n for n in lengths if n)
    return dict(longest_frames_by_player=peaks,median_peak_s=float(np.median(peaks)/25),
                matched_frames=sum(covered),runs=len(covered),
                frames_in_runs_ge_10s=sum(n for n in covered if n>=250))


def matches(path,gt):
    with path.open() as f:
        for g,line in zip(gt,f,strict=True):
            ds = json.loads(line)['detections']
            s = iou(g,[d['xyxy_px'] for d in ds])
            yield {i:ds[j]['track_id'] for i,j in assignments(s,s>=.5)}


def evaluate(root,labels,report):
    gt = reference(labels)
    metrics = json.loads(report.read_text())['results']
    result = {}
    for mode in MODES:
        path = root/mode/'tracks.jsonl'
        if digest(path)!=metrics[mode]['predictions']:
            raise ValueError('Predictions changed')
        stats = streaks(matches(path,gt))
        if stats['matched_frames']!=metrics[mode]['tp']:
            raise ValueError('Match count changed')
        result[mode] = stats
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('root','labels','report'):
        p.add_argument(arg,type=Path)
    print(json.dumps(evaluate(**vars(p.parse_args())),indent=2,allow_nan=False))
