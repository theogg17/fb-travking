"""Two development baselines. Neither sees annotations or invents observations."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.read_m1 import stream, digest


def iou(a,b):
    a,b = [np.asarray(x,float).reshape(-1,4) for x in (a,b)]
    for x in (a,b):
        if not np.isfinite(x).all() or np.any(x[:,2:] <= x[:,:2]):
            raise ValueError('Invalid box')
    lo = np.maximum(a[:,None,:2],b[:,:2])
    hi = np.minimum(a[:,None,2:],b[:,2:])
    inter = np.maximum(hi-lo,0).prod(2)
    aa = (a[:,2:]-a[:,:2]).prod(1)
    ab = (b[:,2:]-b[:,:2]).prod(1)
    return inter/(aa[:,None]+ab-inter)


def assignments(similarity, valid):
    # Maximize cardinality before quality. Invalid edges receive zero weight.
    weight = np.where(valid,1+min(similarity.shape)+similarity,0.)
    a,b = linear_sum_assignment(weight,maximize=True)
    return [(int(i),int(j)) for i,j in zip(a,b) if valid[i,j]]


class Tracker:
    def __init__(self, policy):
        if policy not in ('iou','motion'):
            raise ValueError('Unknown policy')
        self.motion = policy == 'motion'
        self.active = {}
        self.counter = 0
        self.last = None

    def update(self, frame, boxes):
        if self.last is not None and frame != self.last+1:
            raise ValueError('Every frame is required, even when empty')
        self.last = frame
        boxes = np.asarray(boxes,float).reshape(-1,4)
        age = 6 if self.motion else 1
        self.active = {k:s for k,s in self.active.items() if frame-s[0] <= age}
        keys = list(self.active)
        predicted = np.array([b+np.tile(v,2)*(frame-t) for t,b,v in self.active.values()]).reshape(-1,4)
        sim = iou(predicted,boxes)
        valid = sim >= .30
        if self.motion:
            centers = lambda x:(x[:,:2]+x[:,2:])/2
            delta = centers(predicted)[:,None,:]-centers(boxes)
            distance = np.linalg.norm(delta,axis=2)/np.maximum(1,predicted[:,3]-predicted[:,1])[:,None]
            ratio = (boxes[:,3]-boxes[:,1])/(predicted[:,3]-predicted[:,1])[:,None]
            valid = (distance <= .45) & (ratio >= .6) & (ratio <= 1.67)
            sim = .6*sim+.4*np.exp(-4*distance)
        ids = [None]*len(boxes)
        for i,j in assignments(sim,valid):
            ids[j] = keys[i]
        for j,b in enumerate(boxes):
            v = np.zeros(2)
            if ids[j] is None:
                self.counter += 1
                ids[j] = self.counter
            elif self.motion:
                t,old,prev = self.active[ids[j]]
                v = .5*prev+.5*(centers(b[None])[0]-centers(old[None])[0])/(frame-t)
            self.active[ids[j]] = frame,b.copy(),v
        return ids


def run(folder,out,policy):
    if out.exists():
        raise FileExistsError(out)
    tr = Tracker(policy)
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        result = Path(tmp)/'tracks.jsonl'
        with result.open('w') as f:
            for row in stream(folder):
                ds = row['detections']
                ids = tr.update(row['frame'],[d['xyxy_px'] for d in ds])
                for d,k in zip(ds,ids,strict=True):
                    d.update(track_id=k,entity_id=None)
                print(json.dumps(row,allow_nan=False),file=f)
        meta = dict(schema='m2.dev1',policy=policy,tracks=tr.counter,
                    m1=digest(folder/'frames.jsonl'),predictions=digest(result))
        (Path(tmp)/'manifest.json').write_text(json.dumps(meta,indent=2))
        Path(tmp).rename(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('policy',choices=['iou','motion'])
    run(**vars(p.parse_args()))
