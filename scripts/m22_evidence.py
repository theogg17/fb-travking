"""Recompute optical evidence at alternative anchor rates using M1 caches."""
import argparse
import json
from pathlib import Path
import cv2

from scripts.m22_features import bank, VIDEO_HASH, digest
from scripts.m21_flow import images, trace, fingerprint


def clock(rate):
    if rate=='half':
        return list(range(0,6000,50)),6000
    if rate=='double':
        return sorted([*range(0,750,25),*range(12,750,25)]),750
    if rate=='one':
        return list(range(0,6000,25)),6000
    raise ValueError(rate)


def generate(root,video,rate):
    cv2.setNumThreads(1)
    times,stop = clock(rate)
    boxes = bank(root,rate=='double')
    out = root/(rate+'.jsonl')
    if out.exists() or digest(video)!=VIDEO_HASH or rate=='one':
        raise ValueError('Wrong video, rate or output')
    gray = iter(images(video))
    buf = [next(gray)]
    tmp = out.with_suffix('.partial')
    with tmp.open('x') as f:
        for i,t in enumerate(times):
            end = times[i+1] if i+1<len(times) else stop
            buf.extend(next(gray) for _ in range(end-t-int(end==stop)))
            a = boxes[t]
            b = boxes[end] if end<stop else []
            forward,s = trace(buf,a)
            back,_ = trace(buf[::-1],b)
            print(json.dumps(dict(start=t,anchor=fingerprint(a),forward=forward,support=s,
                                  backward=back[::-1]),allow_nan=False),file=f,flush=True)
            buf = [buf[-1]]
    tmp.rename(out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('video',type=Path)
    p.add_argument('rate',choices=['half','double'])
    generate(**vars(p.parse_args()))
