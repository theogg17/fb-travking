"""Evidence for a separate long-run experiment: optical flow between 1 Hz anchors."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.benchmark import filter_field, select, read_run
from scripts.handoff import CONFIG, VIDEO_HASH, digest, profile, validate

PARAMS = dict(winSize=(13,13),maxLevel=2,
              criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,12,.03))
GRID = np.array([[x,y] for x in [.3,.5,.7] for y in [.23,.42,.61]],np.float32)


def candidates(row,cfg):
    validate(row)
    return select(filter_field(row,cfg),**dict(cfg['selected'],threshold=.10))


def trace(images,boxes):
    """Propagate each anchor using median torso flow. Store support, not identities."""
    b = np.array([x[:4] for x in boxes],np.float32).reshape(-1,4)
    history = [b.tolist()]
    support = []
    if not len(b):
        return [history[0] for _ in images],[[] for _ in images[1:]]
    for prev,cur in zip(images,images[1:]):
        points = (b[:,None,:2]+(b[:,None,2:]-b[:,None,:2])*GRID)/2
        src = points.reshape(-1,2)
        dst,ok,_ = cv2.calcOpticalFlowPyrLK(prev,cur,src,None,**PARAMS)
        back,again,_ = cv2.calcOpticalFlowPyrLK(cur,prev,dst,None,**PARAMS)
        valid = ((ok.ravel()==1)&(again.ravel()==1)&(np.linalg.norm(back-src,axis=1)<1.)
                 &(np.linalg.norm(dst-src,axis=1)<22)).reshape(len(b),-1)
        delta = (2*(dst-src)).reshape(points.shape)
        good = valid.sum(axis=1)>=3
        delta[~valid] = np.nan
        delta[~good] = 0.
        shift = np.nanmedian(delta,axis=1)
        b = b+np.tile(shift,2)
        history.append(b.round(3).tolist())
        support.append(valid.sum(axis=1).tolist())
    return history,support


def fingerprint(anchor):
    return hashlib.sha256(json.dumps(anchor,sort_keys=True,allow_nan=False).encode()).hexdigest()


def images(video):
    with av.open(str(video)) as reader:
        reader.streams.video[0].thread_count = 2
        n = 0
        for frame in reader.decode(video=0):
            if frame.pts!=3600*n or str(frame.time_base)!='1/90000':
                raise ValueError('Frame clock changed')
            n += 1
            yield frame.reformat(width=1920,height=953,format='gray').to_ndarray()
        if n!=6000:
            raise ValueError('Truncated clip')


def generate(video,anchors,out):
    if digest(video)!=VIDEO_HASH or out.exists():
        raise ValueError('Wrong clip or output already exists')
    cv2.setNumThreads(1)
    cfg = profile(CONFIG)
    gray = iter(images(video))
    rows = iter(anchors)
    current = next(rows)
    buf = [next(gray)]
    temp = out.with_suffix('.partial')
    with temp.open('x') as f:
        for start in range(0,6000,25):
            if current['frame']!=start:
                raise ValueError('Wrong anchor clock')
            following = next(rows) if start<5975 else None
            buf.extend(next(gray) for _ in range(25 if following else 24))
            a = candidates(current,cfg)
            b = candidates(following,cfg) if following else []
            forward,fs = trace(buf,a)
            reverse,rs = trace(buf[::-1],b)
            item = dict(start=start,anchor=fingerprint(current),forward=forward,
                        backward=reverse[::-1],support=fs,reverse_support=rs[::-1])
            print(json.dumps(item,allow_nan=False,separators=(',',':')),file=f,flush=True)
            current = following
            buf = [buf[-1]]
        if next(gray,None) is not None or next(rows,None) is not None:
            raise ValueError('Unexpected extra frames')
    temp.rename(out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('video','cache','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    generate(args.video,read_run(args.cache,profile(CONFIG)),args.out)
