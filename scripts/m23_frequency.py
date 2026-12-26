"""Schedule independent of MOT labels. Reuse only measured anchors and real flow."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from scripts.m22_identity import (describe, bank, load_features, evidence, iou, center, norm,
                                  associate, generate, VIDEO_HASH, WEIGHTS, digest, fingerprint)
from scripts.m22_review import review
from scripts.m21_flow import CONFIG

RATES = ('half','one','adaptive60','uniform60','adaptive120','uniform120','double')


def risk(boxes,flow):
    """First-pass optical paths with close neighbors, failed support or motion."""
    ids = [j for j,b in enumerate(boxes) if b[4]>=.30]
    if not ids:
        return 0.
    paths = np.asarray(flow['forward'])[:,ids]
    height = paths[0,:,3]-paths[0,:,1]
    pos = center(paths)
    speed = norm(pos[-1]-pos[0])/height
    support = np.asarray(flow['support'])[:,ids]
    failed = (support.min(axis=0)<3).sum()
    dist = norm(pos[::3,:,None]-pos[::3,None,:])/np.maximum(height[:,None],height)
    near = np.triu(np.clip(1-dist.min(axis=0)/.85,0,1),1)
    return float((near*(1+np.minimum(2,speed[:,None]+speed))).sum()
                 +.75*failed+.12*np.minimum(speed,3).sum())


def schedule(root,rate):
    if rate not in RATES:
        raise ValueError(rate)
    scores = []
    if rate.startswith('adaptive'):
        boxes = bank(root)
        scores = [risk(boxes[f['start']],f) for f in evidence(root,'one',boxes)]
        chosen = sorted(range(240),key=lambda s:(-scores[s],s))[:int(rate[8:])]
    elif rate.startswith('uniform'):
        chosen = range(0,240,240//int(rate[7:]))
    else:
        chosen = range(240) if rate=='double' else []
    return dict(rate=rate,seconds=sorted(chosen),risk=scores)


def load(root,plan):
    rate = plan['rate']
    if plan!=schedule(root,rate):
        raise ValueError('Unexpected plan')
    add = set(plan['seconds'])
    boxes = bank(root,bool(add))
    feats = load_features(root,boxes,bool(add))
    streams = []
    for f in evidence(root,'half' if rate=='half' else 'one',boxes):
        t = f['start']
        if t//25 not in add:
            streams.append(f)
            continue
        path = root/'midpoints'/f'{t//25:03d}'
        meta = json.loads((path/'meta.json').read_text())
        expected = {'flow.json'} if t<750 else {'appearance.npz','flow.json'}
        if (meta['video']!=VIDEO_HASH or meta['profile']!=digest(CONFIG)
                or meta['weights']!=WEIGHTS or meta['second']!=t//25
                or set(meta['files'])!=expected
                or any(digest(path/name)!=sha for name,sha in meta['files'].items())):
            raise ValueError('Corrupt midpoint evidence')
        if t>=750:
            with np.load(path/'appearance.npz',allow_pickle=False) as d:
                bb = d['boxes'].tolist()
                codes = d['codes']
                if codes.shape!=(len(bb),1152) or not np.isfinite(codes).all():
                    raise ValueError('Bad descriptor')
                boxes[t+12] = bb
                feats[t+12] = (*describe(d['patches'],bb),codes)
        pair = json.loads((path/'flow.json').read_text())
        for q,start,end in zip(pair,(t,t+12),(t+12,t+25),strict=True):
            n = end-start+int(end<6000)
            if (q['start']!=start or q['anchor']!=fingerprint(boxes[start])
                    or np.shape(q['support'])!=(n-1,len(boxes[start]))):
                raise ValueError('Incorrect interval')
            for name,idx,b in [('forward',0,boxes[start]),('backward',-1,boxes.get(end,[]))]:
                a = np.asarray(q[name]).reshape(n,len(b),4)
                if not np.isfinite(a).all() or not np.allclose(a[idx],np.array([x[:4] for x in b]).reshape(-1,4)):
                    raise ValueError('Bad endpoint')
        streams.extend(pair)
    times = [q['start'] for q in streams]
    if times!=sorted([*range(0,6000,50 if rate=='half' else 25),*(25*i+12 for i in add)]):
        raise ValueError('Missing frames')
    return times,streams,{t:boxes[t] for t in times},{t:feats[t] for t in times}


def produce(root,rate):
    plan = schedule(root,rate)
    times,streams,boxes,feats = load(root,plan)
    anchors = associate(times,streams,boxes,feats,'guard')
    corrections = review(times,anchors,boxes,feats)
    return dict(plan=plan,corrections=corrections,anchors=len(times)),times,boxes,feats,generate(
        times,6000,anchors,streams,boxes,feats)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('rate',choices=RATES)
    a = p.parse_args()
    print(json.dumps(schedule(a.root,a.rate),indent=2))
