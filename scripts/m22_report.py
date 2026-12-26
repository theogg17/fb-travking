"""Combine scored runs and independently test retrieval within the same kit."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.m22_identity import bank,load_features,digest
from scripts.m22_score import BLUE,reference,iou,assignments

RUNS = ['bidirectional_low',*[f'm22-one-{m}' for m in ('geometry','kit','visual','memory','guard_color','guard','review')],
        'm22-half-guard','m22-half-guard-short','m22-one-guard-short','m22-double-guard']


def retrieval(root,gt):
    boxes = bank(root)
    features = load_features(root,boxes,False)
    matched = {}
    for t,b in boxes.items():
        s = iou(gt[t],[d[:4] for d in b])
        matched[t] = {a+1:j for a,j in assignments(s,s>=.50)
                      if a not in (0,21) and features[t][2][j]}
    out = {}
    for delay in (25,75):
        n = color = embedding = candidates = combined = 0
        chance = 0.
        for t,query in matched.items():
            if t+delay not in matched:
                continue
            gallery = matched[t+delay]
            for pid,j in query.items():
                ids = [i for i in gallery if (i in BLUE)==(pid in BLUE)]
                if pid not in ids or len(ids)<5:
                    continue
                js = [gallery[i] for i in ids]
                dist = np.linalg.norm(features[t+delay][0][js]-features[t][0][j],axis=1)
                sim = features[t+delay][3][js]@features[t][3][j]
                fused = sim/max(sim.std(),1e-6)-dist/max(dist.std(),1e-6)
                combined += int(ids[fused.argmax()]==pid)
                n += 1
                color += int(ids[dist.argmin()]==pid)
                embedding += int(ids[sim.argmax()]==pid)
                candidates += len(ids)
                chance += 1/len(ids)
        out[str(delay)] = dict(queries=n,color=color,embedding=embedding,combined=combined,mean_pool=candidates/n,chance=chance/n)
    return out


def aggregate(root,labels):
    results = {}
    for name in RUNS:
        path = root/name
        result = json.loads((path/'score.json').read_text())
        meta = json.loads((path/'manifest.json').read_text())
        if digest(path/'tracks.jsonl')!=result['predictions'] or result['predictions']!=meta['predictions']:
            raise ValueError('Changed predictions')
        result['decisions'] = meta.get('decisions',[])
        results[name] = result
    return dict(labels=digest(labels),retrieval=retrieval(root,reference(labels)),results=results)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('labels',type=Path)
    print(json.dumps(aggregate(**vars(p.parse_args())),indent=2,allow_nan=False))
