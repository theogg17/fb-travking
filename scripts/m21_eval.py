"""Evaluate after association. Fixed detection lineage required for high and weak boxes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check117092 import LABEL_HASH,parse
from scripts.m21_track import inputs, POLICIES, track
from scripts.m2_eval import measure,verify
from scripts.m2_track import assignments,iou
from scripts.read_m1 import digest


def reference(path):
    if digest(path)!=LABEL_HASH:
        raise ValueError('Not 117092')
    return parse(np.loadtxt(path,delimiter=','))


def summary(samples):
    result = measure(samples)
    result.pop('switch_frames')
    result['trackeval'] = verify(samples,result)
    return result


def check(rows,predictions,gt,policy):
    samples = []
    recovered = 0
    recovered_tp = 0
    for (row,weak),pred in zip(rows,predictions,strict=True):
        detections = pred['detections']
        original = row['detections']
        if dict(pred,detections=original)!=row or len(detections)<len(original):
            raise ValueError('Modified frame or missing detections')
        known = {d['detection_id']:d for d in weak}
        ids,boxes = [],[]
        for j,d in enumerate(detections):
            k = d['track_id']
            if j<len(original):
                if d!=dict(original[j],track_id=k,entity_id=None,recovered=False):
                    raise ValueError('Altered M1 detection')
            else:
                candidate = known.pop(d['detection_id'],None)
                if (not policy.endswith('_low') or not candidate or
                        d!=dict(candidate,track_id=k,entity_id=None,recovered=True)):
                    raise ValueError('Invalid recovery')
                recovered += 1
            boxes.append(d['xyxy_px'])
            ids.append(k)
        g = gt[row['frame']]
        s = iou(g,boxes)
        recovered_tp += sum(j>=len(original) for _,j in assignments(s,s>=.5))
        samples.append((row['frame'],g,ids,boxes))
    return dict(summary(samples),recovered=recovered,recovered_matches=recovered_tp)


def evaluate(folder,cache,gt):
    rows = list(inputs(folder,cache))
    results = {}
    for policy in POLICIES:
        predictions = list(track(rows,policy))
        results[policy] = check(rows,predictions,gt,policy)
    return dict(start=rows[0][0]['frame'],frames=len(rows),m1=digest(folder/'frames.jsonl'),
                cache=digest(cache/'frames.jsonl'),results=results)


def report(root,labels):
    gt = reference(labels)
    windows = {}
    for name,start in [('r2220',2220),('r1920',1920),('r1440',1440),('hard',5940)]:
        data = evaluate(root/('m2-'+name),root/name,gt)
        if data['start']!=start or data['frames']!=60:
            raise ValueError('Incorrect development block')
        windows[name] = data
    aggregate = {}
    for policy in POLICIES:
        items = [windows[n]['results'][policy] for n in ('r2220','r1920','r1440')]
        aggregate[policy] = dict(
            **{key:float(np.mean([r['trackeval'][key] for r in items])) for key in ('IDF1','HOTA','AssA')},
            **{key:sum(r['trackeval'][key] for r in items) for key in ('IDSW','Frag')},
            **{key:sum(r[key] for r in items) for key in ('tp','fp','fn','recovered','recovered_matches')})
    return dict(labels=LABEL_HASH,random_macro=aggregate,windows=windows)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('labels',type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
