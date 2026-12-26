"""Score all 6000 frames including empty frames and report anchor-only detection counts."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.m21_eval import reference,summary
from scripts.m21_long import MODES,CONFIG,digest
from scripts.m2_track import iou,assignments
from scripts.check117092 import LABEL_HASH


def score_long(folder,gt):
    meta = json.loads((folder/'manifest.json').read_text())
    path = folder/'tracks.jsonl'
    if (meta['schema']!='m2.1-flow' or meta['profile']!=digest(CONFIG)
            or meta['interval']!=25 or meta['predictions']!=digest(path)):
        raise ValueError('Different inputs')
    samples = []
    sources = Counter()
    strata = {key:Counter(tp=0,fp=0,fn=0,frames=0) for key in ('anchors','between')}
    with path.open() as f:
        for i,line in enumerate(f):
            row = json.loads(line)
            if i>=len(gt) or row['frame']!=i or row['ms']!=40*i or row['pts']!=3600*i:
                raise ValueError('Discontinuous predictions')
            ds = row['detections']
            for d in ds:
                if d['source'] not in (('flow','flow_both') if i%25 else ('observed','observed_low')):
                    raise ValueError('Inconsistent provenance')
                sources[d['source']] += 1
            boxes = [d['xyxy_px'] for d in ds]
            samples.append((i,gt[i],[d['track_id'] for d in ds],boxes))
            sim = iou(gt[i],boxes)
            tp = len(assignments(sim,sim>=.5))
            strata['between' if i%25 else 'anchors'].update(
                tp=tp,fp=len(boxes)-tp,fn=len(gt[i])-tp,frames=1)
    if len(samples)!=len(gt):
        raise ValueError('Truncated sequence')
    return dict(summary(samples),sources=dict(sources),strata=strata,**meta)


def report(root,labels):
    gt = reference(labels)
    result = {k:score_long(root/k,gt) for k in MODES}
    if (len({(v['cache'],v['flow']) for v in result.values()})!=1 or
            any(k!=v['policy'] for k,v in result.items())):
        raise ValueError('Inconsistent runs')
    return dict(labels=LABEL_HASH,results=result)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('labels',type=Path)
    print(json.dumps(report(**vars(parser.parse_args())),indent=2,allow_nan=False))
