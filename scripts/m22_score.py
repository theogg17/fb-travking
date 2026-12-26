"""Reference evaluation only. Kit groups are manual annotations, never model inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from scripts.m21_continuity import streaks
from scripts.m21_eval import reference, summary, assignments, iou, digest
from scripts.m22_features import bank
from scripts.m22_evidence import clock

BLUE = {2,3,4,5,7,9,11,14,15,18}
# Visual candidate indices in the original M1 cache, zero-based, for an audit only.
OFFICIAL = {0:5,20:2,40:5,60:9,120:3,140:3,160:15,180:4,200:7,220:9}


def encounters(gt):
    # Cluster overlapping frames for each pair, leave a second on each side.
    last = {}
    for i,g in enumerate(gt):
        overlap = np.triu(iou(g,g),1)
        for a,b in zip(*np.where(overlap>=.15)):
            if a in (0,21) or b in (0,21):
                continue
            pair = (int(a),int(b))
            if pair in last and i-last[pair][1]<=25:
                last[pair][1] = i
            else:
                if pair in last:
                    yield pair,last[pair]
                last[pair] = [i,i]
    yield from last.items()


def crossing_scores(events,matched):
    result = {k:dict(events=0,complete=0,retained=0,swapped=0)
              for k in ('same','different')}
    for (a,b),(start,end) in events:
        if start<25 or end+25>=len(matched):
            continue
        group = 'same' if ((a+1 in BLUE)==(b+1 in BLUE)) else 'different'
        counts = result[group]
        counts['events'] += 1
        before,after = [(matched[t].get(a),matched[t].get(b)) for t in (start-25,end+25)]
        if None in before+after:
            continue
        counts['complete'] += 1
        counts['retained'] += int(before==after)
        counts['swapped'] += int(before==after[::-1])
    return result


def score(path,gt,events,boxes):
    meta = json.loads((path/'manifest.json').read_text())
    pred = path/'tracks.jsonl'
    if digest(pred)!=meta['predictions']:
        raise ValueError('Wrong predictions')
    base = 'rate' not in meta
    times,stop = clock(meta.get('rate','one'))
    if not base:
        for f,h in meta['inputs'].items():
            if digest(path.parent/f)!=h:
                raise ValueError('Changed inputs')
        if path.name.endswith('-short'):
            stop = 750
        if meta['frames']!=stop:
            raise ValueError('Wrong length')
    samples = []
    matched = []
    kit = Counter()
    officials = {}
    anchors = set(times)
    with pred.open() as f:
        for t,row in enumerate(map(json.loads,f)):
            if t!=row['frame'] or row['ms']!=40*t or row['pts']!=3600*t:
                raise ValueError('Clock mismatch')
            ds = row['detections']
            if any(d['source'].startswith('observed')!=(t in anchors) for d in ds):
                raise ValueError('Provenance mismatch')
            ids = [d['track_id'] for d in ds]
            xy = [d['xyxy_px'] for d in ds]
            samples.append((t,gt[t],ids,xy))
            s = iou(gt[t],xy)
            pairs = assignments(s,s>=.5)
            matched.append({a:ids[b] for a,b in pairs})
            if base or t not in anchors:
                continue
            for a,b in pairs:
                label = ds[b]['kit']
                expected = 'Y' if a==0 else 'R' if a==21 else 'B' if a+1 in BLUE else 'W'
                group = 'keeper' if a in (0,21) else 'field'
                kit[group] += 1
                kit[group+'_correct'] += int(label==expected)
                kit[group+'_unknown'] += int(label=='?')
                kit['players_as_ref'] += int(label=='F')
            if t%25==0 and t//25 in OFFICIAL:
                candidate = boxes[t][OFFICIAL[t//25]][:4]
                officials[t//25] = next((d['kit'] for d in ds if d['xyxy_px']==candidate),'missing')
                kit['other_ref_at_audit'] += sum(d['kit']=='F' and d['xyxy_px']!=candidate for d in ds)
    if len(samples)!=stop:
        raise ValueError('Truncated predictions')
    result = summary(samples)
    result.update(crossings=crossing_scores(events,matched),continuity=streaks(matched),
                  kit=dict(kit),officials=officials,predictions=meta['predictions'])
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('labels',type=Path)
    p.add_argument('names',nargs='+')
    args = p.parse_args()
    gt = reference(args.labels)
    events = list(encounters(gt))
    boxes = bank(args.root)
    for name in args.names:
        result = score(args.root/name,gt,events,boxes)
        (args.root/name/'score.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print(name,result['trackeval'],result['crossings'],result['kit'],result['officials'],flush=True)
