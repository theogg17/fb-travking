"""Offline evaluator for 117092. Tracking must have finished before this runs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.check117092 import LABEL_HASH,parse
from scripts.m2_track import iou,assignments
from scripts.read_m1 import digest,stream


def windows(gt):
    # Disjoint development blocks. Overlap is not an occlusion label.
    counts = [int(np.triu(iou(b,b)>=.30,1).sum()) for b in gt]
    blocks = np.asarray(counts).reshape(-1,60).sum(axis=1)
    hard = int(blocks.argmax())
    rest = np.delete(np.arange(len(blocks)),hard)
    random = np.random.default_rng(117092).choice(rest,3,replace=False)
    return dict(length=60,hard_start=60*hard,overlap_pairs=int(blocks[hard]),
                random_starts=(random*60).tolist())


def measure(samples,n_gt=22):
    """GT identities are fixed row indices in the strict MOT parser."""
    potential = Counter()
    seen = set()
    previous = {}
    switches = []
    tp = n = total = gaps = 0
    for frame,gt,ids,boxes in samples:
        if (len(gt) != n_gt or len(ids)!=len(boxes) or len(set(ids))!=len(ids)
                or any(type(k) is not int or k<1 for k in ids)):
            raise ValueError('Missing or repeated identity')
        n += 1
        total += len(ids)
        seen.update(ids)
        s = iou(gt,boxes)
        valid = s >= .5
        # Count every admissible pairing before global trajectory assignment.
        for a,b in zip(*np.nonzero(valid)):
            potential[int(a),ids[b]] += 1
        for a,b in assignments(s,valid):
            tp += 1
            if a in previous:
                t,old = previous[a]
                gaps += int(frame>t+1)
                if ids[b]!=old:
                    switches.append(frame)
            previous[a] = frame,ids[b]
    if not n:
        raise ValueError('Empty sequence')
    index = {k:j for j,k in enumerate(sorted(seen))}
    matrix = np.zeros((n_gt,len(index)),dtype=int)
    for (i,k),v in potential.items():
        matrix[i,index[k]] = v
    pairs = linear_sum_assignment(matrix,maximize=True)
    correct = int(matrix[pairs].sum())
    return dict(frames=n,tracks=len(seen),gt=n_gt*n,pred=total,tp=tp,fp=total-tp,fn=n_gt*n-tp,
                idtp=correct,idfp=total-correct,idfn=n_gt*n-correct,idf1=2*correct/(total+n_gt*n),
                fixed_box_idf1_ceiling=2*tp/(total+n_gt*n),
                local_switches=len(switches),switch_frames=switches,matched_returns=gaps)


def join(source,tracks,gt):
    for row,pred in zip(source,tracks,strict=True):
        ids = []
        for d in pred['detections']:
            ids.append(d['track_id'])
            if d.pop('entity_id') is not None:
                raise ValueError('Expected automatic predictions')
            d['track_id'] = None
        if row != pred:
            raise ValueError('M1 observations changed')
        yield row['frame'],gt[row['frame']],ids,[d['xyxy_px'] for d in row['detections']]


def verify(samples,result):
    # Optional reference package. Keep dependency notices out of JSON stdout.
    import contextlib
    import sys
    from importlib.metadata import version
    with contextlib.redirect_stdout(sys.stderr):
        from trackeval.metrics import Identity,HOTA,CLEAR
    keys = {k:j for j,k in enumerate(sorted({k for _,_,ids,_ in samples for k in ids}))}
    data = dict(num_gt_ids=22,num_tracker_ids=len(keys),num_timesteps=result['frames'],
                num_gt_dets=result['gt'],num_tracker_dets=result['pred'],
                gt_ids=[np.arange(22) for _ in samples],
                tracker_ids=[np.array([keys[k] for k in ids],int) for _,_,ids,_ in samples],
                similarity_scores=[iou(g,b) for _,g,_,b in samples])
    config = {'PRINT_CONFIG':False,'THRESHOLD':.5}
    identity = Identity(config.copy()).eval_sequence(data)
    if any(identity[k]!=result[k.lower()] for k in ['IDTP','IDFP','IDFN']):
        raise ValueError('TrackEval disagreement')
    hota = HOTA().eval_sequence(data)
    clear = CLEAR(config.copy()).eval_sequence(data)
    return dict(version=version('trackeval'),IDF1=float(identity['IDF1']),
                IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),
                **{k:float(np.mean(hota[k])) for k in ['HOTA','DetA','AssA']})


def compare(folder,gt,folders,reference=False):
    manifest = json.loads((folder/'manifest.json').read_text())
    output = dict(m1=manifest['output_hash'],start=manifest['start'],results={})
    for path in folders:
        m = json.loads((path/'manifest.json').read_text())
        pred = path/'tracks.jsonl'
        if (m['m1']!=output['m1'] or digest(pred)!=m['predictions']
                or m['policy'] in output['results']):
            raise ValueError('Inconsistent experiment')
        with pred.open() as f:
            samples = list(join(stream(folder),map(json.loads,f),gt))
            result = measure(samples)
            if reference:
                result['trackeval'] = verify(samples,result)
        output['results'][m['policy']] = result
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('labels',type=Path)
    p.add_argument('--source',type=Path)
    p.add_argument('--tracks',type=Path,nargs='+')
    p.add_argument('--trackeval',action='store_true')
    args = p.parse_args()
    if digest(args.labels)!=LABEL_HASH or bool(args.source)!=bool(args.tracks):
        p.error('Expected labels for 117092 and either both or neither of --source, --tracks')
    gt = parse(np.loadtxt(args.labels,delimiter=','))
    report = dict(labels=LABEL_HASH,development_windows=windows(gt))
    if args.source:
        report.update(compare(args.source,gt,args.tracks,args.trackeval))
    print(json.dumps(report,indent=2,allow_nan=False))
