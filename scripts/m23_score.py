"""After inference only. Full-sequence metrics plus point-by-point link audit."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.m21_eval import reference,assignments,iou,summary
from scripts.m21_continuity import streaks
from scripts.m22_score import encounters,crossing_scores
from scripts.m23_run import read,remap,digest,RATES


def endpoint_label(history,edge,width=15):
    local = [g for t,g in history if abs(t-edge)<width]
    if len(local)<5:
        return None
    label,n = Counter(local).most_common(1)[0]
    return int(label)+1 if n>=.8*len(local) else None


def audit(links,bounds,history):
    result = []
    for edge in links:
        a,b = edge['left'],edge['right']
        end,start = bounds[a][-1],bounds[b][0]
        if end>=start or edge['gap']!=start-end-1:
            raise ValueError('Overlapping or invalid link')
        x,y = endpoint_label(history[a],end),endpoint_label(history[b],start)
        verdict = 'unverified' if None in (x,y) else ('same' if x==y else 'wrong')
        l,r = endpoint_label(history[a],end,40),endpoint_label(history[b],start,40)
        context = 'unverified' if None in (l,r) else ('same' if l==r else 'wrong')
        result.append(dict(context=context,context_left=l,context_right=r,left=a,right=b,end=end,start=start,gt_left=x,gt_right=y,verdict=verdict,
                           cost=round(edge['cost'],5),margin=round(edge['margin'],5)))
    return result


def evaluate(folder,labels,verify):
    gt = reference(labels)
    events = list(encounters(gt))
    meta,rows = read(folder)
    matches = []
    bounds = defaultdict(list)
    history = defaultdict(list)
    potential = Counter()
    total = tp = 0
    samples = []
    if len(rows)!=len(gt):
        raise ValueError('Truncated prediction')
    for t,r in enumerate(rows):
        ds = r['detections']
        ids = [d['track_id'] for d in ds]
        boxes = [d['xyxy_px'] for d in ds]
        if len(ids)!=len(set(ids)) or r['frame']!=t:
            raise ValueError('Bad frame')
        for k in ids:
            bounds[k].append(t)
        s = iou(gt[t],boxes)
        valid = s>=.5
        for g,j in zip(*np.nonzero(valid)):
            potential[int(g),ids[j]]+=1
        pairs = {a:ids[j] for a,j in assignments(s,valid)}
        for g,k in pairs.items():
            history[k].append((t,g))
        matches.append(pairs)
        total += len(ids)
        tp += len(pairs)
        samples.append((t,gt[t],ids,boxes))
    old = folder/'score.json'
    cache = json.loads(old.read_text()) if old.exists() else {}
    policies = {}
    for name,data in {'base':dict(roots={k:k for k in bounds},links=[]),**meta['policies']}.items():
        roots = {int(k):v for k,v in data['roots'].items()}
        expected = {e['right']:e['left'] for e in data['links']}
        if (len(expected)!=len(data['links']) or len(set(expected.values()))!=len(expected)
                or set(bounds)!=set(roots) or any(roots[k]!=(roots[expected[k]] if k in expected else k) for k in bounds)):
            raise ValueError('Invalid chain')
        report = audit(data['links'],bounds,history)
        idx = {k:i for i,k in enumerate(sorted(set(roots.values())))}
        matrix = np.zeros((22,len(idx)),int)
        for (g,k),n in potential.items():
            matrix[g,idx[roots[k]]]+=n
        correct = int(matrix[linear_sum_assignment(matrix,maximize=True)].sum())
        matched = [{g:roots[k] for g,k in frame.items()} for frame in matches]
        result = dict(tracks=len(idx),idf1=2*correct/(total+22*len(gt)),idtp=correct,
                      continuity=streaks(matched),crossings=crossing_scores(events,matched),
                      context=dict(Counter(r['context'] for r in report)),audit=dict(Counter(r['verdict'] for r in report)),links=report)
        cached = cache.get('policies',{}).get(name,{})
        sig = digest(folder/'manifest.json')
        if (cache.get('manifest')==sig and cache.get('labels')==digest(labels)
                and 'trackeval' in cached and cached['idtp']==correct):
            result['trackeval'] = cached['trackeval']
        elif name in verify:
            full = summary([(t,g,[roots[k] for k in ids],box) for t,g,ids,box in samples])
            if correct!=full['idtp'] or full['tp']!=tp or full['pred']!=total:
                raise ValueError('Evaluator discrepancy')
            result['trackeval'] = full['trackeval']
        policies[name] = result
        print(folder.name,name,len(idx),round(result['idf1']*100,3),result['audit'],
              result.get('trackeval',{}).get('IDSW'),flush=True)
    return dict(labels=digest(labels),manifest=digest(folder/'manifest.json'),base=meta['base'],anchors=meta['anchors'],
                frames=len(rows),tp=tp,fp=total-tp,fn=22*len(rows)-tp,policies=policies)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('labels',type=Path)
    p.add_argument('rate',choices=RATES)
    p.add_argument('--verify',nargs='*',default=['base','strict','balanced'])
    a = p.parse_args()
    folder = a.root/('m23-'+a.rate)
    result = evaluate(folder,a.labels,a.verify)
    (folder/'score.json').write_text(json.dumps(result,indent=2,allow_nan=False))
