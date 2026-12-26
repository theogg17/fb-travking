"""Compare cached views, or apply a frozen policy without access to labels."""
import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.check117092 import parse, LABEL_HASH, VIDEO_HASH
from scripts.detect import digest
from scripts.evaluate import matches
from scripts.panorama import profile, WEIGHTS

BASE = dict(modes=['baseline'], threshold=.3, nms=.5, width=1.0)


def read_run(folder, cfg):
    meta = json.loads((folder/'meta.json').read_text())
    if (meta['video'] != cfg['video_sha256'] or meta['weights'] != WEIGHTS
            or any(meta[k] != cfg[k] for k in ('layouts','gamma','wh'))):
        raise ValueError('Incompatible cache')
    count = 0
    with (folder/'frames.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if (row['frame'] != meta['start'] + count*meta['step']
                    or set(row['results']) != set(meta['modes'])):
                raise ValueError('Incomplete run or wrong views')
            count += 1
            yield row
    if not count or count != meta['sampled']:
        raise ValueError('Truncated run')


def filter_field(row, cfg):
    poly = np.asarray(cfg['field'],np.float32)
    return {key:[b for b in result['boxes']
                 if cv2.pointPolygonTest(poly, ((b[0]+b[2])/2,b[3]),True) >= -cfg['margin']]
            for key,result in row['results'].items()}


def fuse(boxes, keep, nms):
    """Each suppressed box can vote for at most one retained box."""
    arr = np.asarray(boxes,float)
    xy = arr[:,:4]
    area = np.prod(xy[:,2:] - xy[:,:2], axis=1)
    lo = np.maximum(xy[:,None,:2],xy[keep,:2])
    hi = np.minimum(xy[:,None,2:],xy[keep,2:])
    intersection = np.prod(np.maximum(0,hi-lo),axis=2)
    iou = intersection/(area[:,None]+area[keep]-intersection)
    best = iou.argmax(axis=1)
    best[keep] = np.arange(len(keep))
    valid = iou.max(axis=1) > nms
    valid[keep] = True
    weights = (best[:,None] == np.arange(len(keep))) * (valid*arr[:,4])[:,None]
    arr[keep,:4] = weights.T @ xy / weights.sum(axis=0)[:,None]
    return arr.tolist()


def select(views, modes, threshold, nms, width, fusion=False):
    boxes = [b for mode in modes for b in views[mode] if b[4] >= threshold]
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes([[x,y,r-x,b-y] for x,y,r,b,_ in boxes],
                            [b[4] for b in boxes],0.,nms)
    keep = np.asarray(keep,dtype=int).ravel()
    if fusion:
        boxes = fuse(boxes,keep,nms)
    out = []
    for i in keep:
        x,y,r,b,s = boxes[i]
        pad = (1-width)*(r-x)/2
        out.append([x+pad,y,r-pad,b,s])
    return out


def score(data, policy):
    tp = fp = fn = small = found = 0
    cost = []
    errors = []
    for row,views,gt in data:
        pred = select(views, **policy)
        a,_ = matches(gt,pred)
        low = gt[:,3]-gt[:,1] < 50
        small += int(low.sum())
        found += int(low[a].sum())
        tp += len(a)
        fp += len(pred)-len(a)
        fn += len(gt)-len(a)
        cost.append(sum(row['results'][k]['seconds'] for k in policy['modes']))
        errors.append([row['frame'],len(pred)-len(a),len(gt)-len(a)])
    return dict(policy=policy,tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),below50=[found,small],
                median_s=float(np.median(cost)),errors=errors)


def search(data):
    modes = list(data[0][1])
    groups = [[k] for k in modes]
    groups += [['band','adaptive'],['adaptive','adaptive_gamma'],['band','band_gamma'],
               ['band_gamma','adaptive_gamma'],['band','adaptive_gamma']]
    groups = [g for g in groups if set(g) <= set(modes)]
    trials = []
    for group in groups:
        for t,n,w,f in product([.15,.2,.25,.3,.35,.4,.45,.5],[.4,.5,.6],[1.,.9],[False,True]):
            trials.append(score(data,dict(modes=group,threshold=t,nms=n,width=w,fusion=f)))
    # Prefer higher recall and then fewer forward passes for exact F1 ties.
    trials.sort(key=lambda r:(-r['f1'],-r['recall'],r['median_s']))
    winners = [next(r for r in trials if r['policy']['modes']==g) for g in groups]
    return dict(trials=len(trials),selected=trials[0]['policy'],best_by_view=winners,
                defaults=[score(data,dict(BASE,modes=g)) for g in groups if len(g)==1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('profile',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--labels',type=Path)
    p.add_argument('--tune',action='store_true')
    args = p.parse_args()
    cfg = profile(args.profile)
    rows = read_run(args.folder,cfg)
    if not args.labels:
        if args.tune:
            p.error('Search requires labels')
        for row in rows:
            row['boxes'] = select(filter_field(row,cfg),**cfg['selected'])
            del row['results']
            print(json.dumps(row,allow_nan=False))
        return
    if digest(args.labels) != cfg['labels_sha256']:
        p.error('Wrong reference')
    if cfg['video_sha256'] == VIDEO_HASH:
        if cfg['labels_sha256'] != LABEL_HASH:
            p.error('Wrong labels for 117092')
        gt = parse(np.loadtxt(args.labels,delimiter=','))
        def reference(i):
            return gt[i]
    else:
        refs = json.loads(args.labels.read_text())
        def reference(i):
            return np.asarray(refs[str(i)],float).reshape(-1,4)
    data = [(r,filter_field(r,cfg),reference(r['frame'])) for r in rows]
    indices = [r['frame'] for r,_,_ in data]
    if cfg['video_sha256'] == VIDEO_HASH:
        if indices != list(range(0 if args.tune else 125,6000,250)):
            p.error('Wrong development or check sample')
        if any(abs(r['ms']-40*r['frame']) > .01 for r,_,_ in data):
            p.error('Wrong timestamps')
    if not sum(len(g) for _,_,g in data):
        p.error('At least one reference box required')
    original = dict(cfg,field=cfg.get('original_field',cfg['field']))
    old = [(r,filter_field(r,original),g) for r,_,g in data]
    report = dict(video=cfg['video_sha256'],labels=cfg['labels_sha256'],frames=indices,
                  baseline=score(old,BASE),baseline_refined=score(data,BASE))
    if args.tune:
        report.update(search(data))
        report['selected_original_field'] = score(old,report['selected'])
    else:
        report['candidate'] = score(data,cfg['selected'])
        report['selected_original_field'] = score(old,cfg['selected'])
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
