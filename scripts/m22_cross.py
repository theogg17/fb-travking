"""Offline correction for isolated two-person occlusions. No labels or roster."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.handoff import digest, VIDEO_HASH
from scripts.seek117092 import seek
from scripts.m2_track import iou

POLICY = 'kalman_xy_cross'


def features(rgb, detections):
    """Sample central torso pixels outside other boxes, retaining luminance."""
    result = {}
    boxes = np.array([d['xyxy_px'] for d in detections]).reshape(-1, 4)
    overlap = iou(boxes, boxes)
    np.fill_diagonal(overlap, 0)
    for j, (x,y,r,b) in enumerate(boxes):
        w,h = r-x,b-y
        if w<8 or h<24:
            continue
        x1,x2 = round(x+.27*w),round(x+.73*w)
        y1,y2 = round(y+.22*h),round(y+.52*h)
        crop = rgb[y1:y2,x1:x2]
        mask = np.ones(crop.shape[:2],dtype=bool)
        for l in np.flatnonzero(overlap[j]):
            a,c,u,v = np.rint(boxes[l]).astype(int)
            mask[max(0,c-y1):max(0,v-y1),max(0,a-x1):max(0,u-x1)] = False
        if mask.size and mask.mean()>=.60:
            result[detections[j]['detection_id']] = np.median(crop[mask],axis=0)
    return result


def distance(a,b):
    return np.linalg.norm(a[:2]-b[:2])/max(a[2],b[2])


def decision(history, start, end, pair):
    # Both before and after must show separated, reliable torsos.
    def clean(t):
        a,b = (history[t].get(k) for k in pair)
        return (a is not None and b is not None and distance(a,b)>.40
                and np.isfinite([a,b]).all())
    before = [t for t in range(max(0,start-25),start) if clean(t)][-8:]
    after = [t for t in range(end,min(len(history),end+12)) if clean(t)][:6]
    if len(before)<4 or len(after)<3:
        return None
    left,right = [np.array([[history[t][k] for k in pair] for t in times])
                  for times in (before,after)]
    a,b = [np.median(s[:,:,3:],axis=0) for s in (left,right)]
    contrast = min(np.linalg.norm(x[0]-x[1]) for x in (a,b))
    t = np.array(before,dtype=float)
    t -= t.mean()
    v = (t[:,None,None]*left[:,:,:2]).sum(axis=0)/(t@t)
    dt = np.array(after)-np.mean(before)
    predicted = left[:,:,:2].mean(axis=0)+dt[:,None,None]*v
    scale = np.median(left[:,:,2])

    def costs(order):
        appearance = np.linalg.norm(a-b[order],axis=1).mean()
        motion = np.median(np.linalg.norm(predicted-right[:,order,:2],axis=2))/scale
        return float(appearance),float(motion)
    c,m = costs([0,1])
    alt,other = costs([1,0])
    # Conservative vetoes for similar uniforms, direction changes and noisy crops.
    swap = contrast>=18 and alt<c*.55 and m-other>.15 and other<.45
    return dict(contrast=float(contrast),color=[c,alt],motion=[m,other],swap=bool(swap))


def correct(rows, colors):
    """Input rows are modified in place. Only original track IDs can be exchanged."""
    history = []
    for i,(row,frame) in enumerate(zip(rows,colors,strict=True)):
        if row['frame']!=rows[0]['frame']+i:
            raise ValueError('Non-contiguous segment')
        points = {}
        for d in row['detections']:
            x,y,r,b = d['xyxy_px']
            k = d['track_id']
            if k in points or d['entity_id'] is not None:
                raise ValueError('Expected unique, automatic tracks')
            rgb = frame.get(d['detection_id'],[np.nan]*3)
            points[k] = np.array([(x+r)/2,(y+b)/2,b-y,*rgb])
        history.append(points)
    events = []
    last = {}
    locked = {}
    for t,now in enumerate(history):
        for k in list(now):
            prev = last.get(k)
            if prev is None or not 2<=t-prev<=6 or locked.get(k,-1)>=t:
                continue
            neighbors = [j for j in now if j!=k and j in history[prev]
                         and distance(now[k],now[j])<.55
                         and distance(history[prev][k],history[prev][j])<.55
                         and all(j in history[u] for u in range(prev+1,t))]
            if len(neighbors)!=1:
                continue
            j = neighbors[0]
            if locked.get(j,-1)>=t:
                continue
            info = decision(history,prev+1,t,(k,j))
            if info is None:
                continue
            events.append(dict(frame=rows[t]['frame'],pair=[k,j],missing=t-prev-1,**info))
            if info['swap']:
                mapping = {k:j,j:k}
                for u in range(t,len(rows)):
                    history[u] = {mapping.get(p,p):v for p,v in history[u].items()}
                    for d in rows[u]['detections']:
                        d['track_id'] = mapping.get(d['track_id'],d['track_id'])
                locked[k] = locked[j] = t+11
        last.update(dict.fromkeys(now,t))
    return events


def run(video,root,out):
    if digest(video)!=VIDEO_HASH or out.exists():
        raise ValueError('Wrong video or existing destination')
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        for start in (1440,1920,2220,5940):
            src = root/str(start)
            meta = json.loads((src/'manifest.json').read_text())
            path = src/'tracks.jsonl'
            if meta['policy']!='kalman_xy' or digest(path)!=meta['predictions']:
                raise ValueError('Wrong base run')
            rows = list(map(json.loads,path.read_text().splitlines()))
            colors = []
            for row,(t,_,_,_,rgb) in zip(rows,seek(video,VIDEO_HASH,start,1,start+60),strict=True):
                if row['frame']!=t:
                    raise ValueError('Clock mismatch')
                colors.append(features(rgb,row['detections']))
            events = correct(rows,colors)
            dest = Path(tmp)/str(start)
            dest.mkdir()
            tracks = dest/'tracks.jsonl'
            tracks.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
            meta.update(policy=POLICY,base=meta['predictions'],predictions=digest(tracks),
                        events=events,video=VIDEO_HASH,schema='m2.2-cross')
            (dest/'manifest.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
            print(start,events)
        Path(tmp).rename(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('video','root','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
