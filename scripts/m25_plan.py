"""Label-free offline continuation and review proposals. Uses M2.3 boxes only."""
from collections import Counter, defaultdict
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.m24_build import BASE, digest


def read(source):
    if digest(source) != BASE:
        raise ValueError('Expected frozen 117092 double / balanced JSONL')
    with source.open() as stream:
        return [json.loads(line) for line in stream]


def nodes(rows, split):
    pieces = []
    last = {}
    for f, row in enumerate(rows):
        seen = set()
        for d in row['detections']:
            t = d['track_id']
            if t in seen or row['frame'] != f or d['entity_id'] is not None:
                raise ValueError('Invalid automatic track')
            seen.add(t)
            x,y,u,v = d['xyxy_px']
            p = ((x+u)/2, (y+v)/2, v-y)
            old = last.get(t)
            if old and old['end']==f-1:
                a,b,h = old['points'][-1]
                jump = math.hypot(p[0]-a,p[1]-b)/h
                if jump>split:
                    old = None
            if old is None or old['end']!=f-1:
                old = dict(t=t,start=f,points=[],kits=[],track=len(pieces))
                pieces.append(old)
                last[t] = old
            old['points'].append(p)
            old['kits'].append(d['kit'])
            old['end'] = f
    for p in pieces:
        arr = np.array(p.pop('points'))
        delta = min(12,len(arr)-1)
        for label,a in [('first',arr),('last',arr[::-1])]:
            v = (a[delta,:2]-a[0,:2])/max(delta,1)
            p[label] = (*a[0],*v)
        p['kit'] = Counter(p.pop('kits')).most_common(1)[0][0]
    return pieces


def costs(pieces, kit_penalty, bonus, window):
    n = len(pieces)
    scores = np.full((n,n), 100.)
    for i,a in enumerate(pieces):
        x,y,h,vx,vy = a['last']
        for j,b in enumerate(pieces):
            dt = b['start']-a['end']
            if dt>window:
                break
            if dt<=0:
                continue
            u,v,r,wu,wv = b['first']
            scale = (h+r)/2
            dx,dy = u-x,v-y
            dist = math.hypot(dx,dy)/scale
            if dist>.7+.18*dt or max(h/r,r/h)>2:
                continue
            span = min(dt,20)
            forward = math.hypot(dx-span*vx,dy-span*vy)/scale
            backward = math.hypot(dx+span*wu,dy+span*wv)/scale
            diff = a['kit']!=b['kit'] and '?' not in (a['kit'],b['kit'])
            scores[i,j] = ((.25*dist+.375*(forward+backward))/(.28+.045*dt)
                           +.8*abs(math.log(h/r))+.008*dt+kit_penalty*diff-bonus*(a['t']==b['t']))
    return scores


def link(pieces, scores, threshold):
    n = len(pieces)
    weight = np.maximum(0,threshold-scores)
    # An assignment on zero-weight filler edges leaves the corresponding ends open.
    parent = {int(j):int(i) for i,j in zip(*linear_sum_assignment(weight,maximize=True)) if weight[i,j]>0}
    chains = []
    for j,p in enumerate(pieces):
        i = parent.get(j)
        if i is not None and (i>=j or pieces[i]['end']>=p['start']):
            raise ValueError('Invalid continuation')
        chains.append(chains[i] if i is not None else j+1)
    return chains


def materialize(rows,pieces,chains):
    by_start = {(p['start'],p['t']):c for p,c in zip(pieces,chains,strict=True)}
    active = {}
    for row in rows:
        f = row['frame']
        ids = []
        for d in row['detections']:
            k = d['track_id']
            if (f,k) in by_start:
                active[k] = by_start[f,k]
            ids.append(active[k])
        if len(set(ids))!=len(ids):
            raise ValueError('Simultaneous identity')
        yield ids


PROFILES = {
    'local':(.35,.45,.25,38,1.1),
    'motion':(.25,0,.1,65,1.65),
    'kit':(.25,.6,.15,65,1.65),
    'extended':(.25,.6,.15,100,2.2),
    'gaps':(100,.6,.15,65,1.65),
}


def generate(rows, profile):
    split,kit,bonus,window,threshold = PROFILES[profile]
    parts = nodes(rows,split)
    matrix = costs(parts,kit,bonus,window)
    chains = link(parts,matrix,threshold)
    return list(materialize(rows,parts,chains))


def queue(rows):
    """One initial pass. New trajectories and re-entries compete for review time."""
    tracks = defaultdict(list)
    for f,row in enumerate(rows):
        for d in row['detections']:
            tracks[d['track_id']].append((f,d))
    initial, events = [], []
    for k,items in tracks.items():
        for j,(f,d) in enumerate(items):
            if d['kit']=='F' and not j:
                continue
            base = dict(t=k,f=f)
            if f==0:
                initial.append(dict(base,reason='Inicio',score=d['score']))
                continue
            gap = f-items[j-1][0]-1 if j else 0
            changed = j and d['previous_id']!=items[j-1][1]['previous_id']
            if j and not (changed or gap>=4):
                continue
            remaining = len(items)-j
            weight = 1 if not j else min(.85,.20+.34*changed+.01*gap)
            reason = 'Nueva trayectoria' if not j else ('Cambio de origen' if changed else 'Reaparición')
            events.append(dict(base,score=round(weight*remaining,3),reason=reason))
    initial.sort(key=lambda q:(-q['score'],q['t']))
    return initial[:22],sorted(events,key=lambda q:(-q['score'],q['f'],q['t']))


def blocks(rows,mode):
    """Partition BEFORE querying. Each prompt is a visible box inside a fixed interval."""
    track = defaultdict(list)
    for f,r in enumerate(rows):
        for d in r['detections']:
            track[d['track_id']].append((f,d))
    out = []
    for t,items in track.items():
        cuts = [0]
        for j in range(1,len(items)):
            f,d = items[j]
            g,e = items[j-1]
            if (mode!='whole' and (d['segment_id']!=e['segment_id'] or
                    (mode=='gap' and f-g>5) or (mode=='short' and (f-g>5 or j-cuts[-1]>=250)))):
                cuts.append(j)
        for lo,hi in zip(cuts,cuts[1:]+[len(items)]):
            a,b = items[lo][0],items[hi-1][0]+1
            options = items[lo:hi]
            def quality(pair):
                f,d = pair
                confidence = d.get('score') or 0.
                return confidence-.25*abs(f-(a+b-1)/2)/(b-a)
            f,d = max(options,key=quality)
            if d['kit']=='F':
                continue
            score = (hi-lo)*(.6+.4*(d.get('score') or 0.))
            out.append(dict(t=t,f=f,lo=a,hi=b,count=hi-lo,score=round(score,3)))
    return sorted(out,key=lambda q:(-q['score'],q['f'],q['t']))
