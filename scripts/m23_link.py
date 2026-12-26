"""Offline tracklet matching. The evidence stays independent of the MOT annotations."""
from collections import Counter,defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

# Maximum missing frames, maximum cost, minimum separation from a competitor.
POLICIES = {'strict':(50,.49,.12),'balanced':(125,.66,.075),'wide':(200,.84,.035)}


@dataclass
class Endpoint:
    frame: int
    anchor: int
    pos: np.ndarray
    height: float
    velocity: np.ndarray
    kit: str
    color: np.ndarray
    embedding: np.ndarray
    reliable: int


def end(samples,frame):
    t,p,h,_,_,_,_,_ = samples[0]
    near = [x for x in samples if abs(x[0]-t)<=100][:7]
    good = [x for x in near if x[5]]
    clean = good or near[:2]
    color = np.median([x[3] for x in clean],axis=0)
    code = np.mean([x[6] for x in clean],axis=0)
    code /= max(np.linalg.norm(code),1e-6)
    votes = Counter(x[7] for x in near if x[7]!='?')
    kit = votes.most_common(1)[0][0] if votes else '?'
    velocity = np.zeros(2)
    motion = [x for x in near[1:] if abs(x[0]-t)<=50]
    if motion:
        velocity = np.median([(x[1]-p)*25/(x[0]-t) for x in motion],axis=0)
    return Endpoint(t if frame is None else frame,t,p,h,velocity,kit,color,code,len(good))


def endpoints(rows,times,boxes,features):
    obs = defaultdict(list)
    intervals = {}
    anchors = set(times)
    for i,row in enumerate(rows):
        if row['frame']!=i or row['ms']!=i*40 or row['pts']!=3600*i:
            raise ValueError('Broken clock')
        if i in anchors:
            lookup = {tuple(b):j for j,b in enumerate(boxes[i])}
            colors,labels,clean,codes = features[i]
        seen = set()
        for d in row['detections']:
            k = d['track_id']
            direct = d['source'] in ('observed','observed_low')
            if (d['entity_id'] is not None or k in seen or direct!=(i in anchors)
                    or (not direct and d['source'] not in ('flow','flow_both'))):
                raise ValueError('Invalid observation or repeated identity')
            seen.add(k)
            intervals.setdefault(k,[i,i])[1] = i
            if direct:
                x,y,r,b = d['xyxy_px']
                j = lookup[x,y,r,b,d['score']]
                obs[k].append((i,np.array([(x+r)/2,(y+b)/2]),b-y,colors[j],
                               labels[j],clean[j],codes[j],d['kit']))
    if len(rows)!=6000 or set(intervals)!=set(obs):
        raise ValueError('Incomplete timeline')
    return {k:(end(obs[k],intervals[k][0]),end(obs[k][::-1],intervals[k][1]))
            for k in sorted(obs)}


def candidate(a,b):
    gap = b.frame-a.frame-1
    if gap<0 or gap>200 or (a.kit!='?' and b.kit!='?' and a.kit!=b.kit):
        return None
    dt = (b.anchor-a.anchor)/25
    if dt<=0:
        raise ValueError('Out-of-order anchors')
    h = (a.height+b.height)/2
    ratio = abs(np.log(a.height/b.height))
    if ratio>.5 or np.linalg.norm(a.pos-b.pos)>h*(4*dt+.4):
        return None
    unknown = '?' in (a.kit,b.kit)
    weak = min(a.reliable,b.reliable)==0
    if (unknown or weak) and gap>50:
        return None
    delta = b.pos-a.pos
    seconds = min(dt,1.8)
    errors = [np.linalg.norm(delta-v*seconds)/h for v in (a.velocity,b.velocity)]
    motion = (min(errors)*.6+max(errors)*.4)/(.55+dt)
    distance = np.linalg.norm(delta)/h/(dt+.35)
    color = np.linalg.norm(a.color-b.color)
    visual = 1-np.clip(a.embedding@b.embedding,-1,1)
    if motion>1.45 or visual>.65 or color>2.6:
        return None
    cost = (.32*motion+.09*distance+.32*ratio+.11*color+.54*visual+
            .025*gap/25+.095*unknown+.08*weak)
    return dict(gap=gap,cost=float(cost),motion=float(motion),color=float(color),
                visual=float(visual),uncertain=bool(unknown or weak))


def assign(ids,offers,max_cost,margin):
    # A private zero-utility alternative lets every end stay open.
    n = len(ids)
    index = {k:i for i,k in enumerate(ids)}
    utility = np.zeros((n,2*n))
    for (a,b),info in offers.items():
        utility[index[a],index[b]] = max(0.,max_cost-info['cost'])
    out = []
    for i,j in zip(*linear_sum_assignment(utility,maximize=True)):
        if j>=n or utility[i,j]<=0:
            continue
        alt = max(np.delete(utility[i],j).max(),np.delete(utility[:,j],i).max(initial=0))
        lead = float(utility[i,j]-alt)
        if lead>=margin:
            a,b = ids[i],ids[j]
            out.append(dict(left=a,right=b,margin=lead,**offers[a,b]))
    return out


def resolve(ends,links):
    ids = sorted(ends,key=lambda k:ends[k][0].frame)
    incoming = {}
    outgoing = set()
    for link in links:
        a,b = link['left'],link['right']
        if a in outgoing or b in incoming or ends[a][1].frame>=ends[b][0].frame:
            raise ValueError('Non-disjoint link or branch')
        incoming[b] = a
        outgoing.add(a)
    roots = {}
    kits = {}
    for k in ids:
        root = roots[incoming[k]] if k in incoming else k
        roots[k] = root
        kits.setdefault(root,set()).update(e.kit for e in ends[k] if e.kit!='?')
    return roots,kits


def link(ends,policy):
    gap,threshold,margin = POLICIES[policy]
    offers = {}
    for a,(_,left) in ends.items():
        for b,(right,_) in ends.items():
            if 0<=right.frame-left.frame-1<=gap:
                metrics = candidate(left,right)
                if metrics is not None:
                    offers[a,b] = metrics
    proposed = assign(list(ends),offers,threshold,margin)
    # Prevent a chain of unknown observations from connecting incompatible kits.
    accepted = []
    for edge in sorted(proposed,key=lambda e:-e['margin']):
        roots,kits = resolve(ends,accepted+[edge])
        if len(kits[roots[edge['left']]])<=1:
            accepted.append(edge)
    return resolve(ends,accepted)[0],accepted


def remap(rows,roots):
    for row in rows:
        ds = [dict(d,segment_id=d['track_id'],track_id=roots[d['track_id']])
              for d in row['detections']]
        if len({d['track_id'] for d in ds})!=len(ds):
            raise ValueError('Simultaneous use of ID')
        yield dict(row,detections=ds)
