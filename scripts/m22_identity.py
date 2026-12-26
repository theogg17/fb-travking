"""Short-term association with optional appearance and bounded gap recovery."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.m21_long import checked_flow,anchor_index
from scripts.m21_flow import fingerprint
from scripts.m22_evidence import clock
from scripts.m22_features import bank, VIDEO_HASH, WEIGHTS, digest
from scripts.m2_track import iou

MODES = ('geometry','kit','visual','memory','guard','review','guard_color')


def describe(patches,boxes):
    a = patches[:,18:54,16:48].astype(float).reshape(len(boxes),-1,3)
    rgb = np.median(a,axis=1)
    light = np.median(a.mean(2),axis=1)
    blue = np.percentile(a[:,:,2]-a[:,:,0],75,axis=1)
    warm = np.percentile(a[:,:,0]-a[:,:,2],65,axis=1)
    x = np.array([b[0] for b in boxes])
    # Clip-specific illumination falloff towards both ends.
    gain = np.clip(1-np.abs(x-1970)/2600,.48,1)
    strength = light/gain
    label = np.full(len(x),'?',dtype='<U2')
    label[(blue>7)&(strength<153)] = 'B'
    label[(strength>135)&(blue<15)] = 'W'
    label[(warm>18)&(x<1500)] = 'Y'
    label[(warm>18)&(x>2350)] = 'R'
    label[(light<59)&(blue<5)&(warm<14)&(x>1050)&(x<2800)] = 'F'
    col = np.stack([strength/85,blue/26,warm/40],axis=1)
    sim = iou([b[:4] for b in boxes],[b[:4] for b in boxes])
    np.fill_diagonal(sim,0)
    clean = (sim.max(1)<.18)&np.array([b[4]>=.3 and b[3]-b[1]>=26 for b in boxes])
    return col,label,clean


def load_features(root,boxes,extra):
    result = {}
    for name in (['main','extra'] if extra else ['main']):
        with np.load(root/(name+'.npz'),allow_pickle=False) as f:
            keys,patches,codes = f['keys'],f['patches'],f['codes']
            if (str(f['video'])!=VIDEO_HASH or str(f['weights'])!=WEIGHTS or
                    not np.isfinite(codes).all() or len(keys)!=len(codes)):
                raise ValueError('Invalid features')
            for t in np.unique(keys[:,0]).astype(int):
                mask = keys[:,0]==t
                if t in result or not np.array_equal(keys[mask,1:],[[j,*b] for j,b in enumerate(boxes[t])]):
                    raise ValueError('Detection/feature mismatch')
                result[t] = (*describe(patches[mask],boxes[t]),codes[mask])
    if set(result)!=set(boxes):
        raise ValueError('Missing samples')
    return result


def evidence(root,rate,boxes):
    if rate=='one':
        rows,bb = anchor_index(root/'keys')
        yield from checked_flow(root/'flow.jsonl',rows,bb)
        return
    times,stop = clock(rate)
    with (root/(rate+'.jsonl')).open() as f:
        for i,(t,row) in enumerate(zip(times,map(json.loads,f),strict=True)):
            end = times[i+1] if i+1<len(times) else stop
            n = end-t+int(end<stop)
            if (row['start']!=t or row['anchor']!=fingerprint(boxes[t])
                    or np.shape(row['support'])!=(n-1,len(boxes[t]))):
                raise ValueError('Bad flow clock')
            for key,idx,b in [('forward',0,boxes[t]),('backward',-1,boxes[end] if end<stop else [])]:
                a = np.asarray(row[key]).reshape(n,len(b),4)
                if not np.isfinite(a).all() or not np.allclose(a[idx],[v[:4] for v in b] if b else np.empty((0,4))):
                    raise ValueError('Wrong flow endpoints')
            yield row


def center(a):
    return (a[...,:2]+a[...,2:4])/2


def norm(a):
    return np.linalg.norm(a,axis=-1)


def solve(cost):
    # One private abstention per row. Expensive links cannot force swaps.
    n,m = cost.shape
    if not np.isfinite(cost).all():
        raise ValueError('Invalid cost')
    rr,cc = linear_sum_assignment(np.column_stack((cost,np.ones((n,n)))))
    return {int(i):int(j) for i,j in zip(rr,cc) if j<m and cost[i,j]<1}


def advance(active,states,flow,t,end,bb,obs,mode):
    if not states:
        return {}
    a = np.array(flow['forward'])
    b = np.array(flow['backward'])
    z = np.array(bb)
    mid = len(a)//2
    keys = list(states)
    index = {k:i for i,k in enumerate(keys)}
    s = [states[k] for k in keys]
    past = np.array([q['box'] for q in s])
    dt = np.array([(end-q['time'])/25 for q in s])
    h = (past[:,3]-past[:,1])[:,None]
    ratio = (z[:,3]-z[:,1])/h
    penalty = np.abs(np.log(ratio))
    v = np.array([q['v'] for q in s])
    extrap = center(past)+v*np.minimum(dt,1.6)[:,None]
    velocity = norm(extrap[:,None]-center(z))/h
    direct = norm(center(past)[:,None]-center(z))/h
    cost = .42+.06*dt[:,None]+.44*velocity/dt[:,None]+.14*direct/dt[:,None]
    for j,k in active.items():
        i = index[k]
        err = norm(center(a[[0,mid,-1],j,None])-center(b[[0,mid,-1]]))/h[i]
        residual = .45*err.mean(0)+.55*np.minimum(err[0],err[2])
        cost[i] = 1.38*residual+.15*velocity[i]/max(.6,dt[i])
    cost += .55*penalty + np.where(z[:,4]<.30,.15,0)
    col,lab,clean,code = obs
    if mode!='geometry':
        past_col = np.array([q['color'] for q in s])
        cd = norm(past_col[:,None]-col)
        quality = np.where(clean,1,.45)
        cost += .23*(np.minimum(cd,2.6)-.75)*quality
        if mode in ('visual','memory','guard'):
            query = np.array([q['code'] for q in s])
            cos = (query@code.T)/np.maximum(.001,norm(query)[:,None])
            cost += .95*(.69-cos)*quality
    if mode in ('guard','guard_color'):
        # Do not grow a dormant track from a weak detection.
        dormant = np.array([q['time']<t for q in s])
        cost[dormant[:,None] & (z[:,4]<.30)] = 10
        prior = np.array([q['kit'] for q in s])
        different = (prior[:,None]!=lab)&(prior[:,None]!='?')&(lab!='?')
        cost += different*quality*.63
        cost += .10*(z[:,4]<.3)
        cost += np.minimum(.40,cd*.10)*quality
    cost[(penalty>.65)|(direct>4.5*dt[:,None]+.5)] = 10
    return {keys[i]:j for i,j in solve(cost).items()}


def associate(times,flows,boxes,features,mode):
    states = {}
    count = 0
    links = {}
    anchors = {}
    for n,t in enumerate(times):
        obs = features[t]
        col,lab,clean,code = obs
        active = {j:k for k,j in links.items()}
        for j,box in enumerate(boxes[t]):
            if j not in active:
                if box[4]<.30:
                    continue
                count += 1
                active[j] = count
            k = active[j]
            prev = states.get(k)
            v = np.zeros(2)
            mix = 1
            if prev:
                v = .75*(center(np.array(box))-center(prev['box']))*25/(t-prev['time'])+.25*prev['v']
                mix = .32 if clean[j] else 0
            kit = str(lab[j]) if not prev or (clean[j] and lab[j]!='?') else prev['kit']
            states[k] = dict(kit=kit,box=np.array(box),time=t,v=v,
                             color=col[j] if not prev else mix*col[j]+(1-mix)*prev['color'],
                             code=code[j] if not prev else mix*code[j]+(1-mix)*prev['code'])
        anchors[t] = active
        if n+1<len(times):
            end = times[n+1]
            limit = 100 if mode in ('memory','guard','guard_color') else end-t
            states = {k:q for k,q in states.items() if end-q['time']<=limit}
            links = advance(active,states,flows[n],t,end,boxes[end],features[end],mode)
    return anchors


def generate(times,stop,anchors,flows,boxes,features):
    for i,t in enumerate(times):
        # Local votes prevent a later error from relabelling the full trajectory.
        votes = defaultdict(Counter)
        for u in times[max(0,i-10):i+11]:
            if abs(u-t)>100:
                continue
            _,label,clean,_ = features[u]
            for j,k in anchors[u].items():
                if label[j]!='?':
                    votes[k][str(label[j])] += 3 if clean[j] else 1
        kits = {}
        for k,v in votes.items():
            kit,n = v.most_common(1)[0]
            if n>=.60*sum(v.values()) and (kit!='F' or n>=6):
                kits[k] = kit
        end = times[i+1] if i+1<len(times) else stop
        next_j = {k:j for j,k in anchors.get(end,{}).items()}
        a = np.array(flows[i]['forward'])
        b = np.array(flows[i]['backward'])
        support = np.minimum.accumulate(np.array(flows[i]['support']),axis=0)
        for offset in range(end-t):
            ds = []
            for j,k in anchors[t].items():
                box = boxes[t][j]
                if not offset:
                    xy = box[:4]
                    src = 'observed' if box[4]>=.3 else 'observed_low'
                else:
                    xy = a[offset,j]
                    src = 'flow'
                    if k in next_j:
                        xy = xy+(b[offset,next_j[k]]-xy)*offset/(end-t)
                        src = 'flow_both'
                    elif support[offset-1,j]<3:
                        continue
                    if min(xy[:2])<0 or xy[2]>3840 or xy[3]>1906:
                        continue
                    xy = xy.round(3).tolist()
                kit = kits.get(k,'?')
                ds.append(dict(track_id=k,entity_id=None,xyxy_px=xy,source=src,
                               score=None if offset else box[4],kit=kit,
                               role={'B':'player','W':'player','Y':'goalkeeper','R':'goalkeeper',
                                     'F':'referee_candidate'}.get(kit,'unknown')))
            frame = t+offset
            yield dict(frame=frame,ms=40*frame,pts=3600*frame,time_base='1/90000',detections=ds)


def run(root,rate,modes,short=False):
    times,stop = clock(rate)
    boxes = bank(root,rate=='double')
    features = load_features(root,boxes,rate=='double')
    flows = list(evidence(root,rate,boxes))
    if short:
        if rate=='double':
            raise ValueError('Already short')
        stop = 750
        times = [t for t in times if t<stop]
        flows = flows[:len(times)]
    files = ['keys/frames.jsonl','main.npz','flow.jsonl' if rate=='one' else rate+'.jsonl']
    if rate=='double':
        files.extend(['extra/frames.jsonl','extra.npz'])
    hashes = {f:digest(root/f) for f in files}
    for mode in modes:
        out = root/(f'm22-{rate}-{mode}'+('-short' if short else ''))
        if out.exists():
            raise FileExistsError(out)
        anchors = associate(times,flows,boxes,features,'guard' if mode=='review' else mode)
        from scripts.m22_review import review
        decisions = review(times,anchors,boxes,features) if mode=='review' else []
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/'tracks.jsonl'
            with path.open('w') as f:
                for row in generate(times,stop,anchors,flows,boxes,features):
                    print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
            meta = dict(policy=mode,decisions=decisions,rate=rate,frames=stop,inputs=hashes,predictions=digest(path))
            (Path(tmp)/'manifest.json').write_text(json.dumps(meta,indent=2))
            Path(tmp).rename(out)
        print(out,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('rate',choices=('half','one','double'))
    p.add_argument('modes',nargs='+',choices=MODES)
    p.add_argument('--short',action='store_true')
    run(**vars(p.parse_args()))
