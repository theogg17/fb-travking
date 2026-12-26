"""Online ablations for contiguous M1.1 streams. No reference labels required."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.benchmark import read_run, filter_field, select
from scripts.handoff import CONFIG, PROFILE, Field, load, profile, validate
from scripts.read_m1 import digest, stream
from scripts.m2_track import Tracker, iou, assignments

POLICIES = ('iou','motion','kalman_short','kalman','kalman_xy','kalman_low','kalman_xy_low')
F = np.eye(6)
F[0,4] = F[1,5] = 1


def measurements(boxes):
    b = np.asarray(boxes,float).reshape(-1,4)
    return np.column_stack([(b[:,:2]+b[:,2:])/2,b[:,2:]-b[:,:2]])


def position(d):
    if d.get('geometry') != 'estimated':
        return None
    return np.array([d['x_norm']*105,d['y_norm']*68])


class State:
    """State [cx,cy,w,h,vx,vy], pixels per frame. White acceleration model."""
    def __init__(self,d,t):
        z = measurements([d['xyxy_px']])[0]
        self.x = np.r_[z,0.,0.]
        self.P = np.diag((z[3]*np.array([.06,.06,.12,.12,.15,.15]))**2)
        self.seen = t
        self.xy = position(d)
        self.vxy = np.zeros(2)
        self.hits = 1

    def predict(self):
        h = max(10,self.x[3])
        self.x = F@self.x
        g = np.array([[.5,0],[0,.5],[0,0],[0,0],[1,0],[0,1]])
        self.P = F@self.P@F.T + h*h*(.025**2*g@g.T+np.diag([0,0,.04**2,.04**2,0,0]))

    def update(self,d,t,weak):
        z = measurements([d['xyxy_px']])[0]
        R = np.diag((max(z[3],10)*np.array([.05,.05,.1,.1]))**2)*(3 if weak else 1)
        K = np.linalg.solve(self.P[:4,:4]+R,self.P[:4]).T
        self.x += K@(z-self.x[:4])
        A = np.eye(6)
        A[:,:4] -= K
        self.P = A@self.P@A.T+K@R@K.T
        xy = position(d)
        if xy is not None and self.xy is not None:
            self.vxy = .7*self.vxy+.3*(xy-self.xy)/(t-self.seen)
        else:
            self.vxy = np.zeros(2)
        self.xy,self.seen = xy,t
        self.hits += 1


def associate(states,ds,t,geometry,weak=False):
    if not states or not ds:
        return []
    x = np.array([s.x for s in states])
    pred = np.column_stack([x[:,:2]-x[:,2:4]/2,x[:,:2]+x[:,2:4]/2])
    boxes = [d['xyxy_px'] for d in ds]
    overlap = iou(pred,boxes)
    z = measurements(boxes)
    dist = np.linalg.norm(z[None,:,:2]-x[:,None,:2],axis=2)/x[:,None,3]
    ratio = z[:,3]/x[:,None,3]
    valid = (dist<=.45)&(ratio>=.6)&(ratio<=1.67)
    age = np.array([t-s.seen for s in states])[:,None]
    quality = .6*overlap+.4*np.exp(-4*dist)
    if geometry:
        a = np.array([s.xy+s.vxy*(t-s.seen) if s.xy is not None else [np.nan]*2 for s in states])
        b = np.array([position(d) if d.get('geometry')=='estimated' else [np.nan]*2 for d in ds])
        gap = np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
        field = np.exp(-gap/(1+.25*age))
        quality = np.where(np.isfinite(field),.8*quality+.2*field,quality)
    if weak:
        valid &= (overlap>=.25)&(dist<=.22)&(age<=3)
        valid &= np.array([s.hits>=2 for s in states])[:,None]
    return assignments(quality,valid)


class Kalman:
    def __init__(self,policy):
        if policy not in POLICIES[2:]:
            raise ValueError('Unknown policy')
        self.geometry = '_xy' in policy
        self.low = policy.endswith('_low')
        self.ttl = 1 if policy=='kalman_short' else 6
        self.tracks = {}
        self.count = 0
        self.last = None

    def update(self,t,strong,low):
        if self.last is not None and t!=self.last+1:
            raise ValueError('Expected continuous video')
        self.last = t
        self.tracks = {k:v for k,v in self.tracks.items() if t-v.seen<=self.ttl}
        for state in self.tracks.values():
            state.predict()
        unmatched = list(self.tracks)
        output = []
        for weak,ds in [(False,strong),(True,low if self.low else [])]:
            pairs = associate([self.tracks[k] for k in unmatched],ds,t,self.geometry,weak)
            used = {j:unmatched[i] for i,j in pairs}
            unmatched = [k for k in unmatched if k not in used.values()]
            for j,d in enumerate(ds):
                if j in used:
                    k = used[j]
                    self.tracks[k].update(d,t,weak)
                elif weak:
                    continue
                else:
                    self.count += 1
                    k = self.count
                    self.tracks[k] = State(d,t)
                output.append(dict(d,track_id=k,entity_id=None,recovered=weak))
        return output


def extra(row,raw,cfg,field):
    validate(raw)
    if raw['frame']!=row['frame']:
        raise ValueError('Unsynchronized cache')
    boxes = select(filter_field(raw,cfg),**dict(cfg['selected'],threshold=.10))
    strong = [d['xyxy_px']+[d['score']] for d in row['detections']]
    if [b for b in boxes if b[4]>=.30]!=strong:
        raise ValueError('High-confidence observations changed')
    low = []
    for j,(x,y,r,b,s) in enumerate(boxes):
        if s>=.30:
            continue
        foot = [(x+r)/2,b]
        d = dict(detection_id=j,xyxy_px=[x,y,r,b],score=s,foot_px=foot,
                 review=True,role=None,source='observed_low',geometry='unstable',
                 x_norm=None,y_norm=None,x_m=None,y_m=None)
        if row['aligned']:
            m = np.asarray(row['to_reference'])
            try:
                u,v = field(np.array([foot])@m[:,:2].T+m[:,2])[0]/[105,68]
            except ValueError:
                d['geometry'] = 'invalid_ray'
            else:
                if 0<=u<=1 and 0<=v<=1:
                    d.update(x_norm=float(u),y_norm=float(v),geometry='estimated')
                else:
                    d['geometry'] = 'outside'
        low.append(d)
    return low


def inputs(folder,cache):
    cfg = profile(CONFIG)
    field = Field(load(PROFILE)[0])
    manifest = json.loads((folder/'manifest.json').read_text())
    if manifest['input_hash']!=digest(cache/'frames.jsonl'):
        raise ValueError('Not the detector cache that produced M1')
    for r,c in zip(stream(folder),read_run(cache,cfg),strict=True):
        yield r,extra(r,c,cfg,field)


def track(rows,policy):
    simple = policy in POLICIES[:2]
    tr = Tracker(policy) if simple else Kalman(policy)
    for r,weak in rows:
        ds = r['detections']
        if simple:
            ids = tr.update(r['frame'],[d['xyxy_px'] for d in ds])
            linked = [dict(d,track_id=k,entity_id=None,recovered=False) for d,k in zip(ds,ids,strict=True)]
        else:
            linked = tr.update(r['frame'],ds,weak)
        yield dict(r,detections=linked)


def run(folder,cache,out,policy):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)/'tracks.jsonl'
        with path.open('w') as f:
            for row in track(inputs(folder,cache),policy):
                print(json.dumps(row,allow_nan=False),file=f)
        meta = dict(policy=policy,m1=digest(folder/'frames.jsonl'),cache=digest(cache/'frames.jsonl'),
                    schema='m2.1',predictions=digest(path))
        (path.parent/'manifest.json').write_text(json.dumps(meta,indent=2))
        path.parent.rename(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('folder','cache','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('policy',choices=POLICIES)
    run(**vars(parser.parse_args()))
