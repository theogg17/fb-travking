"""Full-clip optical-flow experiment. No identity labels or metric coordinates."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.m21_flow import candidates,fingerprint,profile,CONFIG,read_run,digest
from scripts.m2_track import assignments,iou

MODES = ('forward','bidirectional','bidirectional_low','kalman_flow')


def affinity(predicted,targets):
    a,b = [np.asarray(x,float).reshape(-1,4) for x in (predicted,targets)]
    sim = iou(a,b)
    center = lambda z:(z[:,:2]+z[:,2:])/2
    distance = np.linalg.norm(center(a)[:,None]-center(b),axis=2)
    scale = (a[:,3]-a[:,1])[:,None]
    ratio = (b[:,3]-b[:,1])/scale
    distance /= scale
    return .45*sim+.55*np.exp(-3*distance), (distance<.62)&(ratio>.48)&(ratio<2.1)


def connect(flow,active,following,mode):
    # Keys are indices into the corresponding anchor, not ground-truth IDs.
    if not active or not following:
        return {}
    keys = list(active)
    a = np.asarray(flow['forward'])[:,keys]
    b = np.asarray(flow['backward'])
    score,valid = affinity(a[-1],b[-1])
    if mode!='forward':
        back,ok = affinity(a[0],b[0])
        middle,_ = affinity(a[12],b[12])
        score = .4*score+.4*back+.2*middle
        valid = (valid|ok)&(score>.22)
    matches = {}
    confidence = np.array([x[4] for x in following])
    for low in ([False,True] if mode=='bidirectional_low' else [False]):
        mask = valid & ((confidence<.30)==low)[None,:]
        if low:
            mask &= score>=.45
        for i,j in assignments(score,mask):
            matches[keys[i]] = j
            valid[i,:] = False
    return matches


def anchor_index(cache):
    cfg = profile(CONFIG)
    rows = list(read_run(cache,cfg))
    if [r['frame'] for r in rows]!=list(range(0,6000,25)):
        raise ValueError('Expected every 25th frame from 117092')
    return rows,[candidates(r,cfg) for r in rows]


def checked_flow(path,rows,boxes):
    count = 0
    with path.open() as f:
        for n,line in enumerate(f):
            data = json.loads(line)
            if n>=len(rows) or data['start']!=rows[n]['frame'] or data['anchor']!=fingerprint(rows[n]):
                raise ValueError('Anchor mismatch')
            next_boxes = boxes[n+1] if n+1<len(rows) else []
            size = 26 if n+1<len(rows) else 25
            for key,index,expected,support in [('forward',0,boxes[n],'support'),
                                                ('backward',-1,next_boxes,'reverse_support')]:
                shape = (size,len(expected),4)
                path_data = np.asarray(data[key],float)
                if (len(data[key])!=size or any(len(x)!=len(expected) for x in data[key])
                        or np.asarray(data[support]).shape!=(size-1,len(expected))
                        or not np.isfinite(path_data).all()
                        or not np.allclose(path_data.reshape(shape)[index],
                                           np.asarray(expected,float).reshape(-1,5)[:,:4],atol=.001)):
                    raise ValueError('Corrupt flow evidence')
            yield data
            count += 1
    if count!=len(rows):
        raise ValueError('Incomplete flow')


def kalman_flow(flows,boxes):
    """Use the dense Kalman association on detector anchors, coast via optical measurements."""
    from scripts.m21_track import Kalman
    tr = Kalman('kalman_low')
    for n,flow in enumerate(flows):
        strong,low = [],[]
        for k,box in enumerate(boxes[n]):
            d = dict(detection_id=k,xyxy_px=box[:4],score=box[4],source='observed' if box[4]>=.30 else 'observed_low')
            (strong if box[4]>=.30 else low).append(d)
        start = flow['start']
        initial = tr.update(start,strong,low)
        active = {d['detection_id']:d['track_id'] for d in initial}
        for offset in range(25):
            frame = start+offset
            if offset == 0:
                ds = [{k:d[k] for k in ('track_id','entity_id','source','xyxy_px','score')} for d in initial]
            else:
                tr.last = frame
                ds = []
                for k,identity in list(active.items()):
                    state = tr.tracks[identity]
                    state.predict()
                    xy = flow['forward'][offset][k]
                    if (flow['support'][offset-1][k]<3 or xy[0]<0 or xy[1]<0
                            or xy[2]>3840 or xy[3]>1906):
                        del active[k]
                        del tr.tracks[identity]
                        continue
                    d = dict(track_id=identity,entity_id=None,source='flow',xyxy_px=xy,score=None)
                    state.update(d,frame,weak=True)
                    ds.append(d)
            yield dict(frame=frame,ms=frame*40,pts=frame*3600,time_base='1/90000',detections=ds)
        # States not linked to this anchor cannot silently survive until the next one.
        tr.tracks = {k:v for k,v in tr.tracks.items() if k in active.values()}


def sequences(flows,boxes,mode):
    if mode=='kalman_flow':
        yield from kalman_flow(flows,boxes)
        return
    if mode not in MODES:
        raise ValueError('Invalid strategy')
    active = {}
    counter = 0
    for n,flow in enumerate(flows):
        current = boxes[n]
        following = boxes[n+1] if n+1<len(boxes) else []
        for k,b in enumerate(current):
            if b[4]>=.30 and k not in active:
                counter += 1
                active[k] = counter
        links = connect(flow,active,following,mode)
        for offset in range(25):
            frame = flow['start']+offset
            detections = []
            for k,identity in active.items():
                raw = current[k]
                xy = np.array(flow['forward'][offset][k])
                kind = 'flow'
                if offset == 0:
                    xy = np.array(raw[:4])
                    kind = 'observed' if raw[4]>=.30 else 'observed_low'
                elif k in links and mode!='forward':
                    back = np.array(flow['backward'][offset][links[k]])
                    xy = xy+(back-xy)*(offset/25)
                    kind = 'flow_both'
                elif any(row[k]<3 for row in flow['support'][:offset]):
                    # No prediction through a failed one-sided propagation.
                    continue
                if xy[0]<0 or xy[1]<0 or xy[2]>3840 or xy[3]>1906:
                    continue
                detections.append(dict(track_id=identity,entity_id=None,source=kind,
                                       xyxy_px=xy.round(3).tolist(),score=raw[4] if not offset else None))
            yield dict(frame=frame,ms=frame*40,pts=frame*3600,time_base='1/90000',detections=detections)
        active = {j:active[k] for k,j in links.items()}


def run(cache,flow,out,mode):
    if out.exists():
        raise FileExistsError(out)
    rows,boxes = anchor_index(cache)
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        path = Path(temp)/'tracks.jsonl'
        with path.open('w') as f:
            for row in sequences(checked_flow(flow,rows,boxes),boxes,mode):
                print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)
        meta = dict(schema='m2.1-flow',profile=digest(CONFIG),interval=25,
                    policy=mode,cache=digest(cache/'frames.jsonl'),flow=digest(flow),
                    predictions=digest(path))
        (path.parent/'manifest.json').write_text(json.dumps(meta,indent=2))
        path.parent.rename(out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('cache','flow','out'):
        p.add_argument(key,type=Path)
    p.add_argument('mode',choices=MODES)
    run(**vars(p.parse_args()))
