"""Min-cost continuation on observed detections only, with independent skip edges."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from scripts.m23_frequency import load, schedule


def center(b):
    return (b[..., :2]+b[..., 2:4])*.5


def norm(v):
    return np.linalg.norm(v, axis=-1)


def edges(root, rows):
    times, flows, boxes, feats = load(root, schedule(root,'double'))
    anchors = []
    n = 0
    for i,t in enumerate(times):
        ds = rows[t]['detections']
        lookup = {tuple(b):j for j,b in enumerate(boxes[t])}
        idx = [lookup[(*d['xyxy_px'],d['score'])] for d in ds]
        color,_,_,code = feats[t]
        b = np.array(boxes[t])[idx]
        p = center(b)
        fw = center(np.array(flows[i]['forward'][-1])[idx])-p
        bw = center(np.array(flows[i-1]['backward'][0])[idx])-p if i else -fw
        ids = np.array([d['track_id'] for d in ds])
        anchors.append((np.arange(n,n+len(ds)),p,b[:,3]-b[:,1],fw,bw,color[idx],code[idx],ids))
        n += len(ds)
    links = []
    for i,(a,x,h,v,_,c,e,t) in enumerate(anchors):
        for k,(b,y,r,_,w,d,g,u) in enumerate(anchors[i+1:i+8],1):
            gap = y[None,:]-x[:,None]
            scale = (h[:,None]+r[None,:])/2
            dist = norm(gap)/scale
            l,m = np.nonzero((dist<2.2*k+.3)&(np.abs(np.log(h[:,None]/r[None,:]))<.7))
            s = scale[l,m]
            dx = gap[l,m]
            span = min(k,3)
            err = (norm(dx-v[l]*span)+norm(dx+w[m]*span))/(2*s)
            smooth = norm(v[l]+w[m])/s
            motion = (err+.12*smooth+.09*dist[l,m])/(.30+.45*(k-1))
            ratio = np.abs(np.log(h[l]/r[m]))
            color = norm(c[l]-d[m])
            code = np.maximum(0,1-np.sum(e[l]*g[m],axis=1))
            links.append(np.column_stack([a[l],b[m],motion,ratio,color,code,t[l]==u[m],np.full(len(l),k-1)]))
    return times,n,np.vstack(links)


def solve(graph, price, color_weight, code_weight, loyalty, skip, quality=0):
    times,n,edges = graph
    a,b,motion,scale,color,code,same,gap = edges[:,:8].T
    cost = motion+scale*1.8+color_weight*color+code_weight*code-loyalty*same+skip*gap
    if quality:
        cost += quality*edges[:,8]
    ok = cost<price
    seq = np.arange(n)
    matrix = coo_matrix((np.r_[cost[ok]+1,np.full(n,price+1)],
                         (np.r_[a[ok].astype(int),seq],np.r_[b[ok].astype(int),seq+n])),shape=(n,2*n))
    left,right = min_weight_full_bipartite_matching(matrix.tocsr())
    parent = {j:i for i,j in zip(left,right) if j<n}
    ids = []
    for j in range(n):
        ids.append(ids[parent[j]] if j in parent else j+1)
    return ids


def expand(rows,times,ids):
    maps = {}
    it = iter(ids)
    for t in times:
        maps[t] = {d['track_id']:next(it) for d in rows[t]['detections']}
    if next(it,None) is not None:
        raise ValueError('Trailing IDs')
    result = []
    for lo,hi in zip(times, times[1:]+[len(rows)]):
        for f in range(lo,hi):
            before,after = maps[lo],maps.get(hi,{})
            if f-lo>hi-f:
                before,after = after,before
            tracks = [d['track_id'] for d in rows[f]['detections']]
            assigned = {t:before[t] for t in tracks if t in before}
            used = set(assigned.values())
            for t in tracks:
                if t not in assigned:
                    k = after.get(t)
                    assigned[t] = k if k and k not in used else len(ids)+t
                    used.add(assigned[t])
            result.append([assigned[t] for t in tracks])
    return result


GRAPH = {
    'flow':(2.2,0,0,0,.55),
    'light':(2.7,.35,1,.1,.55),
    'appearance':(3.4,.7,2,.15,.6),
    'persist':(4.5,.65,2,.2,.5),
    'memory':(4,.5,3,.7,.5),
}


def penalty(graph,rows):
    times,n,edges = graph
    low = np.array([max(0,.7-d['score']) for t in times for d in rows[t]['detections']])
    return times,n,np.column_stack([edges,low[edges[:,0].astype(int)]+low[edges[:,1].astype(int)]])


MORE={
'long':(7,.65,2,.2,.5,0),
'sticky':(8,.8,3,1.3,.7,0),
'strong':(8,.8,3,2.2,.55,0),
'quality':(7,.8,3,.5,.55,6),
'clean':(9,1,4,.5,.4,11),
'select':(8,.8,2,.7,.25,15),
'trust':(9,.7,3,2,.45,10),
'deep':(11,1,5,1,.6,12),
}

FINAL={
    'continuity':(10,1,4,3,.35),
    'visual':(12,1,10,2,.65),
    'consistent':(12,1,6,4,.65),
    'direct':(10,.4,2,2,.2),
    'short':(6,.65,2,2,.4),
    'path':(12,.5,4,1,.3),
    'color':(12,2,4,2,.3),
}


def project_pieces(rows, ids, limit):
    """Keep short-lived path changes inside one contiguous input piece together."""
    from collections import Counter, defaultdict
    from scripts.m25_plan import nodes, materialize
    parts = nodes(rows, .25)
    active = {(p['start'],p['t']):p['track'] for p in parts}
    now, counts = {}, defaultdict(Counter)
    for f,(row,labels) in enumerate(zip(rows,ids,strict=True)):
        for d,k in zip(row['detections'],labels,strict=True):
            t = d['track_id']
            now[t] = active.get((f,t),now.get(t))
            counts[now[t]][k] += 1
    result = [None]*len(parts)
    occupied = defaultdict(set)
    for p in sorted(parts,key=lambda p:-max(counts[p['track']].values())):
        i = p['track']
        frames = range(p['start'],p['end']+1)
        result[i] = 20000+i
        for k,n in counts[i].most_common():
            if n>=limit*len(frames) and occupied[k].isdisjoint(frames):
                result[i] = k
                occupied[k].update(frames)
                break
    return list(materialize(rows,parts,result))
