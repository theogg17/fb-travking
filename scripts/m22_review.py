"""Experimental local post-pass. Never uses evaluation boxes or labels."""
from itertools import combinations
import numpy as np


def review(times,anchors,boxes,features):
    lookup = {t:{k:j for j,k in anchors[t].items()} for t in times}
    last = {}
    decisions = []
    for i in range(2,len(times)-2):
        t,u = times[i:i+2]
        keys = set(lookup[t]) & set(lookup[u])
        def pair(s):
            return [lookup[s][k] for k in (a,b)]
        def delta(s):
            w = np.array([boxes[s][j] for j in pair(s)])
            return np.diff((w[:,:2]+w[:,2:4])/2,axis=0)[0]/np.mean(w[:,3]-w[:,1])
        for a,b in combinations(sorted(keys),2):
            if max(last.get(a,-10),last.get(b,-10))>=i-2:
                continue
            if min(np.linalg.norm(delta(t)),np.linalg.norm(delta(u)))>1.25:
                continue
            before = [s for s in times[max(0,i-4):i+1] if a in lookup[s] and b in lookup[s]
                      and all(features[s][2][pair(s)])]
            after = [s for s in times[i+1:i+6] if a in lookup[s] and b in lookup[s]
                     and all(features[s][2][pair(s)])]
            if min(len(before),len(after))<2:
                continue
            def side(samples):
                kits = [str(x) for s in samples for x in features[s][1][pair(s)] if x!='?']
                codes = np.mean([features[s][3][pair(s)] for s in samples],axis=0)
                return set(kits),codes[1]-codes[0]
            ka,x = side(before)
            kb,y = side(after)
            if ka!=kb or ka not in ({'W'},{'B'}):
                continue
            cos = float(x@y/max(1e-6,np.linalg.norm(x)*np.linalg.norm(y)))
            left = [s for s in times[i-2:i] if a in lookup[s] and b in lookup[s]]
            right = [s for s in times[i+2:i+4] if a in lookup[s] and b in lookup[s]]
            if not left or not right:
                continue
            p,q = delta(t),delta(u)
            fwd = p+(p-delta(left[0]))*(u-t)/(t-left[0])
            rev = q+(q-delta(right[-1]))*(u-t)/(right[-1]-u)
            def error(sign):
                return (np.linalg.norm(fwd-sign*q)+np.linalg.norm(rev-sign*p))/2
            gain = float(error(1)-error(-1))
            if gain<.30 or cos>-.10 or error(-1)>1.7:
                continue
            decisions.append(dict(frame=u,ids=[a,b],contrast=cos,gain=gain))
            for s in times[i+1:]:
                aa = anchors[s]
                for j,k in list(aa.items()):
                    if k==a or k==b:
                        aa[j] = b if k==a else a
                lookup[s] = {k:j for j,k in aa.items()}
            last[a] = last[b] = i
    return decisions
