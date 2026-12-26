"""Offline 117092 development evaluation. No reference labels enter prediction or ranking."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.m21_eval import reference, summary, assignments, iou
from scripts.m22_score import encounters, crossing_scores, BLUE
from scripts.m25_plan import read, digest, queue
from scripts.m25_prepare import apply, SELECTED

BUDGETS = (0,2,5,10,20,50,100,200)


class Scores:
    def __init__(self, rows, gt):
        self.gt = gt
        self.boxes = []
        self.matches = []
        self.potential = []
        self.offset = [0]
        self.roles = Counter()
        for f,(r,g) in enumerate(zip(rows,gt,strict=True)):
            ds = r['detections']
            boxes = [d['xyxy_px'] for d in ds]
            self.boxes.append(boxes)
            s = iou(g,boxes)
            valid = s>=.5
            self.potential.extend((a,j+self.offset[-1]) for a,j in zip(*np.nonzero(valid)))
            match = {j:a+1 for a,j in assignments(s,valid)}
            self.matches.append(match)
            self.offset.append(self.offset[-1]+len(ds))
            self.roles.update(d['role'] for j,d in enumerate(ds) if j not in match)
        self.tp = sum(map(len,self.matches))
        self.pred = self.offset[-1]
        self.ref = 22*len(gt)
        self.a,self.j = np.array(self.potential,dtype=int).T

    def fast(self, ids):
        flat = np.concatenate(ids)
        if len(flat)!=self.pred:
            raise ValueError('Missing observations')
        unique,cols = np.unique(flat,return_inverse=True)
        table = np.zeros((22,len(unique)),int)
        np.add.at(table,(self.a,cols[self.j]),1)
        correct = int(table[linear_sum_assignment(table,maximize=True)].sum())
        return dict(idtp=correct,idf1=2*correct/(self.pred+self.ref),tracks=len(unique))

    def full(self, ids):
        result = summary([(i,g,k,b) for i,(g,k,b) in enumerate(zip(self.gt,ids,self.boxes,strict=True))])
        if result['idtp']!=self.fast(ids)['idtp'] or result['tp']!=self.tp:
            raise ValueError('Scoring disagreement')
        return result

    def diagnose(self,ids):
        # Framewise maximum-cardinality assignment only. Not CLEAR IDSW.
        by_g = defaultdict(Counter)
        by_t = defaultdict(Counter)
        local = []
        old = {}
        transitions = Counter()
        for f,(frame,match) in enumerate(zip(ids,self.matches,strict=True)):
            pairs = {g:frame[j] for j,g in match.items()}
            local.append({g-1:t for g,t in pairs.items()})
            for g,t in pairs.items():
                by_g[g][t]+=1
                by_t[t][g]+=1
                if t in old and old[t][0]!=g:
                    prev,last = old[t]
                    group = ('keeper' if {g,prev}&{1,22} else
                             'same' if (g in BLUE)==(prev in BLUE) else 'different')
                    transitions[group]+=1
                old[t]=(g,f)
        dominant = sum(max(hist.values()) for hist in by_t.values())
        return dict(crossings=crossing_scores(list(encounters(self.gt)),local),
                    transitions=transitions,minority=self.tp-dominant,
                    matched_tracks=len(by_t),mixed=sum(len(h)>1 for h in by_t.values()),
                    players={g:dict(matched=sum(h.values()),tracks=len(h),longest_total=max(h.values()))
                             for g,h in sorted(by_g.items())})


class Operator:
    """Idealized point response. Only the requested box can reveal its local label."""
    def __init__(self,ids,matches):
        self.ids = ids
        self.matches = matches
        self.times = defaultdict(list)
        for f,frame in enumerate(ids):
            for t in frame:
                self.times[t].append(f)
        self.groups = {t:[[a[0],a[-1]+1,None]] for t,a in self.times.items()}
        self.used = defaultdict(dict)
        self.actions = Counter()

    def ask(self,q):
        t,f = q['t'],q['f']
        g = self.matches[f].get(self.ids[f].index(t))
        if g is None:
            self.actions['unresolved']+=1
            return
        groups = self.groups[t]
        index = next(i for i,(lo,hi,_) in enumerate(groups) if lo<=f<hi)
        lo,hi,prior = groups[index]
        if prior==g:
            self.actions['confirmed']+=1
            return
        frames = [i for i in self.times[t] if f<=i<hi]
        if any(i in self.used[g] for i in frames):
            self.actions['blocked']+=1
            return
        for i in frames:
            if prior is not None:
                del self.used[prior][i]
            self.used[g][i]=t
        groups[index:index+1]=([[lo,f,prior]] if lo<f else [])+[[f,hi,g]]
        self.actions['changed']+=1

    def snapshot(self):
        return [[next(g if g else 22+t for l,h,g in self.groups[t] if l<=f<h)
                 for t in frame] for f,frame in enumerate(self.ids)]


def simulate(scores,ids,initial,events,budgets):
    operator = Operator(ids,scores.matches)
    for q in initial:
        operator.ask(q)
    results = {}
    for i in range(max(budgets)+1):
        if i:
            operator.ask(events[i-1])
        if i in budgets:
            predicted = operator.snapshot()
            named = sum(k<=22 for frame in predicted for k in frame)
            correct = sum(frame[j]==g for frame,m in zip(predicted,scores.matches) for j,g in m.items())
            results[i] = dict(scores.fast(predicted),actions=dict(operator.actions),named=named,
                              correct=correct,nominal_recall=correct/scores.ref,
                              nominal_precision=correct/named if named else None)
    return results


def report(root,folder,labels):
    plan = json.loads((folder/'queue.json').read_text())
    source = root/'m23-double/automatico.jsonl'
    rows = read(source)
    plans = folder/'plans.json'
    selected = folder/'automatico25.jsonl'
    if (digest(plans)!=plan['plans'] or digest(selected)!=plan['base'] or
            digest(source)!=plan['previous'] or plan['selected']!=SELECTED):
        raise ValueError('Changed experiment')
    variants = json.loads(plans.read_text())
    ids = variants[SELECTED]
    chosen = apply(rows,ids)
    with selected.open() as f:
        if any(a!=json.loads(b) for a,b in zip(chosen,f,strict=True)):
            raise ValueError('Altered automatic output')
    if queue(chosen)!=(plan['initial'],plan['events']):
        raise ValueError('Altered queue')
    scores = Scores(rows,reference(labels))
    results = {k:scores.fast(v) for k,v in variants.items()}
    verified = {}
    for k in ['m23',SELECTED,'sticky40','strong']:
        verified[k] = scores.full(variants[k])
        print(k,verified[k]['trackeval'],flush=True)
    diag = {k:scores.diagnose(variants[k]) for k in ['m23',SELECTED]}
    initial,events = plan['initial'],plan['events']
    limits = (*BUDGETS,len(events))
    simulations = {}
    for name,seq in [('priority',events),('time',sorted(events,key=lambda q:(q['f'],q['t'])))]:
        simulations[name] = simulate(scores,ids,initial,seq,limits)
        print(name,[(i,round(v['idf1']*100,2)) for i,v in simulations[name].items()],flush=True)
    random_runs = []
    for seed in range(10):
        seq = events.copy()
        random.Random(seed).shuffle(seq)
        random_runs.append(simulate(scores,ids,initial,seq,BUDGETS))
    comparison = {i:dict(mean=float(np.mean(v)),low=min(v),high=max(v)) for i in BUDGETS
                  for v in [[run[i]['idf1'] for run in random_runs]]}
    return dict(base=plan['base'],labels=digest(labels),selected=SELECTED,variants=results,
                verified=verified,diagnostic=diag,unpaired_roles=scores.roles,
                initial=len(initial),queries=len(events),simulation=simulations,random=comparison)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','folder','labels','output'):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    result = report(a.root,a.folder,a.labels)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
