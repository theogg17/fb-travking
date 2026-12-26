"""Controlled simulation of independent ranges. Fixed ranking without annotations."""
import argparse
import json
import random
from pathlib import Path
from scripts.m25_plan import blocks, read, digest
from scripts.m25_eval import Scores, reference

LIMITS = (2,5,10,20,50,100,200)


def run(scores,rows,queries,budgets):
    track = {}
    ids = []
    for f,r in enumerate(rows):
        ids.append([])
        for j,d in enumerate(r['detections']):
            t = d['track_id']
            track.setdefault(t,[]).append((f,j))
            ids[-1].append(t+22)
    blocked = unresolved = named = correct = 0
    used = set()
    results = {}
    for n,q in enumerate(queries,1):
        segment = [(f,j) for f,j in track[q['t']] if q['lo']<=f<q['hi']]
        target = dict(segment)[q['f']]
        g = scores.matches[q['f']].get(target)
        if not g:
            unresolved += 1
        elif any((f,g) in used for f,j in segment):
            blocked += 1
        else:
            for f,j in segment:
                if ids[f][j]<=22:
                    raise ValueError('Overlapping tasks')
                ids[f][j] = g
                used.add((f,g))
                named += 1
                correct += int(scores.matches[f].get(j)==g)
        if n in budgets:
            results[n] = dict(scores.fast(ids),blocked=blocked,unresolved=unresolved,
                              named=named,correct=correct,nominal_recall=correct/scores.ref,
                              nominal_precision=correct/named if named else None)
    return results,ids


def report(root,folder,labels):
    old = read(root/'m23-double/automatico.jsonl')
    candidate = folder/'automatico25.jsonl'
    if digest(candidate)!=json.loads((folder/'queue.json').read_text())['base']:
        raise ValueError('Changed candidate')
    with candidate.open() as f:
        new = list(map(json.loads,f))
    scores = Scores(old,reference(labels))
    result = {}
    for name,rows in [('m23',old),('strong40',new)]:
        for mode in ('whole','segment','gap','short'):
            prompts = blocks(rows,mode)
            limits = [22]+[22+i for i in LIMITS]+[len(prompts)]
            runs,ids = run(scores,rows,prompts,limits)
            result[name+'_'+mode] = dict(n=len(prompts),priority=runs)
            print(name,mode,len(prompts),[(i,round(v['idf1']*100,2),round(v['nominal_precision']*100,1)) for i,v in runs.items()],flush=True)
    # The assisted editor keeps the M2.3 IDs. Shorter segments protect local purity.
    prompts = blocks(old,'gap')
    detail = result['m23_gap']
    limits = [22]+[22+i for i in LIMITS]+[len(prompts)]
    chrono = sorted(prompts,key=lambda q:(q['f'],q['t']))
    detail['chronological'] = run(scores,old,chrono,limits)[0]
    trials = []
    for seed in range(10):
        shuffled = prompts.copy()
        random.Random(seed).shuffle(shuffled)
        trials.append(run(scores,old,shuffled,limits)[0])
    detail['random'] = {n:dict(mean=float(np.mean(v)),low=min(v),high=max(v))
                        for n in limits for v in [[s[n]['idf1'] for s in trials]]}
    detail['verified'] = {}
    for n in [22,72,122,222,len(prompts)]:
        _,ids = run(scores,old,prompts[:n],[n])
        full = scores.full(ids)
        if full['idtp']!=detail['priority'][n]['idtp']:
            raise ValueError('Unexpected replay')
        detail['verified'][n] = full['trackeval']
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','folder','labels','output'):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(report(a.root,a.folder,a.labels),indent=2,allow_nan=False))
