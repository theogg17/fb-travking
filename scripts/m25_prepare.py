"""Generate ID plans and review queue without loading MOT references."""
import argparse
import json
from pathlib import Path

from scripts.m25_graph import GRAPH,MORE,FINAL,edges,penalty,solve,expand,project_pieces
from scripts.m25_plan import BASE,read,digest,queue,generate,PROFILES

SELECTED = 'strong40'


def apply(rows, ids):
    result = []
    for row,frame in zip(rows,ids,strict=True):
        if len(set(frame))!=len(frame) or any(type(t)!=int or t<1 for t in frame):
            raise ValueError('Invalid identities')
        result.append(dict(row,detections=[dict(d,previous_id=d['track_id'],track_id=t)
                      for d,t in zip(row['detections'],frame,strict=True)]))
    return result


def run(root,folder):
    rows = read(root/'m23-double/automatico.jsonl')
    folder.mkdir(exist_ok=False)
    results = {'m23':[[d['track_id'] for d in r['detections']] for r in rows]}
    for profile in PROFILES:
        results[profile] = generate(rows,profile)
    graph = penalty(edges(root,rows),rows)
    for name,params in (GRAPH|MORE|FINAL).items():
        ids = expand(rows,graph[0],solve(graph,*params))
        results[name] = ids
        if name in ('strong','sticky','consistent'):
            for limit in (.4,.75):
                results[name+str(int(100*limit))] = project_pieces(rows,ids,limit)
    for values in results.values():
        apply(rows,values)
    with (folder/'plans.json').open('x') as f:
        json.dump(results,f,separators=(',',':'))
    selected = apply(rows,results[SELECTED])
    automatic = folder/'automatico25.jsonl'
    with automatic.open('x') as f:
        for row in selected:
            print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)
    initial,events = queue(selected)
    plan = dict(previous=BASE,base=digest(automatic),selected=SELECTED,plans=digest(folder/'plans.json'),
                initial=initial,events=events)
    (folder/'queue.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    print(len(results),len(initial),len(events),plan['base'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    run(**vars(p.parse_args()))
