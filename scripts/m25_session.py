"""Score a supplied review locally. No roster names, hashes of names or raw edits in output."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from scripts.m25_eval import Scores, reference
from scripts.m25_plan import BASE, read, digest


def evaluate(source, labels, session, kind, mapping=None):
    rows = read(source)
    raw = json.loads(session.read_text())
    if raw.get('base')!=BASE:
        raise ValueError('Session not created on the M2.3 base')
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/'reviewed.jsonl'
        proc = subprocess.run(['node','scripts/m24_export.js',source,session,target],
                              capture_output=True,text=True,check=True)
        roster = json.loads(proc.stdout)['people']
        with target.open() as f:
            reviewed = list(map(json.loads,f))
    if mapping is not None:
        if (not isinstance(mapping,dict) or not set(mapping)<=set(roster)
                or any(type(g)!=int or not 1<=g<=22 for g in mapping.values())
                or len(set(mapping.values()))!=len(mapping)):
            raise ValueError('Expected a verified, one-to-one roster lookup')
    ids,assigned = [],0
    scores = Scores(rows,reference(labels))
    mapped = correct = 0
    for i,(old,new) in enumerate(zip(rows,reviewed,strict=True)):
        frame = []
        for j,(a,b) in enumerate(zip(old['detections'],new['detections'],strict=True)):
            entity = b['entity_id']
            if entity is None:
                frame.append(a['track_id']+100)
            else:
                if str(entity) not in roster:
                    raise ValueError('Invalid person')
                frame.append(entity)
                assigned += 1
                if mapping and str(entity) in mapping:
                    mapped += 1
                    correct += int(scores.matches[i].get(j)==mapping[str(entity)])
            del b['review_part']
            b['entity_id']=None
        if old!=new or len(set(frame))!=len(frame):
            raise ValueError('Changed geometry or simultaneous duplicate')
        ids.append(frame)
    return dict(kind=kind,base=BASE,session=digest(session),frames=len(ids),
                actions=Counter(c['op'] for c in raw['events']),
                active_ms=raw['stats']['ms'],clicks=raw['stats']['clicks'],
                assigned=assigned,assigned_fraction=assigned/scores.pred,
                nominal=None if mapping is None else dict(mapped=mapped,correct=correct,
                    precision=correct/mapped if mapped else None,recall=correct/scores.ref),
                result=scores.full(ids))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','labels','session','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--kind',choices=['simulation','initial','guided','free'],required=True)
    p.add_argument('--mapping',type=Path)
    a=p.parse_args()
    result=evaluate(a.source,a.labels,a.session,a.kind,
                    json.loads(a.mapping.read_text()) if a.mapping else None)
    with a.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
