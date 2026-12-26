"""Compare all rates without training. A development decision, not certification."""
import argparse
import csv
import json
from pathlib import Path

from scripts.m23_frequency import RATES,digest
from scripts.m23_link import POLICIES


def acceptable(base,v):
    a = v['context']
    n = a.get('same',0)+a.get('wrong',0)
    # The longer audit is a sensitivity check. Never treat missing data as a hit.
    return (n>=10 and a.get('same',0)>=.90*n and n>=.70*len(v['links'])
            and v['audit'].get('wrong',0)<=.10*len(v['links'])
            and v['idf1']>base['idf1'] and v['trackeval']['IDSW']<=base['trackeval']['IDSW'])


def choose(items):
    best = max(x['idf1'] for x in items)
    return min((x for x in items if x['idf1']>=best-.01),
               key=lambda x:(x['anchors'],-x['idf1'],x['switches']))


def collect(root,folder):
    entries = []
    report = {}
    labels = set()
    audit = []
    for rate in RATES:
        path = root/('m23-'+rate)
        meta = json.loads((path/'manifest.json').read_text())
        score = json.loads((path/'score.json').read_text())
        labels.add(score['labels'])
        if (score['manifest']!=digest(path/'manifest.json') or meta['plan']['rate']!=rate
                or score['base']!=digest(path/'base.jsonl')):
            raise ValueError('Invalid run')
        base = score['policies']['base']
        for policy,v in score['policies'].items():
            ok = policy=='base' or acceptable(base,v)
            entries.append(dict(rate=rate,policy=policy,anchors=score['anchors'],eligible=ok,
                                switches=v['trackeval']['IDSW'],idf1=v['idf1']))
            v['eligible'] = ok
            for event in v.pop('links'):
                audit.append(dict(rate=rate,policy=policy,**event))
        report[rate] = score
    if len(labels)!=1:
        raise ValueError('Different references')
    picked = choose([e for e in entries if e['eligible']])
    best = max(entries,key=lambda x:x['idf1'])
    (folder/'m23-results.json').write_text(json.dumps(dict(selected=picked,experimental=best,
        results=report),allow_nan=False,indent=2)+'\n')
    with (folder/'m23-audit.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(audit[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(audit)
    print(picked,best)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    collect(**vars(p.parse_args()))
