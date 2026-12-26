"""Replay the winning dense policy into local-only folders for M2.2 and the demo."""
import argparse
import json
from pathlib import Path

from scripts.m21_track import POLICIES,run
from scripts.m21_eval import inputs,reference,check


def winner(report):
    # Do not use the stress test to select. Ties prefer HOTA then original order.
    scores = report['random_macro']
    return max(POLICIES,key=lambda k:(scores[k]['IDF1'],scores[k]['HOTA']))


def replay(root,report,out,labels):
    results = json.loads(report.read_text())
    policy = winner(results)
    gt = reference(labels)
    if out.exists():
        raise FileExistsError(out)
    for name,window in results['windows'].items():
        if name not in ('r2220','r1920','r1440','hard'):
            raise ValueError('Unexpected run name')
        folder = root/('m2-'+name)
        cache = root/name
        target = out/str(window['start'])
        run(folder,cache,target,policy)
        meta = json.loads((target/'manifest.json').read_text())
        if meta['m1']!=window['m1'] or meta['cache']!=window['cache']:
            raise ValueError('Different inputs')
        with (target/'tracks.jsonl').open() as f:
            value = check(inputs(folder,cache),map(json.loads,f),gt,policy)
        if value!=window['results'][policy]:
            raise ValueError('Reproduction failed')
    print(policy)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('root','report','out','labels'):
        p.add_argument(arg,type=Path)
    replay(**vars(p.parse_args()))
