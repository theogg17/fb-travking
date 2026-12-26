"""Acceptance for complete matches only. No training clips, no simulated times."""
import argparse
import json
import math
from pathlib import Path

SETS = {'validation':{'117093','132877'}, 'blind':{'128057','132831'}}
LIMITS = dict(precision=.95,recall=.95,idf1=.90,valid_xy=.95)
MAXIMA = dict(median_m=1.,p95_m=2.5,total_seconds=1200.)


def assess(entries,stage):
    expected = SETS[stage]
    if len(entries)!=len(expected) or {r['id'] for r in entries}!=expected:
        raise ValueError('Incomplete or unexpected split')
    if len({r['match'] for r in entries})!=len(entries) or len({r['version'] for r in entries})!=1:
        raise ValueError('Duplicate match or inconsistent version')
    report = {}
    for row in entries:
        if (not row['match'] or not row['version'] or row['full_match'] is not True or
                row['independent'] is not True or row['human'] is not True):
            raise ValueError('Need independent complete matches with human review')
        for k in [*LIMITS,*MAXIMA]:
            v = row[k]
            if (type(v) not in (float,int) or not math.isfinite(v) or v<0 or
                    (k in LIMITS and v>1)):
                raise ValueError(k)
        if row['median_m']>row['p95_m'] or not row['total_seconds']:
            raise ValueError('Invalid measurements')
        failures = [k for k,target in LIMITS.items() if row[k]<target]
        failures += [k for k,target in MAXIMA.items() if row[k]>target]
        report[row['id']] = failures
    return dict(stage=stage,version=entries[0]['version'],failures=report,
                passed=not any(report.values()),
                metrics={k:dict(mean=sum(r[k] for r in entries)/len(entries),
                              worst=(min if k in LIMITS else max)(r[k] for r in entries))
                         for k in [*LIMITS,*MAXIMA]})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=list(SETS))
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    print(json.dumps(assess(json.loads(args.report.read_text()),args.stage),indent=2))
