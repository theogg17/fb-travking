"""Replay evaluation only, including a regression check for the reported crossing."""
import argparse
import json
from pathlib import Path
from scripts.m21_eval import check,reference,inputs
from scripts.m22_cross import digest,POLICY,iou


def report(root,out,labels):
    gt = reference(labels)
    base = json.loads(Path('docs/m21-dense.json').read_text())
    results = {}
    for name,w in base['windows'].items():
        folder = out/str(w['start'])
        meta = json.loads((folder/'manifest.json').read_text())
        path = folder/'tracks.jsonl'
        old = root/'selected'/str(w['start'])/'tracks.jsonl'
        if (meta['base']!=digest(old) or meta['predictions']!=digest(path)
                or meta['policy']!=POLICY or meta['m1']!=w['m1'] or meta['cache']!=w['cache']):
            raise ValueError('Wrong experiment')
        pred = list(map(json.loads,path.read_text().splitlines()))
        before = list(map(json.loads,old.read_text().splitlines()))
        score = check(inputs(root/('m2-'+name),root/name),pred,gt,POLICY)
        previous = w['results']['kalman_xy']
        changed = []
        for r,s in zip(before,pred,strict=True):
            if r!=s:
                changed.append(r['frame'])
            if sorted(d['track_id'] for d in r['detections'])!=sorted(d['track_id'] for d in s['detections']):
                raise ValueError('Unintended gap or birth')
        entry = dict(events=meta['events'],changed_frames=changed,base=meta['base'],
                     predictions=meta['predictions'],before=previous['trackeval'],after=score['trackeval'])
        if name=='r2220':
            # Player 18 is the blue shirt in MOT. The black shirt is not annotated.
            def audit(rows):
                result = []
                for r in rows:
                    ds = r['detections']
                    s = iou([gt[r['frame']][17]],[d['xyxy_px'] for d in ds])[0]
                    result.append(ds[s.argmax()]['track_id'] if s.max()>=.50 else None)
                return dict(blue_9=result.count(9),blue_15=result.count(15),
                            unmatched=result.count(None),post=result[50:])
            entry.update(blue_before=audit(before),blue_after=audit(pred))
        results[name] = entry
    return results


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('root','out','labels'):
        p.add_argument(key,type=Path)
    print(json.dumps(report(**vars(p.parse_args())),indent=2,allow_nan=False))
