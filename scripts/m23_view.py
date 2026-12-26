"""Offline replay and manual rejection of proposed joins. No network."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

from scripts.m23_run import read,remap,digest,RATES
from scripts.m23_link import POLICIES


def override(meta,decision):
    if decision['base']!=meta['base'] or decision['rate']!=meta['plan']['rate']:
        raise ValueError('Wrong video/run')
    p = meta['policies'][decision['policy']]
    rejected = set(decision['rejected'])
    if not rejected<={e['right'] for e in p['links']}:
        raise ValueError('Unknown proposal')
    parent = {e['right']:e['left'] for e in p['links'] if e['right'] not in rejected}
    roots = {}
    for k in map(int,p['roots']):
        seen = set()
        q = k
        while q in parent:
            if q in seen:
                raise ValueError('Cycle')
            seen.add(q)
            q = parent[q]
        roots[k] = q
    return roots


def build(root,rate,policy,out,decision):
    folder = root/('m23-'+rate)
    meta,rows = read(folder)
    if out.exists():
        raise FileExistsError(out)
    if decision:
        roots = override(meta,json.loads(decision.read_text()))
        with out.open('x') as f:
            for row in remap(rows,roots):
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
        return
    scores = json.loads((folder/'score.json').read_text())
    if scores['manifest']!=digest(folder/'manifest.json'):
        raise ValueError('Scores out of date')
    proxy = root/'overview.mp4'
    stream = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams',
                '-of','json',str(proxy)]))['streams'][0]
    if (int(stream['nb_frames']),float(stream['duration']),stream['width'],stream['height'])!=(1200,240.,1536,492):
        raise ValueError('Expected proxy at 5 Hz')
    sample = [[[d['track_id'],*[round(x) for x in d['xyxy_px']]] for d in r['detections']]
              for r in rows[::5]]
    payload = dict(rate=rate,policy=policy,base=meta['base'],rows=sample,
                   anchors=meta['anchors'],policies=scores['policies'])
    html = Path('templates/m23.html').read_text().replace('__DATA__',json.dumps(
        payload,separators=(',',':'),allow_nan=False)).replace('__VIDEO__',base64.b64encode(proxy.read_bytes()).decode())
    out.write_text(html)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('rate',choices=RATES)
    p.add_argument('policy',choices=POLICIES)
    p.add_argument('out',type=Path)
    p.add_argument('--decision',type=Path)
    build(**vars(p.parse_args()))
