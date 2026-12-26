"""Generate and freeze label-free predictions and candidate links by rate."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.m23_frequency import produce,RATES,digest
from scripts.m23_link import endpoints,link,remap,POLICIES


def run(root,rate):
    out = root/('m23-'+rate)
    if out.exists():
        raise FileExistsError(out)
    meta,times,boxes,features,generated = produce(root,rate)
    rows = list(generated)
    ends = endpoints(rows,times,boxes,features)
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)
        base = path/'base.jsonl'
        with base.open('w') as f:
            for row in rows:
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
        meta['base'] = digest(base)
        if rate=='one':
            reference = json.loads(Path('docs/m22-results.json').read_text())
            if meta['base']!=reference['results']['m22-one-review']['predictions']:
                raise ValueError('M2.2 baseline not reproduced')
        meta['policies'] = {}
        for policy in POLICIES:
            roots,links = link(ends,policy)
            # Check simultaneous IDs even when only storing the sparse mapping.
            for _ in remap(rows,roots):
                pass
            meta['policies'][policy] = dict(roots=roots,links=links)
        (path/'manifest.json').write_text(json.dumps(meta,allow_nan=False,indent=2))
        path.rename(out)
    print(rate,{k:len(v['links']) for k,v in meta['policies'].items()},flush=True)


def read(folder):
    meta = json.loads((folder/'manifest.json').read_text())
    file = folder/'base.jsonl'
    if digest(file)!=meta['base']:
        raise ValueError('Changed predictions')
    with file.open() as f:
        rows = list(map(json.loads,f))
    return meta,rows


def export(folder,policy,out):
    meta,rows = read(folder)
    roots = {int(k):v for k,v in meta['policies'][policy]['roots'].items()}
    with out.open('x') as f:
        for row in remap(rows,roots):
            print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('rate',choices=RATES)
    p.add_argument('--export',type=Path)
    p.add_argument('--policy',choices=POLICIES,default='strict')
    a = p.parse_args()
    if a.export:
        export(a.root/('m23-'+a.rate),a.policy,a.export)
    else:
        run(a.root,a.rate)
