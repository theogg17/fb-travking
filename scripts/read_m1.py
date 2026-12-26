"""Validated, label-free stream for tracking. Refuse sparse QA runs by default."""
import argparse
import json
from pathlib import Path

from scripts.detect import digest
from scripts.handoff import CONFIG, PROFILE, VIDEO_HASH


def stream(folder, sparse=False):
    manifest = json.loads((folder/'manifest.json').read_text())
    path = folder/'frames.jsonl'
    if (manifest['schema'] != 'm1.1' or manifest['video'] != VIDEO_HASH
            or digest(path) != manifest['output_hash'] or manifest['profile'] != digest(CONFIG)
            or manifest['calibration'] != digest(PROFILE)):
        raise ValueError('Mismatched or modified M1 artifacts')
    if manifest['step'] != 1 and not sparse:
        raise ValueError('Sparse samples are for diagnostics only')
    n = 0
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r['frame'] != manifest['start']+n*manifest['step'] or r['ms'] != 40*r['frame']:
                raise ValueError('Broken clock')
            if [d['detection_id'] for d in r['detections']] != list(range(len(r['detections']))):
                raise ValueError('Broken detection keys')
            n += 1
            yield r
    if not n or n != manifest['totals']['frames']:
        raise ValueError('Incomplete sequence')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--sparse',action='store_true')
    args = p.parse_args()
    print(sum(1 for _ in stream(args.folder,args.sparse)), 'validated frames')
