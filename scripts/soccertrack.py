"""Build a pinned inventory and download one training clip on explicit request."""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlopen

REPO = 'atomscott/soccertrack-v2'
REV = '325bd4c57ee8e135ab652f3921d274526ada496b'  # v1.2
MATCHES = '117092 117093 118575 118576 118577 118578 128057 128058 132831 132877'.split()
SPLITS = dict(zip(MATCHES, 'train validation train train train train test train test validation'.split()))
SAMPLE = ['mot/117092.txt', 'mot/clips/117092.mp4']


def inventory(tree):
    files = {x['path']: x['size'] for x in tree if x['type'] == 'file'}
    for match, split in SPLITS.items():
        paths = [f'mot/{match}.txt', f'mot/clips/{match}.mp4',
                 f'bas/{match}/{match}_12_class_events.json',
                 f'raw/{match}/{match}_keypoints.json']
        for half in ('1st', '2nd'):
            paths.extend([f'videos/{match}/{match}_panorama_{half}_half.mp4',
                          f'gsr/{match}/{match}_{half}.json',
                          f'ball/{match}_{half}_ball.npz'])
        for path in paths:
            if files.get(path, 0) <= 0:
                raise ValueError(f'Missing/empty asset: {path}')
            yield match, split, path, files[path]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tree', type=Path, help='Offline HF recursive tree JSON')
    parser.add_argument('--sample', action='store_true', help='Fetch training MOT pair only')
    args = parser.parse_args()
    if args.tree:
        tree = json.loads(args.tree.read_text())
    else:
        url = f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}?recursive=true'
        with urlopen(url, timeout=45) as response:
            tree = json.load(response)
    rows = list(inventory(tree))
    dest = Path('data/soccertrack-v1.2')
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'assets.csv').open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['match_id', 'split', 'path', 'bytes'])
        writer.writerows(rows)
    print(len(rows), 'selected files;', sum(x['size'] for x in tree if x['type']=='file'), 'bytes in full tree')
    if args.sample:
        from huggingface_hub import hf_hub_download
        sizes = {r[2]: r[3] for r in rows}
        for name in SAMPLE:
            path = hf_hub_download(REPO, name, repo_type='dataset', revision=REV,
                                   local_dir=dest, token=True)
            if Path(path).stat().st_size != sizes[name]:
                raise ValueError(f'Size mismatch: {name}')
            print(path)


if __name__ == '__main__':
    main()
