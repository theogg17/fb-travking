"""Audit the paired Metrica Game 1 feeds without redistributing tracking rows."""
import csv
import hashlib
import json
from itertools import zip_longest
from math import isfinite
from pathlib import Path
from urllib.request import urlretrieve

ROOT = 'https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/'


def metric(x, y):
    return (x - .5) * 105, (y - .5) * 68


def feed(side):
    path = Path('data') / (side.lower() + '.csv')
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(ROOT + f'Sample_Game_1_RawTrackingData_{side}_Team.csv', path)
    return path


def frames(path):
    with path.open(newline='') as file:
        rows = csv.reader(file)
        next(rows)
        next(rows)
        header = next(rows)
        if header[:3] != ['Period', 'Frame', 'Time [s]'] or header[-2] != 'Ball':
            raise ValueError('Unexpected columns')
        for row in rows:
            if len(row) != len(header):
                raise ValueError('Truncated row')
            yield (int(row[0]), int(row[1]), float(row[2])), list(map(float, row[3:]))


def audit(home, away):
    previous = None
    result = dict(frames=0, missing_ball=0, ball_disagreement=0,
                  valid_player_pairs=0, outside_pitch=0, frame_gaps=0)
    for a, b in zip_longest(home, away):
        if not a or not b or a[0] != b[0]:
            raise ValueError('Feeds out of sync')
        _, frame, _ = a[0]
        if previous is not None:
            if frame <= previous:
                raise ValueError('Frame order')
            result['frame_gaps'] += int(frame != previous + 1)
        previous = frame
        result['frames'] += 1
        balls = []
        for _, values in (a, b):
            ball = values[-2:]
            balls.append(ball if all(map(isfinite, ball)) else None)
            for x, y in zip(values[:-2:2], values[1:-2:2]):
                if isfinite(x) and isfinite(y):
                    result['valid_player_pairs'] += 1
                    u, v = metric(x, y)
                    result['outside_pitch'] += int(abs(u) > 52.5 or abs(v) > 34)
        result['missing_ball'] += int(balls == [None, None])
        result['ball_disagreement'] += int(balls[0] != balls[1])
    if previous is None:
        raise ValueError('Empty feeds')
    return result


if __name__ == '__main__':
    paths = [feed(side) for side in ('Home', 'Away')]
    report = audit(*(frames(p) for p in paths))
    report['sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    print(json.dumps(report, indent=2))
