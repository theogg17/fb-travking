"""Predict one 30-second fixed panorama with optional aligned M2 observations."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from scripts.m314_score import rows, write
from scripts.m315_predict import run as baseline
from scripts.m316_extract import N, extract
from scripts.m316_track import assemble


def m2(path, start, n=N):
    """Consume absolute source frames with pixel boxes and persistent IDs."""
    a = np.full((n, 32, 5), np.nan)
    prev = {}
    origin = None
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            i = row["frame"] - start
            if not 0 <= i < n:
                continue
            if origin is None:
                origin = row["pts"] - row["frame"] * 3600
            if (
                i != len(prev)
                or row["time_base"] != "1/90000"
                or row["pts"] != origin + row["frame"] * 3600
            ):
                raise ValueError("M2 clock")
            now = {}
            for d in row["detections"]:
                if d["role"] not in ("goalkeeper", "player"):
                    continue
                key = d["track_id"]
                l, t, r, b = d["xyxy_px"]
                if (
                    key is None
                    or key in now
                    or not (0 <= l < r <= 4096 and 0 <= t < b <= 1080)
                ):
                    raise ValueError("M2 box or ID")
                now[key] = np.array([(l + r) / 2, b, b - t])
            if len(now) > 32:
                raise ValueError("player count")
            for j, (key, p) in enumerate(now.items()):
                old = prev.get(i - 12, {}).get(key, p)
                v = (p[:2] - old[:2]) / 12
                a[i, j] = np.r_[p, v if np.linalg.norm(v) < 16 else np.zeros(2)]
            prev[i] = now
    if len(prev) != n:
        raise ValueError("incomplete M2")
    return a


def run(video, start, dest, tracks=None):
    if dest.exists():
        raise FileExistsError(dest)
    actors = m2(tracks, start) if tracks else None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "baseline.csv"
        baseline(video, start, path)
        f, auto, sky = extract(video, start)
        result = assemble(f, auto if actors is None else actors, rows(path), sky)[
            "track"
        ]
        write(dest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--tracks", type=Path)
    args = parser.parse_args()
    run(args.video, args.start, args.output, args.tracks)
