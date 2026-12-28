"""Apply local refinement with an optional historical M3.11 track."""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.m310_report import write
from scripts.m313_native import extract_video
from scripts.m313_portable import Forest
from scripts.m313_predict import predict
from scripts.m3138_merge import combine
from scripts.m3138_regions import extract, oldpoint, point, rows
from scripts.m3138_slow import search


def prepare(video, base, legacy=None):
    history = np.full((750, 2, 2), np.nan)
    for col, data, fn in ((0, base, point), (1, legacy, oldpoint)):
        if data is None:
            continue
        if len(data) != 750:
            raise ValueError("length")
        for i, row in enumerate(data):
            if int(row["frame"]) != i or int(row["ms"]) != i * 40:
                raise ValueError("clock")
            xy = fn(row)
            if np.isnan(xy).all():
                continue
            if (
                not np.isfinite(xy).all()
                or min(xy) < 0
                or xy[0] >= 6500
                or xy[1] >= 1000
            ):
                raise ValueError("bounds")
            history[i, col] = xy
    return np.concatenate([extract(video, history), search(video, history)], axis=1)


def score(f, weights):
    clf = Forest(weights, count=80, width=197)
    p = clf.predict_proba(f[:, :, 2:].reshape(-1, 197))[:, 1].reshape(f.shape[:2])
    return np.nan_to_num(f[:, :, :2]), np.where(f[:, :, 0] > 0, p.round(6), 0)


def export(x, p, idx):
    out = []
    for i, k in enumerate(idx):
        source = (
            "unresolved"
            if k < 0
            else "verified"
            if k == 0
            else "legacy"
            if k == 1
            else "local"
            if k < 66
            else "background"
        )
        out.append(
            {
                "frame": i,
                "ms": i * 40,
                "x_px": x[i, k, 0] if k >= 0 else "",
                "y_px": x[i, k, 1] if k >= 0 else "",
                "score": p[i, k] if k >= 0 else "",
                "source": source,
                "state": "visual" if k >= 0 else "unresolved",
                "projection": "blocked",
            }
        )
    return out


def run(video, out, legacy=None, weights=Path("runs/m3138/local.npz")):
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as d:
        extract_video(video, Path(d), "input", False, time.perf_counter())
        with np.load(Path(d) / "input.npz") as z:
            base = predict(Forest("runs/m313/forest.npz"), z["features"], z["people"])
        f = prepare(video, base, rows(legacy) if legacy else None)
        x, p = score(f, weights)
        write(out, export(x, p, combine(x, p)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy", type=Path)
    args = parser.parse_args()
    run(args.video, args.output, args.legacy)
