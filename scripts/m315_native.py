"""Experimental native 4096x1080 panorama, 750 frames, offline. No labels."""

import sys
from pathlib import Path

import cv2
import numpy as np

from scripts.m313_native import extract
from scripts.m313_portable import Forest
from scripts.m313_track import people, prior
from scripts.m315_features import describe, motion
from scripts.m315_model import OUT, choose, write


def features(path, start):
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path))
    buf = {}
    frames = []
    small = []
    try:
        if (
            start < 0
            or (cap.get(3), cap.get(4)) != (4096, 1080)
            or abs(cap.get(5) - 25) > 0.001
        ):
            raise ValueError("expected fixed 4096x1080 25 Hz")
        if not cap.set(1, start):
            raise ValueError("seek")
        for i in range(750):
            ok, im = cap.read()
            if not ok:
                raise ValueError("need 750 frames")
            a = cv2.cvtColor(im, cv2.COLOR_BGR2YUV_I420)[:1080].copy()
            buf[i] = a
            if i % 4 == 0:
                small.append(cv2.resize(a, (1024, 270), interpolation=cv2.INTER_AREA))
            while len(frames) < 750 and min(len(frames) + 5, 749) <= i:
                t = len(frames)
                frames.append(
                    extract(*(buf[min(749, max(0, t + d))] for d in [0, -5, 5, -2, 2]))
                )
                buf.pop(t - 5, None)
    finally:
        cap.release()
    return np.stack(frames), np.stack(small)


def portable(f):
    xy = f[:, :, :2]
    z = np.concatenate([describe(f), motion(xy)], axis=2)
    scores = []
    for name, w in [("appearance", 159), ("velocity", 164)]:
        forest = Forest(OUT / (name + ".npz"), 48, w)
        p = forest.predict_proba(z[:, :, :w].reshape(-1, w))[:, 1].reshape(xy.shape[:2])
        scores.append(np.where(xy[:, :, 0] > 0, p.round(6), 0))
    return scores


def run(path, start, dest):
    if dest.exists():
        raise FileExistsError(dest)
    f, small = features(path, start)
    xy = f[:, :, :2]
    ctx = prior(xy, people(small, len(f)))
    ids = choose(xy, *portable(f), {"ctx": ctx, "final": np.full(len(f), -1)})["safe"]
    rows = []
    for i, j in enumerate(ids):
        x, y = xy[i, j] if j >= 0 else ("", "")
        rows.append(
            {
                "frame": i,
                "source_frame": i + start,
                "ms": i * 40,
                "state": "observed" if j >= 0 else "unresolved",
                "x_px": x,
                "y_px": y,
            }
        )
    write(dest, rows)
    print(dest, len(rows), sum(ids >= 0), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
