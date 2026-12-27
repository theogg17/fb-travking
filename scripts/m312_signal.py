"""Exploratory post-hoc signal diagnostic, never used by inference."""

import sys
from pathlib import Path

import av
import numpy as np

from scripts.m312_score import DATA, FILES, OUT, reference, write


def contrast(plane, x, y, d):
    radius = int(np.ceil(2 * d))
    r, c = round(y), round(x)
    a = plane[r - radius : r + radius + 1, c - radius : c + radius + 1]
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    dist = np.hypot(xx + c - x, yy + r - y) / d
    return float(a[dist <= 0.35].mean() - np.median(a[(dist >= 1) & (dist <= 1.8)]))


def signal(m, path, native):
    with av.open(str(path)) as video:
        s = video.streams.video[0]
        s.cctx.thread_count = 3
        for i, (frame, ((x, y), d)) in enumerate(
            zip(video.decode(s), reference(m), strict=True)
        ):
            if abs(frame.time - i / 25) > 0.001:
                raise ValueError("clock")
            p = frame.planes[0]
            a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[
                : p.height, : p.width
            ]
            if native:
                x = (x + 0.5) * 6500 / 4096 - 0.5
                y = (y + 0.5 - 224) * 1000 / 630 - 0.5
                d *= 6500 / 4096
            yield round(contrast(a, x, y, d), 3)


def run(work):
    records = []
    for m in FILES:
        original = signal(m, DATA / (m + ".mp4"), True)
        adapted = signal(m, work / m / "data" / (m + ".mp4"), False)
        for t, (a, b) in enumerate(zip(original, adapted, strict=True)):
            records.append({"clip": m, "frame": t, "native": a, "adapted": b})
        print(m, flush=True)
    write(OUT / "signal.csv", records)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
