"""Recheck path evidence in the source image and at the same pixel before and after."""

import csv
import sys
from pathlib import Path

import av
import numpy as np

from scripts.m35_extract import digest
from scripts.m37_view import point
from scripts.m311_paths import ROOT, profile


def source(m):
    with open(f"runs/m39/M39_{m}.csv") as f:
        rows = list(csv.DictReader(f))
    _sha, n, first = profile(m)
    if len(rows) != n or any(
        int(r["frame"]) != i or int(r["pts"]) != first + 3600 * i
        for i, r in enumerate(rows)
    ):
        raise ValueError("M39 clock")
    base = np.array([point(r) for r in rows])
    paths = np.load(ROOT / f"paths-{m}.npy")
    marks = np.concatenate([paths[:, 1:4], np.c_[np.arange(n), np.nan_to_num(base)]])
    return rows, base, paths, marks.astype(int)


def run(m):
    _, _, _, marks = source(m)
    sha, n, first = profile(m)
    path = Path("data") / f"{m}.mp4"
    if digest(path) != sha:
        raise ValueError("Source hash")
    order = marks[:, 0].argsort()
    groups = np.split(order, np.searchsorted(marks[order, 0], np.arange(1, n)))
    yuv = np.zeros((len(marks), 33 * 33 + 2 * 17 * 17), np.uint8)
    context = np.zeros((len(marks), 2, 17, 17), np.uint8)
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 3
        for i, f in enumerate(c.decode(st)):
            if (
                f.pts != first + i * 3600
                or str(f.time_base) != "1/90000"
                or f.format.name != "yuv420p"
            ):
                raise ValueError(i)
            planes = [
                np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[
                    : p.height, : p.width
                ]
                for p in f.planes
            ]
            for dt in (-4, 0, 4):
                if not 0 <= i + dt < n:
                    continue
                j = groups[i + dt]
                x, y = marks[j, 1:].T
                for k, p in enumerate(planes[:1] if dt else planes):
                    a = 2 if k else 1
                    h = 8 if k or dt else 16
                    d = np.arange(-h, h + 1) * (2 if dt else 1)
                    pixels = p[
                        (y[:, None, None] // a + d[:, None]).clip(0, len(p) - 1),
                        (x[:, None, None] // a + d).clip(0, p.shape[1] - 1),
                    ]
                    if dt:
                        context[j, int(dt < 0)] = pixels
                    else:
                        start = [0, 1089, 1378][k]
                        yuv[j, start : start + (2 * h + 1) ** 2] = pixels.reshape(
                            len(j), -1
                        )
    if i + 1 != n:
        raise ValueError("Truncated")
    np.savez(ROOT / f"patches-{m}.npz", marks=marks, yuv=yuv, context=context)
    print(m, flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
