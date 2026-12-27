"""Search the upper panorama including the region above the calibrated pitch."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m35_extract import area, digest, profile

ROOT = Path("runs/m37")
K = 40


def extent(m):
    top, mask = area(m)
    height = 1040 if m == "117092" else 480
    old = np.zeros((height, mask.shape[1]), bool)
    old[top:] = mask[: height - top] > 0
    return old


def peaks(mid, left, right, old):
    # Bipolar motion. Require a change of the same sign against both neighbours.
    positive = cv2.subtract(mid, cv2.max(left, right))
    negative = cv2.subtract(cv2.min(left, right), mid)
    a = cv2.max(positive, negative)
    out = np.zeros((K, 5), np.float32)
    ok = (a == cv2.dilate(a, np.ones((7, 7), np.uint8))) & (a > 13)
    ok[:12] = ok[-12:] = False
    ok[:, :12] = ok[:, -12:] = False
    y, x = np.where(ok)
    if not len(y):
        return out
    strength = a[y, x].astype(float)
    if len(x) > 1500:
        j = np.argpartition(strength, -1500)[-1500:]
        x, y, strength = x[j], y[j], strength[j]
    theta = np.arange(12) * np.pi / 6
    scores = []
    for r in [5, 9]:
        iy = y[:, None] + np.rint(r * np.sin(theta)).astype(int)
        ix = x[:, None] + np.rint(r * np.cos(theta)).astype(int)
        ring = a[iy, ix].astype(float)
        scores.append(strength - 0.6 * ring.max(1) - 0.4 * ring.mean(1))
    q = 0.6 * np.maximum(*scores) + 0.4 * np.minimum(*scores)
    outside = ~old[y, x]
    # Reserve half the list for the sky and stands even when the pitch is busy.
    order = np.argsort(-q, kind="stable")
    high = order[outside[order]][: K // 2]
    j = np.r_[high, order[~np.isin(order, high)]][:K]
    out[: len(j)] = np.column_stack(
        [x, y, q, negative[y, x] > positive[y, x], outside]
    )[j]
    return out


def run(m):
    sha, n, first = profile(m)
    path = Path(f"data/{m}.mp4")
    if digest(path) != sha:
        raise ValueError("Video mismatch")
    old = extent(m)
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 3
        for start in range(0, n, 500):
            end = min(start + 500, n)
            dest = ROOT / f"{m}-{start:05}.npy"
            if dest.exists():
                cached = np.load(dest)
                if cached.shape != (end - start, K, 5) or not np.isfinite(cached).all():
                    raise ValueError(dest)
                continue
            i = max(0, start - 2)
            c.seek(first + 3600 * i, stream=st)
            store = {}
            rows = []
            for f in c.decode(st):
                if f.pts < first + 3600 * i:
                    continue
                if (f.pts, str(f.time_base), f.width, f.format.name) != (
                    first + 3600 * i,
                    "1/90000",
                    old.shape[1],
                    "yuv420p",
                ):
                    raise ValueError(i)
                p = f.planes[0]
                y = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[
                    : len(old), : f.width
                ]
                store[i] = cv2.blur(y, (3, 3))
                while (
                    start + len(rows) < end and min(n - 1, start + len(rows) + 2) <= i
                ):
                    t = start + len(rows)
                    rows.append(
                        peaks(
                            store[t],
                            store[max(t - 2, 0)],
                            store[min(n - 1, t + 2)],
                            old,
                        )
                    )
                store.pop(i - 4, None)
                i += 1
                if len(rows) == end - start:
                    break
            if len(rows) != end - start:
                raise ValueError("Incomplete")
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, np.stack(rows))
            tmp.replace(dest)
            print(m, end, flush=True)


def read(m):
    return np.concatenate(
        [np.load(ROOT / f"{m}-{i:05}.npy") for i in range(0, profile(m)[1], 500)]
    )


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
