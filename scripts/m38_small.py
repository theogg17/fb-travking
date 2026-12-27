"""Small moving ball proposals at two scales in luminance, fixed cameras at 25 Hz."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m35_extract import area, digest, profile

ROOT = Path("runs/m38")
K = 48


def detect(a, b, c, zone, top):
    # 2x decimation. Compare a bright core with its local ring and both temporal neighbours.
    out = np.zeros((K, 3), np.float32)
    diff = cv2.subtract(b, cv2.max(a, c))
    contrast = cv2.subtract(b, cv2.blur(b, (9, 9)))
    q = cv2.addWeighted(diff, 0.55, contrast, 0.45, 0)
    ok = (
        (q >= 13)
        & (q == cv2.dilate(q, np.ones((5, 5), np.uint8)))
        & (zone > 0)
        & (diff >= 6)
    )
    ok[:9] = ok[-9:] = False
    ok[:, :9] = ok[:, -9:] = False
    y, x = np.where(ok)
    if not len(x):
        return out
    s = q[y, x].astype(float)
    if len(x) > 900:
        j = np.argpartition(s, -900)[-900:]
        x, y, s = x[j], y[j], s[j]
    angles = np.arange(16) * np.pi / 8
    scores = []
    for r in (3, 5, 8):
        ring = b[
            y[:, None] + np.rint(r * np.sin(angles)).astype(int),
            x[:, None] + np.rint(r * np.cos(angles)).astype(int),
        ]
        scores.append(
            b[y, x].astype(float)
            - 0.55 * ring.max(1)
            - 0.45 * ring.mean(1)
            - 0.45 * ring.std(1)
        )
    value = 0.45 * s + 0.55 * np.max(scores, 0)
    j = np.argsort(-value, kind="stable")[:K]
    out[: len(j)] = np.c_[2 * x, top + 2 * y, value][j]
    return out


def run(m):
    sha, n, first = profile(m)
    path = Path(f"data/{m}.mp4")
    if digest(path) != sha:
        raise ValueError(m)
    top, mask = area(m)
    h, w = np.array(mask.shape) // 2
    zone = mask[: 2 * h : 2, : 2 * w : 2]
    buf = {}
    rows = []
    with av.open(str(path)) as file:
        st = file.streams.video[0]
        st.codec_context.thread_count = 3
        for i, f in enumerate(file.decode(st)):
            if (
                f.pts != first + i * 3600
                or str(f.time_base) != "1/90000"
                or f.width != 2 * w
                or f.format.name != "yuv420p"
            ):
                raise ValueError(i)
            p = f.planes[0]
            y = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[
                top : top + 2 * h, : 2 * w
            ]
            buf[i] = cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA)
            while len(rows) < n and min(n - 1, len(rows) + 3) <= i:
                t = len(rows)
                rows.append(
                    detect(
                        buf[max(0, t - 3)], buf[t], buf[min(n - 1, t + 3)], zone, top
                    )
                )
            buf.pop(i - 6, None)
    if len(rows) != n or i + 1 != n:
        raise ValueError("Truncated")
    ROOT.mkdir(exist_ok=True, parents=True)
    np.save(ROOT / f"small-{m}.npy", np.array(rows))
    print(m, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for m in sys.argv[1:]:
        run(m)
