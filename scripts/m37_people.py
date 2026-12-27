"""Local player motion for fixed panoramas. Foreground proxies have no persistent ID."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from scripts.m3_track import load_inputs
from scripts.m37_sky import ROOT, digest, profile


def blobs(im, bg):
    change = cv2.threshold(cv2.absdiff(im, bg), 24, 255, cv2.THRESH_BINARY)[1]
    change = cv2.morphologyEx(change, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(change)
    l, t, w, h, area = stats[1:].T
    x, y = 2 * l + w, 2 * (t + h) + 90
    d = ((x - 2048) / 2048) ** 2
    ok = (
        (y > 147 + 210 * d)
        & (y < 756 - 80 * d)
        & (h >= 9)
        & (h < 100)
        & (w >= 3)
        & (w < 1.25 * h)
        & (area > 30)
    )
    return np.column_stack([x, y, h * 2])[ok][np.argsort(-area[ok])[:32]]


def associate(frames):
    out = np.full((len(frames), 32, 5), np.nan)
    for i, a in enumerate(frames):
        if i < 3 or not len(a):
            continue
        b = frames[i - 3]
        if not len(b):
            continue
        cost = cdist(a[:, :2], b[:, :2]) + 0.5 * abs(a[:, None, 2] - b[None, :, 2])
        ii, jj = linear_sum_assignment(np.minimum(cost, 100))
        good = cost[ii, jj] < np.clip(a[ii, 2] * 1.35, 30, 100)
        u, v = a[ii[good]], b[jj[good]]
        out[i, : len(u)] = np.c_[u, (u[:, :2] - v[:, :2]) / 12]
    return out


def run(m):
    sha, n, first = profile(m)
    if m == "117092":
        _, _, rows = load_inputs(
            Path("runs/m3"), Path("runs/m22-one-review/tracks.jsonl")
        )
        a = np.full((n, 32, 5), np.nan)
        prior = []
        for i, row in enumerate(rows):
            now = {}
            for d in row["detections"]:
                if d["role"] not in ("player", "goalkeeper"):
                    continue
                l, t, r, b = d["xyxy_px"]
                now[d["track_id"]] = np.array([(l + r) / 2, b, b - t])
            prior.append(now)
            if i >= 12:
                for j, (key, pt) in enumerate(now.items()):
                    if key in prior[i - 12]:
                        vel = (pt[:2] - prior[i - 12][key][:2]) / 12
                        if np.linalg.norm(vel) < 16:
                            a[i, j] = np.r_[pt, vel]
    else:
        path = Path(f"data/{m}.mp4")
        if digest(path) != sha:
            raise ValueError("Video mismatch")
        frames = []
        with av.open(str(path)) as c:
            st = c.streams.video[0]
            st.codec_context.thread_count = 3
            for i, f in enumerate(c.decode(st)):
                if f.pts != first + 3600 * i or str(f.time_base) != "1/90000":
                    raise ValueError(i)
                if i % 4:
                    continue
                p = f.planes[0]
                im = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[90:800, :4096]
                frames.append(cv2.resize(im, (2048, 355), interpolation=cv2.INTER_AREA))
        if i + 1 != n:
            raise ValueError("Truncated")
        bg = np.median(np.array(frames[::40]), axis=0).astype("uint8")
        a = associate([blobs(f, bg) for f in frames]).repeat(4, axis=0)[:n]
        a[:, :, :2] += (np.arange(n) % 4)[:, None, None] * a[:, :, 3:]
    print(m, np.median(np.isfinite(a[:, :, 0]).sum(1)), flush=True)
    np.save(ROOT / f"people-{m}.npy", a)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for m in sys.argv[1:]:
        run(m)
