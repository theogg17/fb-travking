"""Full-resolution proposals and local motion descriptors, independent of labels."""

import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m312_run import DATA, FILES, digest
from scripts.m312_run import ROOT as PROJECT

EXTRA = {
    Path(p).stem: sha
    for sha, p in (
        line.split() for line in (PROJECT / "docs/m313.sha256").read_text().splitlines()
    )
    if p.endswith(".mp4")
}
if EXTRA.keys() & FILES.keys():
    raise ValueError("Overlapping split")

K = 128
ROOT = Path("runs/m313")
RADII = [2, 3, 4, 5, 7, 9, 13, 18, 26, 38]
ANGLE = np.arange(16) * np.pi / 8
DY = np.rint(np.outer(RADII, np.sin(ANGLE))).astype(int)
DX = np.rint(np.outer(RADII, np.cos(ANGLE))).astype(int)


def maxima(q, k):
    ok = (q >= 5) & (q == cv2.dilate(q, np.ones((7, 7), np.uint8)))
    ok[:40] = ok[-40:] = False
    ok[:, :40] = ok[:, -40:] = False
    a = cv2.findNonZero(ok.astype("uint8"))
    if a is None:
        return np.empty((0, 2), int)
    xy = a.reshape(-1, 2)
    x, y = xy.T
    return xy[np.argsort(-q[y, x].astype(int), kind="stable")[:k]]


def proposals(mid, left, right):
    core = cv2.blur(mid, (3, 3))
    dog = cv2.subtract(core, cv2.blur(mid, (13, 13)))
    motion = cv2.subtract(core, cv2.blur(cv2.max(left, right), (3, 3)))
    # Reserve some slots for low-speed or stationary objects.
    joint = cv2.addWeighted(motion, 0.65, dog, 0.35, 0)
    pts = np.vstack([maxima(joint, 104), maxima(dog, 64)])
    out = np.zeros((K, 2), int)
    if len(pts):
        ids = np.sort(np.unique(pts, axis=0, return_index=True)[1])[:K]
        out[: len(ids)] = pts[ids]
    return out, core, dog, motion


def extract(mid, left, right, prev, nxt):
    xy, core, dog, motion = proposals(mid, left, right)
    x, y = np.maximum(xy, 40).T
    yy = y[:, None, None] + DY
    xx = x[:, None, None] + DX
    center = core[y, x].astype("f")
    ring = mid[yy, xx].astype("f")
    delta = center[:, None, None] - ring
    near = delta[:, :6]
    base = np.column_stack(
        [
            center,
            dog[y, x],
            motion[y, x],
            center - left[y, x],
            center - right[y, x],
            near.mean(2),
            near.min(2),
            near.max(2),
            near.std(2),
            np.abs(near[:, :, :8] - near[:, :, 8:]).mean(2),
        ]
    )
    noise = np.abs(ring - left[yy, xx]) + np.abs(ring - right[yy, xx])
    body = np.column_stack(
        [
            delta[:, 6:].mean(2),
            delta[:, 6:].min(2),
            delta[:, 6:].std(2),
            noise.mean(2),
            noise.max(2),
            delta[:, :, 3:6].mean(2),
            delta[:, :, 11:14].mean(2),
            (ring > center[:, None, None] - 8).mean(2),
        ]
    )
    # Optical motion of the local surroundings, aggregated in angular sectors.
    dif = prev[yy, xx].astype("f") - nxt[yy, xx]
    flow = np.column_stack(
        [
            np.abs(dif).mean(2),
            np.abs(dif[:, :, 3:6]).mean(2),
            np.abs(dif[:, :, 11:14]).mean(2),
        ]
    )
    return np.column_stack([xy, base, body, flow]).astype("f")


def run(m, cache, scaled=False):
    cv2.setNumThreads(1)
    start = time.perf_counter()
    path = (DATA if m in FILES else PROJECT / "data/m313") / (m + ".mp4")
    if digest(path) != {**FILES, **EXTRA}[m]:
        raise ValueError("video")
    return extract_video(path, cache, m, scaled, start)


def extract_video(path, cache, m, scaled, start):
    cv2.setNumThreads(1)
    buf = {}
    frames = []
    people = []
    i = -1
    with av.open(str(path)) as v:
        st = v.streams.video[0]
        st.cctx.thread_count = 2
        if (st.cctx.width, st.cctx.height, st.average_rate) != (6500, 1000, 25):
            raise ValueError("profile")
        for i, f in enumerate(v.decode(st)):
            if (
                f.format.name not in ("yuv420p", "yuvj420p", "yuv444p")
                or f.time is None
                or abs(f.time - i / 25) > 0.001
            ):
                raise ValueError("timestamp")
            plane = f.planes[0]
            a = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[
                :1000, :6500
            ]
            if scaled:
                a = cv2.resize(a, (4096, 630), interpolation=cv2.INTER_AREA)
            buf[i] = a.copy()
            if not scaled and i % 4 == 0:
                people.append(cv2.resize(a, (1625, 250), interpolation=cv2.INTER_AREA))
            while len(frames) < 750 and min(len(frames) + 5, 749) <= i:
                t = len(frames)
                frames.append(
                    extract(*(buf[np.clip(t + dt, 0, 749)] for dt in [0, -5, 5, -2, 2]))
                )
                buf.pop(t - 5, None)
    if i != 749 or len(frames) != 750:
        raise ValueError("length")
    cache.mkdir(exist_ok=True, parents=True)
    dest = cache / (m + ("-scaled" if scaled else "") + ".npz")
    np.savez(
        dest,
        features=np.stack(frames),
        seconds=time.perf_counter() - start,
        people=np.array(people),
    )
    print(dest, round(time.perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), len(sys.argv) > 3)
