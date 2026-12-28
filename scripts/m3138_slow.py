"""A second search for slow, compact highlights above the static background."""

import sys

import av
import cv2
import numpy as np

from scripts.m3138_regions import (
    ALL,
    DATA,
    DEST,
    FILES,
    PROJECT,
    digest,
    features,
    inputs,
)


def tiles(history):
    centers = []
    for x, y in history.reshape(-1, 2):
        if not np.isfinite([x, y]).all():
            continue
        if any(abs(x - a) < 155 and abs(y - b) < 85 for a, b in centers):
            continue
        centers.append(
            tuple(
                np.clip(np.rint([x, y]).astype(int), [250, 176], [6250, 824]) // 2 * 2
            )
        )
    return centers


def slow_peaks(im, bg):
    diff = cv2.subtract(im, bg)
    core = cv2.blur(diff, (3, 3))
    dog = cv2.subtract(core, cv2.blur(diff, (15, 15)))
    y, x = np.where(
        ((dog == cv2.dilate(dog, np.ones((5, 5), np.uint8))) & (dog >= 6))[
            76:-50, 50:-50
        ]
    )
    x += 50
    y += 76
    if not len(x):
        return np.empty((0, 3))
    ang = np.arange(12) * np.pi / 6
    r = core[
        y[:, None] + np.rint(np.sin(ang) * 7).astype(int),
        x[:, None] + np.rint(np.cos(ang) * 7).astype(int),
    ]
    score = dog[y, x].astype(float) - 0.5 * r.mean(1) - 0.4 * r.max(1)
    j = np.argsort(-score, kind="stable")[:6]
    return np.c_[x[j], y[j], score[j]]


def run(m):
    path = (DATA if m in FILES else PROJECT / "data/m313") / (m + ".mp4")
    if digest(path) != ALL[m]:
        raise ValueError(m)
    np.save(DEST / ("slow-" + m + ".npy"), search(path, inputs(m)))


def search(path, xy):
    cv2.setNumThreads(1)
    centers = tiles(xy)
    if not centers:
        return np.zeros((750, 32, 199), dtype="f")
    # First pass only stores samples, including occasions when a line is unobstructed.
    sample = []
    with av.open(str(path)) as v:
        st = v.streams.video[0]
        st.cctx.thread_count = 3
        for i, f in enumerate(v.decode(st)):
            if i % 25 != 12:
                continue
            p = f.planes[0]
            a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)
            sample.append(
                [a[y - 176 : y + 176, x - 250 : x + 250].copy() for x, y in centers]
            )
    bg = np.partition(np.array(sample), 6, axis=0)[6].copy()
    del sample
    buf = {}
    result = []
    with av.open(str(path)) as v:
        st = v.streams.video[0]
        st.cctx.thread_count = 3
        for i, f in enumerate(v.decode(st)):
            buf[i] = [
                np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[
                    : p.height, : p.width
                ]
                for p in f.planes
            ]
            if f.format.name == "yuv444p":
                buf[i][1:] = [
                    cv2.resize(p, (3250, 500), interpolation=cv2.INTER_AREA)
                    for p in buf[i][1:]
                ]
            while len(result) < 750 and min(len(result) + 5, 749) <= i:
                t = len(result)
                im = buf[t]
                pts = []
                for idx, (x, y) in enumerate(centers):
                    p = slow_peaks(im[0][y - 176 : y + 176, x - 250 : x + 250], bg[idx])
                    pts.append(p + [x - 250, y - 176, 0])
                a = np.zeros((32, 2), int)
                if pts:
                    q = np.vstack(pts)
                    q = q[np.argsort(-q[:, 2], kind="stable")]
                    ids = np.sort(np.unique(q[:, :2], axis=0, return_index=True)[1])[
                        :32
                    ]
                    a[: len(ids)] = q[ids, :2]
                feat = features(a, im, buf[max(t - 5, 0)][0], buf[min(t + 5, 749)][0])
                result.append(np.column_stack([a, feat]).astype("f"))
                buf.pop(t - 5, None)
    if len(result) != 750:
        raise ValueError("clock")
    return np.stack(result)


if __name__ == "__main__":
    run(sys.argv[1])
