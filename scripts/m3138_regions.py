"""Native local proposals around the two previous detectors. No box references."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m312_score import OUT, point, rows
from scripts.m313_compare import oldpoint
from scripts.m313_native import DATA, EXTRA, FILES, PROJECT, ROOT, digest

DEST = Path("runs/m3138")
ALL = {**FILES, **EXTRA}
K = 64


def inputs(m):
    b = rows((OUT if m in FILES else ROOT / "baseline") / f"M311_{m}.csv")
    n = rows(ROOT / f"M313_{m}.csv")
    if (
        len(b) != 750
        or len(n) != 750
        or any(
            int(a["frame"]) != i or int(c["frame"]) != i
            for i, (a, c) in enumerate(zip(b, n))
        )
    ):
        raise ValueError("clock")
    return np.stack([[point(a), oldpoint(c)] for a, c in zip(n, b)])


def peaks(frame, history, i):
    # Cover all track entrances and exits. Spread the searches over distinct regions.
    a = history[max(0, i - 150) : i + 151 : 5].reshape(-1, 2)
    a = np.vstack([history[i], a])
    a = a[np.isfinite(a).all(1)].round().astype(int)
    pts = []
    centers = []
    for x, y in a:
        if any(abs(x - u) < 92 and abs(y - v) < 65 for u, v in centers):
            continue
        centers.append((x, y))
        l, r = max(48, x - 164), min(6452, x + 164)
        t, b = max(76, y - 114), min(952, y + 114)
        im = frame[t - 14 : b + 14, l - 14 : r + 14]
        core = cv2.blur(im, (3, 3))
        dog = cv2.subtract(core, cv2.blur(im, (17, 17)))
        pk = (dog >= 7) & (dog == cv2.dilate(dog, np.ones((5, 5), np.uint8)))
        yy, xx = np.where(pk[14:-14, 14:-14])
        if not len(xx):
            continue
        score = dog[yy + 14, xx + 14].astype(float)
        order = np.argsort(-score, kind="stable")[:24]
        pts.append(
            np.c_[xx[order] + l, yy[order] + t, score[order], np.arange(len(order))]
        )
    out = np.zeros((K, 2), int)
    if pts:
        p = np.vstack(pts)
        p = p[np.argsort(p[:, 3] * 2 - p[:, 2], kind="stable")]
        _, idx = np.unique(p[:, :2], axis=0, return_index=True)
        use = p[np.sort(idx)[:K], :2]
        out[: len(use)] = use
    return out


theta = np.arange(16) * np.pi / 8
rad = [1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 23, 30]
dy = np.rint(np.outer(rad, np.sin(theta))).astype(int)
dx = np.rint(np.outer(rad, np.cos(theta))).astype(int)


def features(xy, planes, left, right):
    im, u, v = planes
    x, y = np.maximum(np.nan_to_num(xy).round().astype(int), [48, 76]).T
    yy = y[:, None, None] + dy
    xx = x[:, None, None] + dx
    a = im[yy, xx].astype("f")
    c = a[:, 0].mean(1)
    ring = c[:, None, None] - a
    noise = np.abs(a - left[yy, xx]) + np.abs(a - right[yy, xx])
    f = [
        c,
        ring.mean(2),
        ring.std(2),
        ring.min(2),
        ring.max(2),
        np.abs(ring[:, :, :8] - ring[:, :, 8:]).mean(2),
        noise.mean(2),
        noise.max(2),
    ]
    for p in (u, v):
        z = p[yy // 2, xx // 2].astype("f")
        f.extend([z.mean(2), z.std(2)])
    # Inspect the leg and torso above a possible boot and compare with both flanks.
    for lo, hi in [(6, 14), (14, 27), (27, 46), (46, 71)]:
        offsets = np.arange(lo, hi, 3)
        Y = y[:, None, None] - offsets[None, :, None]
        X = x[:, None, None] + np.arange(-24, 25, 3)
        pix = im[Y, X].astype("f")
        d = np.abs(pix - left[Y, X]) + np.abs(pix - right[Y, X])
        for p in (pix, d, u[Y // 2, X // 2].astype("f"), v[Y // 2, X // 2].astype("f")):
            cols = p.mean(1)
            f.extend([cols.min(1), cols.max(1), cols.std(1), cols[:, 6:11].mean(1)])
    return np.column_stack(f).astype("f")


def extract(path, history):
    cv2.setNumThreads(1)
    buf = {}
    result = []
    with av.open(str(path)) as video:
        s = video.streams.video[0]
        s.cctx.thread_count = 2
        if (s.cctx.width, s.cctx.height, s.average_rate) != (6500, 1000, 25):
            raise ValueError("profile")
        for i, f in enumerate(video.decode(s)):
            if (
                i >= 750
                or f.format.name not in ("yuv420p", "yuvj420p", "yuv444p")
                or abs(f.time - i / 25) > 0.001
            ):
                raise ValueError("bad video")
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
            while len(result) < 750 and min(749, len(result) + 5) <= i:
                t = len(result)
                im = buf[t]
                xy = np.vstack([history[t], peaks(im[0], history, t)])
                feat = features(xy, im, buf[max(0, t - 5)][0], buf[min(749, t + 5)][0])
                result.append(np.column_stack([xy, feat]).astype("f"))
                buf.pop(t - 5, None)
    if len(result) != 750:
        raise ValueError("length")
    return np.stack(result)


def run(m):
    path = (DATA if m in FILES else PROJECT / "data/m313") / (m + ".mp4")
    if digest(path) != ALL[m]:
        raise ValueError("source")
    DEST.mkdir(parents=True, exist_ok=True)
    np.save(DEST / (m + ".npy"), extract(path, inputs(m)))
    print(m, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
