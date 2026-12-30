"""Compact components and independent temporal peaks, fixed panoramic camera."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m313_track import people

OUT = Path("runs/m316")
PANO = ("118576", "118577", "128057")
DEV = (750, 2250)
CHECK = (3750, 4875)
N = 750
ANGLE = np.arange(16) * np.pi / 8
UNIT = np.c_[np.cos(ANGLE), np.sin(ANGLE)]


def candidates(im, prev):
    _, _, stats, centers = cv2.connectedComponentsWithStats((im > 137).astype("uint8"))
    x, y, w, h, a = stats.T
    ok = (
        (a >= 5)
        & (a <= 195)
        & (w >= 2)
        & (h >= 2)
        & (w < 20)
        & (h < 20)
        & (x > 20)
        & (y > 20)
        & (x < im.shape[1] - 40)
        & (y < im.shape[0] - 40)
    )
    c = centers[ok]
    size = np.maximum(w[ok], h[ok])
    aspect = np.minimum(w[ok], h[ok]) / size
    fill = a[ok] / (w[ok] * h[ok])

    def sample(r):
        u, v = (
            np.rint(c[:, None, :] + UNIT[None, :, :] * r[:, None, None])
            .astype(int)
            .transpose(2, 0, 1)
        )
        return im[v, u].astype(float)

    core = sample(size * 0.19).mean(1)
    ring = sample(size * 0.72 + 1)
    far = sample(size * 1.05 + 1)
    contrast = core - ring.mean(1)
    edge = core - np.maximum(ring.max(1), far.max(1))
    quality = contrast + 0.55 * edge + 42 * aspect + 24 * fill
    ix = np.flatnonzero(
        (contrast > 15) & (core > 140) & (aspect >= 0.45) & (fill >= 0.28)
    )
    u, v = np.rint(c).astype(int).T
    change = np.clip(core - prev[v, u], 0, 100)
    priority = quality + 1.15 * change + np.minimum(size, 8) * 5
    ix = ix[np.argsort(-priority[ix], kind="stable")[:96]]
    out = np.zeros((96, 9), dtype="f")
    out[: len(ix)] = np.c_[c, size, aspect, fill, contrast, edge, quality, change][ix]
    return out


def color(frame, b):
    k = np.r_[0, np.repeat([0.22, 1.15, 1.65], 16)]
    dirs = np.vstack([np.zeros((1, 2)), np.tile(UNIT, (3, 1))])
    xy = np.rint(b[:, None, :2] + b[:, None, 2:3] * dirs * k[:, None]).astype(int)
    vals = []
    for p in frame.planes[:3]:
        plane = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)
        x, y = (xy * [p.width / 4096, p.height / 1080]).astype(int).transpose(2, 0, 1)
        vals.append(
            plane[np.clip(y, 0, p.height - 1), np.clip(x, 0, p.width - 1)].astype(float)
        )
    l, u, v = vals
    sat = np.hypot(u - 128, v - 128)
    green = (u < 126) & (v < 123) & (l > 42) & (l < 157)
    kit = (u > 137) | (v > 144) | (l > 161) | (l < 48)
    return np.c_[
        sat[:, :17].mean(1),
        green[:, 17:].mean(1),
        kit[:, 17:].mean(1),
        l[:, 17:].std(1),
    ].astype("f")


def peaks(im, left, right):
    signal = cv2.subtract(im, cv2.max(left, right))
    signal = cv2.addWeighted(
        signal, 0.75, cv2.subtract(im, cv2.blur(im, (13, 13))), 0.25, 0
    )
    take = (
        (signal >= 32)
        & (signal == cv2.dilate(signal, np.ones((9, 9), np.uint8)))
        & (im >= 135)
    )
    y, x = np.where(take)
    values = signal[y, x]
    ix = np.argsort(-values.astype(int), kind="stable")[:48]
    out = np.zeros((48, 4), dtype="f")
    out[: len(ix)] = np.c_[x[ix], y[ix], values[ix], im[y[ix], x[ix]]]
    return out


def extract(path, start):
    cv2.setNumThreads(1)
    if start < 0:
        raise ValueError("start")
    small = []
    compact = []
    buf = {}
    sky = []
    with av.open(str(path)) as vid:
        st = vid.streams.video[0]
        if (st.cctx.width, st.cctx.height, st.average_rate) != (4096, 1080, 25):
            raise ValueError("profile")
        st.cctx.thread_count = 2
        first = st.start_time or 0
        origin = float(first * st.time_base)
        vid.seek(first + int(start / 25 / st.time_base), stream=st, backward=True)
        for f in vid.decode(st):
            if f.time is None:
                raise ValueError("timestamp")
            if f.time - origin < start / 25 - 0.001:
                continue
            i = len(compact)
            if abs(f.time - origin - (start + i) / 25) > 0.001 or f.format.name not in (
                "yuv420p",
                "yuvj420p",
                "yuv444p",
            ):
                raise ValueError("clock or format")
            p = f.planes[0]
            im = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:1080, :4096]
            if i % 4 == 0:
                small.append(cv2.resize(im, (1024, 270), interpolation=cv2.INTER_AREA))
            b = candidates(im, buf[max(i - 6, 0)] if i else im)
            compact.append(np.c_[b, color(f, b)])
            buf[i] = cv2.blur(im, (3, 3))
            while len(sky) < N and min(N - 1, len(sky) + 4) <= i:
                t = len(sky)
                sky.append(peaks(buf[t], buf[max(t - 4, 0)], buf[min(t + 4, N - 1)]))
                buf.pop(t - 4, None)
            if i == N - 1:
                break
    if len(sky) != N:
        raise ValueError("incomplete window")
    return np.stack(compact), people(np.stack(small), N), np.stack(sky)


if __name__ == "__main__":
    m = sys.argv[1]
    t = int(sys.argv[2])
    OUT.mkdir(exist_ok=True, parents=True)
    f, a, s = extract(Path("data/m314") / (m + ".mp4"), t)
    np.savez_compressed(OUT / f"{m}-{t}.npz", f=f, actors=a, sky=s)
    print(m, t, flush=True)
