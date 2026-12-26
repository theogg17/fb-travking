"""Independent candidate generator for the two 4096 x 1080 panoramas."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.check117092 import digest
from scripts.m34_crops import crops

CONFIG = {
    "118575": (
        "ebe265c968e3ae31957e067b433969d6a2dd753a722e6a4230cdcd6f0c095e36",
        6000,
        0,
    ),
    "117093": (
        "dfe2260aaed37dacc98204b76f6f8e0f31604f8e7342926b6586e677abc91e43",
        5976,
        88110,
    ),
}


def detect(y, bg, old):
    im = cv2.blur(y, (3, 3))
    dog = cv2.subtract(im, cv2.blur(y, (11, 11)))
    peak = cv2.compare(cv2.dilate(dog, np.ones((7, 7), np.uint8)), dog, cv2.CMP_EQ)
    peak &= cv2.threshold(dog, 12, 255, cv2.THRESH_BINARY)[1]
    peak &= cv2.threshold(cv2.subtract(im, bg), 11, 255, cv2.THRESH_BINARY)[1]
    pts = cv2.findNonZero(peak)
    xy = np.zeros((28, 2), int)
    s = np.full(28, -999.0, float)
    if pts is not None:
        x, v = pts.reshape(-1, 2).T
        ok = (
            (x > 24)
            & (x < 4072)
            & (v > 18 + 250 * ((x - 2048) / 2048) ** 2)
            & (v < 630 - 105 * ((x - 2048) / 2048) ** 2)
        )
        x, v = x[ok], v[ok]
        c = im[v, x].astype(float)
        theta = np.arange(12) * np.pi / 6
        r = np.clip((v + 40) / 60, 4, 11)
        ring = im[
            v[:, None] + np.rint(r[:, None] * np.sin(theta)).astype(int),
            x[:, None] + np.rint(r[:, None] * np.cos(theta)).astype(int),
        ].astype(float)
        score = (
            0.4 * (c - ring.mean(1))
            + 0.24 * (c - ring.max(1))
            + 0.2 * (c - bg[v, x])
            + 0.16 * (c - old[v, x])
        )
        idx = np.argsort(-score)[:28]
        xy[: len(idx)] = np.c_[x[idx], v[idx] + 114]
        s[: len(idx)] = score[idx]
    return xy, s, im


def run(match):
    sha, n, first = CONFIG[match]
    video = Path(f"data/{match}.mp4")
    if digest(video) != sha:
        raise ValueError("Wrong video")
    dest = Path("runs/m34") / match
    dest.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with av.open(str(video)) as c:
        stream = c.streams.video[0]
        stream.codec_context.thread_count = 3
        buf = []
        old = []
        for i, f in enumerate(c.decode(stream)):
            if (f.pts, str(f.time_base), f.format.name) != (
                first + 3600 * i,
                "1/90000",
                "yuv420p",
            ):
                raise ValueError(f"Unexpected timing {i} {f.pts}")
            planes = [
                np.frombuffer(p, dtype="uint8").reshape(-1, p.line_size)[
                    : p.height, : p.width
                ]
                for p in f.planes
            ]
            y = planes[0][114:780]
            if i == 0:
                bg = cv2.blur(y, (3, 3)).astype("float32")
            xy, s, im = detect(y, cv2.convertScaleAbs(bg), old[0] if old else y)
            cv2.accumulateWeighted(im, bg, 0.035)
            old = (old + [im])[-4:]
            buf.append((xy, s, crops(planes, xy, 0)))
            if len(buf) == 500 or i == n - 1:
                a, b, p = map(np.stack, zip(*buf))
                np.savez(dest / f"{i // 500:02}.npz", xy=a, s=b, patch=p)
                print(i, flush=True)
                buf = []
        if i + 1 != n:
            raise ValueError("Truncated clip")


if __name__ == "__main__":
    run(sys.argv[1])
