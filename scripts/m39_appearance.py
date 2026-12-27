"""Daylight profiles: persistent non-grass columns near a moving candidate."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np

from scripts.m35_extract import digest, profile
from scripts.m38_track import ROOT as PRIOR

ROOT = Path("runs/m39")


def body(crop):
    # Shape relative to grass. A dark uniform, a coloured sock and a white
    # shirt all produce vertical support. No single frame can veto the ball.
    b, g, r = cv2.split(crop.astype(np.int16))
    foreground = ((g - r < 12) | (g - b < 2) | (g < 42)).astype("f")

    def column(a):
        density = cv2.blur(a, (7, 5))
        return density[:, 22:43].max(1).mean()

    return (
        column(foreground[22:71]),
        column(foreground[90:139]),
        foreground[70:91, 22:43].mean(),
    )


def run(m):
    sha, n, first = profile(m)
    path = Path("data") / (m + ".mp4")
    if digest(path) != sha:
        raise ValueError("Video mismatch")
    y = np.load(PRIOR / f"arms-{m}.npz")["selected"]
    out = np.zeros((n, 3), float)
    if len(y) != n:
        raise ValueError("Wrong trajectory")
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 3
        for i, f in enumerate(c.decode(st)):
            if f.pts != first + 3600 * i or str(f.time_base) != "1/90000":
                raise ValueError(i)
            if not np.isfinite(y[i]).all():
                continue
            x, h = y[i].astype(int)
            if x < 32 or x + 32 > f.width or h < 80 or h + 80 > f.height:
                continue
            if f.format.name != "yuv420p":
                raise ValueError("Wrong colour format")
            l = x // 2 * 2 - 32
            t = h // 2 * 2 - 80
            planes = []
            for j, p in enumerate(f.planes):
                k = 1 if j == 0 else 2
                a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)
                planes.append(
                    a[t // k : (t + 160) // k, l // k : (l + 64) // k].reshape(-1)
                )
            crop = cv2.cvtColor(
                np.concatenate(planes).reshape(240, 64), cv2.COLOR_YUV2BGR_I420
            )
            out[i] = body(crop)
    if i + 1 != n:
        raise ValueError("Truncated clip")
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / f"body-{m}.npz", xy=y, features=out)
    print(m, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for m in sys.argv[1:]:
        run(m)
