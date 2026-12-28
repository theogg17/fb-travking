"""Sample native luminance at 5 Hz for offline restart analysis."""

import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

DEST = Path("runs/m3139")


def extract(path):
    DEST.mkdir(exist_ok=True, parents=True)
    with av.open(str(path)) as video:
        s = video.streams.video[0]
        if (s.cctx.width, s.cctx.height, float(s.average_rate)) != (6500, 1000, 25):
            raise ValueError("requires SoccerTrack fixed calibration")
        s.cctx.thread_count = 3
        temp = DEST / (path.stem + ".tmp")
        with temp.open("wb") as out:
            for i, f in enumerate(video.decode(s)):
                if i >= 750 or abs(f.time * 25 - i) > 0.1:
                    raise ValueError("requires 30s synchronized window")
                if i % 5:
                    continue
                p = f.planes[0]
                a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)
                out.write(a[425:925, 100:6400].tobytes())
        if temp.stat().st_size != 150 * 500 * 6300:
            raise ValueError("window length")
        temp.replace(DEST / (path.stem + ".y"))


def scale(y):
    return max(0.7, 1 + (y - 505) / 145)


def proposals(path):
    cv2.setNumThreads(1)
    a = np.memmap(path, "uint8", "r").reshape(-1, 500, 6300)
    bg = np.median(a[::5], axis=0).astype("uint8")
    output = []
    for im in a:
        delta = cv2.absdiff(im, bg)
        mask = cv2.threshold(delta, 16, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((6, 4), np.uint8))
        feet = []
        for x, y, w, h, n in cv2.connectedComponentsWithStats(mask)[2][1:]:
            X, Y = int(x + w // 2 + 100), int(y + h + 425)
            s = scale(Y)
            if 10 * s < h < 60 * s and 3 * s < w < 55 * s and n > 40 * s * s:
                feet.append([X, Y])
        pos = cv2.blur(cv2.subtract(im, bg), (3, 3))
        candidates = []
        for x, y, w, h, n in cv2.connectedComponentsWithStats(
            cv2.threshold(pos, 10, 255, cv2.THRESH_BINARY)[1]
        )[2][1:]:
            x, y, w, h, n = map(int, (x, y, w, h, n))
            u, v = x + w // 2, y + h // 2
            X, Y = u + 100, v + 425
            s = scale(Y)
            if not (
                475 <= Y <= 885
                and 2 * s * s <= n <= 85 * s * s
                and max(w, h) < 12 * s
                and min(w, h) >= 2 * s
                and 0.42 < w / h < 2.4
            ):
                continue
            peak = int(pos[y : y + h, x : x + w].max())
            if peak < 14:
                continue
            k = round(5 * s)
            if u < k or u + k >= 6300:
                continue
            body = delta[v + k : v + 4 * k, u - k : u + k]
            if not body.size:
                continue
            above = delta[v - 4 * k : v - k, u - k : u + k]
            candidates.append(
                [
                    X,
                    Y,
                    peak,
                    n,
                    round(float((body > 16).mean()), 3),
                    round(float((above > 16).mean()), 3),
                    int(im[y : y + h, x : x + w].max()),
                ]
            )
        output.append([feet, candidates])
    path.with_suffix(".json").write_text(json.dumps(output))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    extract(path)
    cache = DEST / (path.stem + ".y")
    proposals(cache)
    cache.unlink()
