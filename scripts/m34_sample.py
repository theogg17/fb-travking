"""Manual review ROIs, selected on source footage. Never used by detector."""

from pathlib import Path

import av
import cv2

from scripts.check117092 import digest
from scripts.m34_external import CONFIG

CENTERS = [
    (2180, 230),
    (480, 440),
    (2150, 195),
    (3060, 240),
    (3040, 220),
    (2930, 220),
    (2700, 180),
    (3320, 280),
    (2570, 365),
    (1890, 220),
    (2180, 190),
    (2750, 180),
    (2320, 210),
    (2160, 210),
    (3160, 560),
    (1415, 320),
    (940, 405),
    (695, 320),
    (850, 265),
    (780, 365),
]
TIMES = [50, *range(300, 6000, 300)]


def extract():
    video = Path("data/117093.mp4")
    sha, _n, first = CONFIG["117093"]
    if digest(video) != sha:
        raise ValueError("Unexpected input")
    dest = Path("runs/m34/review")
    dest.mkdir(exist_ok=True, parents=True)
    with av.open(str(video)) as c:
        stream = c.streams.video[0]
        for t, (x, y) in zip(TIMES, CENTERS):
            c.seek(first + 3600 * (t - 5), stream=stream)
            j = t - 5
            for f in c.decode(stream):
                if f.pts < first + 3600 * j:
                    continue
                if f.pts != first + 3600 * j:
                    raise ValueError("Bad seek")
                im = f.to_ndarray(format="bgr24")[y - 150 : y + 150, x - 360 : x + 360]
                if im.shape != (300, 720, 3) or not cv2.imwrite(
                    str(dest / f"{j}.png"), im
                ):
                    raise ValueError("Invalid crop")
                j += 1
                if j > t + 5:
                    break
            if j != t + 6:
                raise ValueError("Missing frames")


if __name__ == "__main__":
    extract()
