"""Fixed-seed spot check of previously unrated, newly observed frames."""

from pathlib import Path

import cv2
import numpy as np

from scripts.m314_score import rows, write
from scripts.m316_extract import CHECK, DEV, OUT, PANO


def sample(times):
    from scripts.m316_score import refs

    rng = np.random.default_rng(316)
    selection = []
    for m in PANO:
        for t in times:
            a = rows(OUT / f"track-{m}-{t}.csv")
            rated = refs(m, t)
            ix = [
                i
                for i, r in enumerate(a)
                if r["state"] == "observed"
                and r["origin"] != "baseline"
                and i not in rated
            ]
            for i in sorted(rng.choice(ix, min(6, len(ix)), replace=False)):
                selection.append({"clip": m, **a[i]})
    return selection


def run(test=False):
    tag = "test" if test else "dev"
    a = sample(CHECK if test else DEV)
    write(OUT / f"sample-{tag}.csv", a)
    tiles = []
    for m in PANO:
        cap = cv2.VideoCapture(str(Path("data/m314") / (m + ".mp4")))
        for i, r in enumerate(a):
            if r["clip"] != m:
                continue
            cap.set(1, int(r["source_frame"]))
            ok, im = cap.read()
            if not ok:
                raise ValueError(m)
            x, y = (round(float(r[k + "_px"])) for k in "xy")
            patch = cv2.getRectSubPix(im, (126, 84), (float(x), float(y)))
            patch = cv2.resize(patch, (210, 140))
            cv2.circle(patch, (105, 70), 18, (0, 255, 255), 1)
            cv2.putText(patch, str(i), (3, 22), 0, 0.65, (0, 255, 255), 2)
            tiles.append(patch)
        cap.release()
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(
        str(OUT / f"{tag}.jpg"),
        np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)]),
    )


if __name__ == "__main__":
    import sys

    run("--test" in sys.argv)
