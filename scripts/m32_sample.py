"""Frozen contiguous windows. Independent of candidate and trajectory files."""

import random
from pathlib import Path

import cv2
import numpy as np

from scripts.check117092 import VIDEO_HASH, digest
from scripts.m3_eval import align


def windows():
    rng = random.Random(117092)
    sampled = [
        600 * i + rng.randrange(6) * 100 + rng.randint(16, 65) for i in range(10)
    ]
    hard = [582, 897, 1395, 2090, 4390, 5285]
    return [(s, "sample" if i < 10 else "stress") for i, s in enumerate(sampled + hard)]


def check_windows():
    rng = random.Random(330117092)
    chosen = []
    for i in range(10):
        pool = [
            t
            for t in range(i * 600, i * 600 + 580)
            if 12 < t % 100 < 69 and all(abs(t - s) >= 100 for s, _ in windows())
        ]
        chosen.append((rng.choice(pool), "check"))
    return chosen


def final_windows():
    rng = random.Random(331117092)
    prior = windows() + check_windows()
    return [
        (
            rng.choice(
                [
                    t
                    for t in range(i * 600, i * 600 + 580)
                    if 12 < t % 100 < 69 and all(abs(t - s) >= 70 for s, _ in prior)
                ]
            ),
            "final",
        )
        for i in range(10)
    ]


def extract(data, out, selection=windows):
    video = data / "117092.mp4"
    if digest(video) != VIDEO_HASH:
        raise ValueError("Unexpected input")
    centers, _ = align(data)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    origins = []
    for i, (t, _) in enumerate(selection()):
        x, y = np.clip(
            np.rint(centers[t + 10]).astype(int) - [400, 250], [0, 0], [3040, 1406]
        )
        origins.append([x, y])
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        for j in range(20):
            ok, image = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != t + j + 1:
                raise ValueError("bad seek")
            if not cv2.imwrite(
                str(out / f"{t + j}.png"), image[y : y + 500, x : x + 800]
            ):
                raise OSError()
        print(i, t, x, y, flush=True)
    cap.release()
    np.savetxt(out / "origins.csv", origins, fmt="%d", delimiter=",")


if __name__ == "__main__":
    extract(Path("data"), Path("runs/m32"))
    extract(Path("data"), Path("runs/m32check"), check_windows)
    extract(Path("data"), Path("runs/m32final"), final_windows)
