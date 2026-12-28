"""Support for high-contrast, approximately circular peaks at variable radii."""

import numpy as np

from scripts.m315_model import trajectories


def radial(f):
    mean = f[:, :, 7:13]
    floor = f[:, :, 13:19]
    # A local maximum must separate from the surroundings on most of its circumference.
    strength = (mean + 0.7 * floor).max(2)
    # Relative illumination from peak distribution. Include motion to exclude static lines.
    scale = np.clip(np.percentile(f[:, :, 3], 90, axis=1)[:, None], 25, 85)

    def sat(x):
        return np.clip(x, 0, 1)

    return (
        sat((strength - 30) / (scale * 2))
        * sat((f[:, :, 2] - 118) / 60)
        * sat((f[:, :, 4] - 12) / 45)
        * sat((f[:, :, 3] - 15) / 45)
    )


def enhanced(xy, v, t, a, f):
    shape = radial(f)
    coherent = np.clip((5 - a["vel"][:, :, 0]) / 2, 0, 1) * np.clip(
        (a["vel"][:, :, 1] - 1.8) / 2, 0, 1
    )
    q = np.maximum(v, 0.85 * shape * coherent)
    floor = np.where(q >= 0.07, np.clip(q + 0.5 * a["ctx"], 0, 1), 0)
    return {"shape": trajectories(xy, q), "joint": trajectories(xy, floor)}


if __name__ == "__main__":
    from collections import Counter, defaultdict

    from scripts.m314_score import classify
    from scripts.m315_model import OUT, PANO, TRAIN, development, source

    count = defaultdict(Counter)
    for m in TRAIN + PANO:
        f = np.load(OUT / f"{m}.npz")["features"]
        a = dict(np.load(OUT / f"aux-{m}.npz"))
        z = np.load(OUT / f"scores-{m}.npz")
        xy = f[:, :, :2]
        ids = enhanced(xy, z["vis"], z["motion"], a, f)
        for k, idx in ids.items():
            for i, ref in development(m).items():
                tag = ref[3]
                s = (
                    classify(source(m, xy[i, idx[i]]), ref)[0]
                    if idx[i] >= 0
                    else "empty"
                )
                count[(tag, k)][s] += 1
            print(m, k, (idx >= 0).sum())
    print(count)
