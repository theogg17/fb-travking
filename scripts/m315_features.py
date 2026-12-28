"""Per-clip normalization and symmetric velocity evidence. No annotations."""

import numpy as np
from scipy.spatial import cKDTree

from scripts.m313_portable import Forest
from scripts.m313_track import adaptive, decode, people, prior, refine
from scripts.m315_extract import OUT


def motion(xy):
    n, k, _ = xy.shape
    trees = [cKDTree(x) for x in xy]
    out = np.zeros((n, k, 5), dtype="f")
    for i in range(2, n - 2):
        x = xy[i]
        options = []
        for sign in (-1, 1):
            _, ids = trees[i - sign].query(x, k=min(4, k))
            v = x[:, None] - xy[i - sign][ids]
            speed = np.linalg.norm(v, axis=2)
            err = []
            for dt in (1, 2, -2):
                d, _ = trees[i + sign * dt].query(x[:, None] + v * dt)
                err.append(d)
            cost = np.minimum(err[0], 30) + 0.45 * (
                np.minimum(err[1], 30) + np.minimum(err[2], 30)
            )
            cost[(speed > 65) | (speed < 1.2)] = 80
            j = cost.argmin(1)
            a = np.arange(k)
            options.append(
                np.stack(
                    [cost[a, j], speed[a, j], *(np.minimum(e[a, j], 40) for e in err)],
                    axis=1,
                )
            )
        out[i] = np.where((options[0][:, 0] < options[1][:, 0])[:, None], *options)
    out[:2, :, 0] = out[-2:, :, 0] = 80
    return out


def describe(f):
    # Estimate a contrast scale from local maxima, compress bright and dark domains.
    c = f[:, :, 7:13]
    contrast = np.maximum(c.max(2), 5)
    normal = np.maximum(15, np.percentile(contrast, 85, axis=1))
    rad = np.argmax(c >= contrast[:, :, None] * 0.72, axis=2)
    ratio = f[:, :, 7:37] / contrast[:, :, None]
    return np.concatenate(
        [
            f[:, :, 2:],
            np.clip(ratio, -4, 4),
            rad[:, :, None],
            (contrast / normal[:, None])[:, :, None],
        ],
        axis=2,
    ).astype("f")


def compute(m):
    with np.load(OUT / (m + ".npz")) as z:
        f = z["features"]
        actors = people(z["people"], len(f))
    xy = f[:, :, :2]
    p = (
        Forest("runs/m313/forest.npz")
        .predict_proba(f[:, :, 2:].reshape(-1, 127))[:, 1]
        .reshape(xy.shape[:2])
        .round(6)
    )
    p = np.where(xy[:, :, 0] > 0, p, 0)
    q = adaptive(f, p)
    j = decode(xy, q, actors)
    final = refine(xy, p, j)
    ctx = prior(xy, actors)
    vel = motion(xy)
    np.savez(OUT / f"aux-{m}.npz", p=p, q=q, link=j, final=final, ctx=ctx, vel=vel)
    print(m, flush=True)


if __name__ == "__main__":
    import sys

    compute(sys.argv[1])
