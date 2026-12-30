"""Motion above and across the field, without projecting onto the grass."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def airborne(f):
    """Fit short image-space arcs, requiring motion and sustained visual support."""
    xy = np.where(f[:, :, 2:3] > 0, f[:, :, :2], -1e4)
    trees = [cKDTree(x) for x in xy]
    votes = [{} for _ in f]
    tau = np.arange(-5, 6)[:, None, None]
    for t in range(5, len(f) - 5):
        d = cdist(xy[t - 5], xy[t + 5])
        i, j = np.where((d > 42) & (d < 380))
        mid = (xy[t - 5, i] + xy[t + 5, j]) / 2
        delta, k = trees[t].query(mid - [0, 7])
        ix = np.flatnonzero(delta <= 11)
        if not len(ix):
            continue
        v = (xy[t + 5, j[ix]] - xy[t - 5, i[ix]]) / 10
        origin = xy[t, k[ix]]
        acc = (mid[ix] - origin) / 25
        pred = origin + tau * v + tau**2 * acc
        err, idx = map(
            np.stack, zip(*(trees[t + r - 5].query(x) for r, x in enumerate(pred)))
        )
        for u in np.flatnonzero((err <= 2.8).sum(0) >= 8):
            ts = np.flatnonzero(err[:, u] <= 2.8) + t - 5
            ids = idx[ts - t + 5, u]
            pts = xy[ts, ids]
            a = np.polyfit(ts - t, pts, 2)
            if not (
                0.13 < a[0, 1] < 0.82
                and abs(a[0, 0]) < 0.28
                and np.linalg.norm(a[1]) >= 4.2
            ):
                continue
            if np.median(f[ts, ids, 2]) < 60 or np.ptp(pts[:, 1]) < 32:
                continue
            dt = ts - t
            error = np.linalg.norm(np.c_[dt**2, dt, np.ones(len(dt))] @ a - pts, axis=1)
            if error.mean() > 0.85:
                continue
            win = np.arange(max(0, t - 11), min(len(f), t + 12))
            h = win - t
            model = np.c_[h * h, h, np.ones(len(h))] @ a
            distances = np.linalg.norm(xy[win] - model[:, None, :], axis=2)
            jj = distances.argmin(1)
            keep = distances.min(1) < (2.8 + 0.22 * np.maximum(abs(h) - 5, 0))
            if keep.sum() < 15 or np.ptp(model[keep, 1]) < 55:
                continue
            for time, k0 in zip(win[keep], jj[keep]):
                votes[time][k0] = votes[time].get(k0, 0) + 1
    out = []
    for time, b in enumerate(votes):
        options = sorted([(v, j) for j, v in b.items() if v >= 2], reverse=True)
        out.append((xy[time, options[0][1]], "flight") if len(options) == 1 else None)
    return out
