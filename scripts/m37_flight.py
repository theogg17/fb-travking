"""Find long moving arcs in image space, without projecting the ball to ground."""

import numpy as np
from scipy.spatial.distance import cdist


def arcs(obs, *, ground=False):
    n, k, _ = obs.shape
    x = obs[:, :, :2].astype(float)
    score = obs[:, :, 2]
    allowed = (x[:, :, 0] > 0) & (score > 10)
    # Each edge remembers its velocity, allowing multiple paths through a crossing.
    paths = []
    history = []
    for t in range(n):
        links = []
        for dt in (1, 2):
            if t < dt:
                continue
            d = cdist(x[t - dt], x[t]) / dt
            i, j = np.where(
                allowed[t - dt, :, None]
                & allowed[t, None, :]
                & (d <= 52)
                & (d >= (0.5 if ground else 2.5))
            )
            if not len(i):
                continue
            v = (x[t, j] - x[t - dt, i]) / dt
            prev = history[t - dt]
            strength = np.zeros(len(i))
            parent = np.full(len(i), -1, int)
            if prev is not None:
                pj, pv, ps, pid = prev
                a, b = np.where(i[:, None] == pj)
                err = np.linalg.norm(v[a] - pv[b], axis=1)
                val = ps[b] - 0.22 * err - 0.42 * (dt - 1)
                valid = (err < 3.2) & (val > 0)
                a, b, val = a[valid], b[valid], val[valid]
                np.maximum.at(strength, a, val)
                equal = strength[a] == val
                parent[a[equal]] = pid[b[equal]]
            strength += 0.7 + np.clip(score[t, j] / 100, 0, 0.55)
            ids = np.arange(len(paths), len(paths) + len(j))
            paths.extend(zip([t] * len(j), j, parent, strength))
            links.append((j, v, strength, ids))
        history.append(tuple(map(np.concatenate, zip(*links))) if links else None)
    used = np.zeros((n, k), bool)
    found = []
    for end in sorted(
        (i for i, r in enumerate(paths) if r[3] > 7), key=lambda i: -paths[i][3]
    ):
        seq = []
        while end >= 0:
            a, b, end, _ = paths[end]
            if used[a, b]:
                break
            seq.append((a, b))
        if len(seq) < 10:
            continue
        t, j = np.array(seq[::-1]).T
        used[t, j] = True
        u = x[t, j]
        if t[-1] - t[0] > len(t) * 1.7:
            continue
        h = t - t.mean()
        mat = np.c_[np.ones(len(t)), h, h * h]
        coef = np.linalg.lstsq(mat, u, rcond=None)[0]
        err = np.linalg.norm(mat @ coef - u, axis=1)
        if np.percentile(err, 90) > 5 or np.linalg.norm(coef[1]) < (
            1.2 if ground else 3
        ):
            continue
        outside = obs[t, j, 4].sum()
        if not ground and np.ptp(u[:, 1]) < 16 and outside < 3:
            continue
        found.append((t, u, int(outside), coef))
    return found
