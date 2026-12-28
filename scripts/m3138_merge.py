"""Segment verification, asymmetric fallback and peak-only local recovery."""

import numpy as np

from scripts.m313_track import decode


def tracks(x):
    t = np.flatnonzero(x[:, 0] > 0)
    dt = np.diff(t)
    cuts = (dt > 5) | (np.linalg.norm(np.diff(x[t], axis=0), axis=1) > 45 * dt)
    return [u for u in np.split(t, np.flatnonzero(cuts) + 1) if len(u)]


def verify(x, p, threshold):
    ok = np.zeros(len(x), bool)
    for t in tracks(x):
        if len(t) < 5 or p[t].mean() < threshold:
            continue
        smooth = np.convolve(p[t], np.ones(7), "same") / np.convolve(
            np.ones(len(t)), np.ones(7), "same"
        )
        first = (len(smooth) - len(t)) // 2
        ok[t] = smooth[first : first + len(t)] >= threshold * 0.55
    return ok


def local_paths(x, p, local=True, legacy=True, level=0.45):
    n = len(p)
    if (
        x.shape != (n, p.shape[1], 2)
        or not np.isfinite(x).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("features")
    ids = np.full(n, -1, int)
    if legacy:
        ids[verify(x[:, 1], p[:, 1], 0.36)] = 1
    ids[verify(x[:, 0], p[:, 0], 0.47)] = 0
    if not local:
        return ids
    q = p.copy()
    q[:, :2] = 0
    anchors = np.flatnonzero(ids >= 0)
    near = np.linalg.norm(x[anchors] - x[anchors, ids[anchors], None, :], axis=2) < 7
    q[anchors] = np.where(near, q[anchors], 0)
    q[anchors, ids[anchors]] = 1
    j = decode(x, q, threshold=level, opening=2.0)
    take = (ids < 0) & (j >= 2)
    ids[take] = j[take]
    return ids


def combine(x, p, local=True, legacy=True, level=0.45):
    ids = local_paths(x[:, :66], p[:, :66], local, legacy, level)
    if not local or x.shape[1] <= 66:
        return ids
    # Second pass fills gaps only. Require a spatial link to a confirmed endpoint.
    q = p.copy()
    q[:, :66] = 0
    anchors = np.flatnonzero(ids >= 0)
    q[anchors] = 0
    q[anchors, ids[anchors]] = 1
    j = decode(x, q, threshold=level, opening=2)
    candidate = (j >= 66) & (ids < 0)
    t = np.flatnonzero(candidate)
    if not len(t):
        return ids
    pts = x[t, j[t]]
    dt = np.diff(t)
    cuts = (dt > 3) | (np.linalg.norm(np.diff(pts, axis=0), axis=1) > dt * 15)
    for u in np.split(t, np.flatnonzero(cuts) + 1):
        for sign, edge in [(-1, u[0]), (1, u[-1])]:
            a = edge + sign * np.arange(1, 7)
            a = a[(a >= 0) & (a < len(ids))]
            a = a[(ids[a] >= 0) & (ids[a] < 66)]
            if not len(a):
                continue
            b = a[0]
            if np.linalg.norm(x[b, ids[b]] - x[edge, j[edge]]) <= 5 + 8 * abs(b - edge):
                ids[u] = j[u]
                break
    return ids
