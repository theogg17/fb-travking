"""Finite-horizon bidirectional scoring on a graph of competing paths."""

import numpy as np

from scripts.m33_temporal import decode, support


def graph(xy, s):
    # Nodes are observations, edges remember entering velocity for each hypothesis.
    n, k = s.shape
    links = []
    for dt in (1, 2, 3, 4):
        for start in range(dt, n, 256):
            t = np.arange(start, min(n, start + 256))
            delta = xy[t, :, None] - xy[t - dt, None, :]
            valid = (s[t, :, None] > -900) & (s[t - dt, None, :] > -900)
            i, j, l = np.where(valid & ((delta**2).sum(-1) <= (32 * dt) ** 2))
            links.append(
                np.c_[
                    (t[i] - dt) * k + l,
                    t[i] * k + j,
                    delta[i, j, l] / dt,
                    np.full(len(i), dt),
                ]
            )
    if not links:
        return np.empty((0, 5))
    return np.vstack(links)


def propagate(edges, quality, horizon=10):
    # Aggregate competing velocity bins at every node. A skip costs evidence.
    n = quality.size
    a, b = edges[:, :2].astype(int).T
    vel = edges[:, 2:4]
    dt = edges[:, 4]
    speed = np.linalg.norm(vel, axis=1)
    cost = (dt - 1) * 0.34 + np.clip((speed - 18) / 16, 0, 1) * 0.45
    raw = quality.ravel()[a] - cost
    value = np.zeros(len(edges))
    best = np.zeros(n)
    idx = np.rint(np.arctan2(vel[:, 1], vel[:, 0]) * 4 / np.pi).astype(int) % 8
    slot = np.where(speed < 1.1, 8, idx)
    for _ in range(horizon):
        best.fill(0)
        np.maximum.at(best, b, value)
        # Keep a distinct continuation for each of eight approximate directions.
        slots = np.zeros((n, 9))
        np.maximum.at(slots, (b, slot), value)
        same = slots[a, slot]
        near = np.maximum(slots[a, (idx + 1) % 8], slots[a, (idx - 1) % 8])
        value = raw + 0.93 * np.maximum.reduce([same, near - 0.14, best[a] - 0.48])
    best.fill(0)
    np.maximum.at(best, b, value)
    return best.reshape(quality.shape)


def combine(edges, quality):
    reverse = edges[:, [1, 0, 2, 3, 4]].copy()
    reverse[:, 2:4] *= -1
    return propagate(edges, quality) + propagate(reverse, quality)


def methods(xy, s, p, external=False):
    if not (
        s.shape == p.shape == xy.shape[:2]
        and xy.shape[-1] == 2
        and np.isfinite(xy).all()
        and np.isfinite(s).all()
        and np.isfinite(p).all()
        and ((0 <= p) & (p <= 1)).all()
    ):
        raise ValueError("Invalid inputs")
    edges = graph(xy.astype(float), s)
    # External contrast is unpenalized, internal score includes M2 people penalties.
    native = (s - 80) / 28 if external else (s - 35) / 30
    visual = (p - 0.55) * 2.8
    mix = 0.35 * native + visual if external else native + 0.38 * visual
    for name, q in [("contrast", native), ("visual", visual), ("fusion", mix)]:
        raw = np.where(s > -900, np.clip(q, -1.8, 1.5), -99.0)
        yield name, 40 + 20 * raw, decode(xy, 40 + 20 * raw)
        if name == "visual":
            continue
        combined = raw + 0.33 * combine(edges, raw)
        trip = support(xy, s, 2)
        for bias in [1.2, 1.7, 2.2, 2.7]:
            score = 40 + 20 * (combined + 1.2 * (trip - 0.45) - bias)
            yield f"{name}_paths_{round(10 * bias)}", score, decode(xy, score)
